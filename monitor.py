"""Real-time person detection + multi-object tracking + line-crossing count + event recording.

Press q to quit, r to reset counts. Default crossing direction (vertical center line):
  - Moving right -> left  = IN
  - Moving left  -> right = OUT
"""
from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from notifier import TelegramNotifier


@contextlib.contextmanager
def suppress_stderr_fd():
    """Redirect file descriptor 2 to devnull. Suppresses C-level prints (e.g. lap warnings).

    Scope this as tightly as possible — anything inside also has its real stderr swallowed.
    """
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_fd = os.dup(2)
    try:
        os.dup2(devnull_fd, 2)
        yield
    finally:
        os.dup2(saved_fd, 2)
        os.close(devnull_fd)
        os.close(saved_fd)

PERSON_CLASS = 0  # COCO class id for "person"


def app_dir() -> Path:
    """Directory where the script (or frozen exe) lives. Used to locate yolov8n.pt and captures/."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).parent


def signed_side(a: tuple[int, int], b: tuple[int, int], p: tuple[int, int]) -> float:
    """2D cross product. Sign tells which side of line A->B point p is on. Zero = on the line."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


class LightChangeDetector:
    """Detect sudden room-brightness changes (lights on / off) and notify.

    Compares the current frame's mean grayscale intensity against a rolling average
    of the past `window_seconds`. Big jumps trigger an event, then go quiet for
    `cooldown` seconds so a single switch doesn't spam.
    """

    def __init__(
        self,
        threshold: float = 30.0,
        window_seconds: float = 2.0,
        cooldown: float = 10.0,
        notifier: TelegramNotifier | None = None,
    ):
        self.threshold = threshold
        self.window_seconds = window_seconds
        self.cooldown = cooldown
        self.notifier = notifier
        self.samples: list[tuple[float, float]] = []
        self.last_event_t: float = 0.0

    def update(self, frame) -> None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        now = time.time()

        cutoff = now - self.window_seconds
        self.samples = [(t, b) for t, b in self.samples if t >= cutoff]

        if self.samples and now - self.last_event_t >= self.cooldown:
            rolling_avg = sum(b for _, b in self.samples) / len(self.samples)
            delta = brightness - rolling_avg
            if delta > self.threshold:
                self._fire("Lights ON", brightness, rolling_avg)
            elif delta < -self.threshold:
                self._fire("Lights OFF", brightness, rolling_avg)

        self.samples.append((now, brightness))

    def _fire(self, label: str, brightness: float, rolling_avg: float) -> None:
        self.last_event_t = time.time()
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        msg = f"{label} at {ts} (brightness {rolling_avg:.0f} -> {brightness:.0f})"
        print(f"[LIGHT] {msg}")
        if self.notifier is not None:
            self.notifier.send_text(msg)


class EventRecorder:
    """Start recording when a person appears. Stop only after `post_seconds` of no person.

    Calls notifier.send_text() when an event begins and notifier.send_video() when each clip
    closes. If max_clip_seconds > 0, long events are split into multiple clips so each one stays
    under Telegram's 50 MB upload limit.
    """

    def __init__(
        self,
        output_dir: Path,
        size: tuple[int, int],
        post_seconds: float = 3.0,
        notifier: TelegramNotifier | None = None,
        max_clip_seconds: float = 0.0,
        event_cooldown: float = 30.0,
    ):
        self.output_dir = output_dir
        self.output_dir.mkdir(exist_ok=True)
        self.size = size
        self.post_seconds = post_seconds
        self.notifier = notifier
        self.max_clip_seconds = max_clip_seconds
        self.event_cooldown = event_cooldown
        self.writer: cv2.VideoWriter | None = None
        self.last_seen: float = 0.0
        self.path: Path | None = None
        self.clip_started_label: str = ""
        self.clip_started_t: float = 0.0
        self.last_event_ended_t: float = 0.0

    def _open_writer(self, fps: float) -> None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.clip_started_label = time.strftime("%Y-%m-%d %H:%M:%S")
        self.path = self.output_dir / f"event_{ts}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        write_fps = fps if fps > 1.0 else 15.0
        self.writer = cv2.VideoWriter(str(self.path), fourcc, write_fps, self.size)
        self.clip_started_t = time.time()
        print(f"[REC] start -> {self.path.name} (fps={write_fps:.1f})")

    def _close_writer(self, caption_suffix: str = "", is_event_end: bool = False) -> None:
        if self.writer is None or self.path is None:
            return
        self.writer.release()
        closed_path = self.path
        print(f"[REC] stop  -> {closed_path.name}")
        if self.notifier is not None:
            self.notifier.send_video(
                closed_path,
                caption=f"Event clip from {self.clip_started_label}{caption_suffix}",
            )
        self.writer = None
        self.path = None
        if is_event_end:
            self.last_event_ended_t = time.time()

    def update(self, frame, person_present: bool, fps: float) -> None:
        now = time.time()
        if person_present and self.writer is None:
            # Cooldown: ignore brief re-triggers shortly after an event ended
            if now - self.last_event_ended_t < self.event_cooldown:
                # Still keep last_seen current so a continuous presence eventually breaks through
                # only after cooldown elapses
                pass
            else:
                # First detection of a new event — open a writer and send the heads-up text
                self._open_writer(fps)
                if self.notifier is not None:
                    self.notifier.send_text(f"Person detected at {self.clip_started_label}")

        if person_present:
            self.last_seen = now

        if self.writer is not None:
            # Rotate while still mid-event so each Telegram upload stays under 50 MB
            if (
                self.max_clip_seconds > 0
                and now - self.clip_started_t >= self.max_clip_seconds
            ):
                # Rotation is mid-event, not end-of-event — don't start the cooldown timer
                self._close_writer(" (segment)", is_event_end=False)
                if person_present:
                    self._open_writer(fps)

            if self.writer is not None:
                self.writer.write(frame)
                if not person_present and now - self.last_seen > self.post_seconds:
                    self._close_writer(is_event_end=True)

    def close(self) -> None:
        self._close_writer(" (closed on exit)", is_event_end=True)


def main(
    camera_index: int = 0,
    model_name: str = "yolov8n.pt",
    conf: float = 0.4,
    record: bool = True,
    line: tuple[tuple[int, int], tuple[int, int]] | None = None,
    show_line: bool = True,
    post_seconds: float = 3.0,
    cross_cooldown: float = 2.0,
    record_annotated: bool = False,
    notify: bool = False,
    max_clip_seconds: float = 300.0,
    event_cooldown: float = 30.0,
    detect_lights: bool = False,
    light_threshold: float = 30.0,
    location: str | None = None,
) -> None:
    # Prefer a model file next to the script/exe so the bundled weights are found offline
    model_path = app_dir() / model_name
    model_arg = str(model_path) if model_path.exists() else model_name
    print(f"Loading model {model_arg}...")
    model = YOLO(model_arg)

    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_index}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera resolution {width}x{height}")

    if line is None:
        # Default: vertical line at the horizontal center of the frame
        line = ((width // 2, 0), (width // 2, height))
    line_a, line_b = line

    notifier: TelegramNotifier | None = None
    if notify:
        notifier = TelegramNotifier.from_env(
            app_dir() / ".env", location_override=location
        )
        if notifier is None:
            print("[telegram] --notify set but TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID missing; "
                  "notifications disabled. Copy .env.example to .env and fill in values.")
        else:
            print("[telegram] notifier ready")

    recorder = (
        EventRecorder(
            app_dir() / "captures", (width, height), post_seconds,
            notifier=notifier,
            max_clip_seconds=max_clip_seconds,
            event_cooldown=event_cooldown,
        )
        if record else None
    )

    light_detector = (
        LightChangeDetector(threshold=light_threshold, notifier=notifier)
        if detect_lights else None
    )

    last_centers: dict[int, tuple[int, int]] = {}
    last_cross_at: dict[int, float] = {}
    counts = {"in": 0, "out": 0}

    fps_t = time.time()
    fps_frames = 0
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Keep a pristine copy for recording (no overlays)
            clean_frame = frame.copy() if not record_annotated else None

            if light_detector is not None:
                light_detector.update(frame)

            # Suppress lap's noisy "not enough matching points" line from ByteTrack
            with suppress_stderr_fd():
                results = model.track(
                    frame,
                    conf=conf,
                    classes=[PERSON_CLASS],
                    persist=True,
                    verbose=False,
                )[0]

            count = 0
            current_ids: set[int] = set()
            boxes = results.boxes
            if boxes is not None and boxes.id is not None:
                for box in boxes:
                    tid = int(box.id[0])
                    current_ids.add(tid)
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    c = float(box.conf[0])
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                    if show_line:
                        prev = last_centers.get(tid)
                        if prev is not None:
                            s_prev = signed_side(line_a, line_b, prev)
                            s_curr = signed_side(line_a, line_b, (cx, cy))
                            now = time.time()
                            cooled = now - last_cross_at.get(tid, 0.0) >= cross_cooldown
                            if cooled and s_prev > 0 and s_curr <= 0:
                                counts["in"] += 1
                                last_cross_at[tid] = now
                                print(f"[{time.strftime('%H:%M:%S')}] ID {tid} crossed IN  (in={counts['in']})")
                            elif cooled and s_prev < 0 and s_curr >= 0:
                                counts["out"] += 1
                                last_cross_at[tid] = now
                                print(f"[{time.strftime('%H:%M:%S')}] ID {tid} crossed OUT (out={counts['out']})")
                        last_centers[tid] = (cx, cy)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame, f"#{tid} {c:.2f}", (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
                    )
                    cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
                    count += 1

            # Drop state for IDs that disappeared this frame so memory doesn't grow unbounded
            last_centers = {tid: c for tid, c in last_centers.items() if tid in current_ids}
            last_cross_at = {tid: t for tid, t in last_cross_at.items() if tid in current_ids}

            # Rolling FPS
            fps_frames += 1
            elapsed = time.time() - fps_t
            if elapsed >= 1.0:
                fps = fps_frames / elapsed
                fps_t = time.time()
                fps_frames = 0

            # Draw the virtual line (only when line counting is enabled)
            if show_line:
                cv2.line(frame, line_a, line_b, (255, 0, 255), 2)

            # Top-left HUD
            hud = (
                f"people:{count}  in:{counts['in']}  out:{counts['out']}  fps:{fps:.1f}"
                if show_line
                else f"people:{count}  fps:{fps:.1f}"
            )
            cv2.putText(frame, hud, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # Write to recorder. Default writes the clean copy; --record-annotated keeps overlays.
            if recorder is not None:
                record_target = frame if record_annotated else clean_frame
                recorder.update(record_target, person_present=count > 0, fps=fps)
                # The REC badge is drawn after recorder.update(), so it stays out of the saved file
                if recorder.writer is not None:
                    cv2.circle(frame, (width - 25, 25), 9, (0, 0, 255), -1)
                    cv2.putText(frame, "REC", (width - 65, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow("monitor (q=quit, r=reset)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                counts["in"] = counts["out"] = 0
                print("Counts reset")

    finally:
        if recorder is not None:
            recorder.close()
        if notifier is not None:
            notifier.close()
        cap.release()
        cv2.destroyAllWindows()
    print(f"Final counts: in={counts['in']} out={counts['out']}")


def parse_line(s: str) -> tuple[tuple[int, int], tuple[int, int]]:
    parts = [int(x) for x in s.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("Format must be x1,y1,x2,y2")
    return ((parts[0], parts[1]), (parts[2], parts[3]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Person detection + tracking + line counting + event recording")
    p.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    p.add_argument("--conf", type=float, default=0.4, help="Detection confidence threshold (default 0.4)")
    p.add_argument("--no-record", action="store_true", help="Disable event recording")
    p.add_argument("--line", type=parse_line, default=None,
                   help="Counting line as x1,y1,x2,y2. Default is a vertical line at frame center")
    p.add_argument("--post-seconds", type=float, default=3.0,
                   help="Seconds to keep recording after the last person disappears (default 3)")
    p.add_argument("--cross-cooldown", type=float, default=2.0,
                   help="Per-ID cooldown to avoid duplicate counts from jitter (default 2)")
    p.add_argument("--record-annotated", action="store_true",
                   help="Record video with boxes and HUD baked in (default: clean video)")
    p.add_argument("--notify", action="store_true",
                   help="Send Telegram alerts on event start and the recorded clip on event end "
                        "(reads TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from .env)")
    p.add_argument("--no-line", action="store_true",
                   help="Disable the line crossing counter (just show presence)")
    p.add_argument("--max-clip-seconds", type=float, default=300.0,
                   help="Auto-split long event clips at this many seconds so each clip stays "
                        "under Telegram's 50 MB limit. 0 disables splitting. Default 300.")
    p.add_argument("--event-cooldown", type=float, default=30.0,
                   help="After an event ends, ignore new detections for this many seconds "
                        "to avoid spamming when someone lingers near the door. Default 30.")
    p.add_argument("--detect-lights", action="store_true",
                   help="Also detect sudden room brightness changes (lights on / off) and send "
                        "a Telegram text alert. Recording is not triggered for these events.")
    p.add_argument("--light-threshold", type=float, default=30.0,
                   help="Brightness jump (0-255) above the rolling average that counts as a "
                        "light event. Default 30.")
    p.add_argument("--location", default=None,
                   help="Short label prepended to every Telegram message, e.g. 'dorm'. "
                        "Overrides the LOCATION variable in .env.")
    args = p.parse_args()
    try:
        main(
            camera_index=args.camera,
            conf=args.conf,
            record=not args.no_record,
            line=args.line,
            show_line=not args.no_line,
            post_seconds=args.post_seconds,
            cross_cooldown=args.cross_cooldown,
            record_annotated=args.record_annotated,
            notify=args.notify,
            max_clip_seconds=args.max_clip_seconds,
            event_cooldown=args.event_cooldown,
            detect_lights=args.detect_lights,
            light_threshold=args.light_threshold,
            location=args.location,
        )
    except KeyboardInterrupt:
        print("\nInterrupted")
