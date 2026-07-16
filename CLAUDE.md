# person-detector

Webcam-based real-time person detection. Open-source, English-only in-repo content.

## Stack

- Python 3.12
- OpenCV (`cv2`) — camera I/O and drawing
- Ultralytics YOLOv8 (`ultralytics`) — primary detector. Uses `yolov8n.pt` on CPU.
- PyTorch (`torch`) — YOLO backend
- `lap` — Hungarian algorithm used by ByteTrack
- `requests` + `python-dotenv` — Telegram bot API + `.env` loading

## Entry points

- `camera_test.py` — list / preview cameras to rule out hardware issues
- `detect.py` — OpenCV HOG fallback. No model file, but inaccurate.
- `detect_yolo.py` — simple YOLOv8 single-frame demo
- `monitor.py` — **main script**: tracking + line counting + event recording (+ optional Telegram)
- `notifier.py` — fire-and-forget Telegram client used by `monitor.py`
- `test_telegram.py` — manual smoke test for the notifier

All scripts open the camera with `cv2.VideoCapture(index, cv2.CAP_DSHOW)` (DSHOW is the most
reliable backend on Windows), use `q` to quit, and catch `KeyboardInterrupt` in `__main__` so
Ctrl+C doesn't dump a traceback.

## monitor.py design

- **Tracking**: `model.track(persist=True)` uses ByteTrack by default. Each box exposes `box.id`.
- **Line crossing**: `signed_side()` is a 2D cross product. The sign tells which side of A->B
  a point is on. Sign change between previous and current center = crossing. Default line is
  vertical at frame center.
  - Direction: positive -> negative side = `IN`, the reverse = `OUT`. For the default vertical
    line, IN is "right-to-left across the frame".
  - **Jitter guard**: bbox centers wobble while on the line, so every track ID has a
    `cross_cooldown` (default 2 s) during which it won't re-trigger. When the ID leaves the
    frame, both its last center and cooldown are dropped to keep memory bounded.
- **Recording**: `EventRecorder` owns a `cv2.VideoWriter`, lazy-inits on first detection, and
  releases `post_seconds` after the last sighting. Default writes a **clean copy** of the frame
  (`clean_frame = frame.copy()` taken before drawing). `--record-annotated` writes the version
  with overlays. The on-screen REC badge is drawn after `recorder.update()`, so it is never
  baked into the saved file.
  - **Event cooldown** (`--event-cooldown`, default 30 s): after an event ends, new detections
    are ignored for this long so someone lingering near a door doesn't spawn a burst of clips.
  - **Clip splitting** (`--max-clip-seconds`, default 300 s, 0 = off): a long event is rotated
    into multiple clips mid-event so each Telegram upload stays under the 50 MB cap. Rotation is
    tagged `is_event_end=False` so it does not start the cooldown timer.
- **Light change detection** (`--detect-lights`): `LightChangeDetector` tracks mean frame
  brightness over a rolling `window_seconds` and fires a Telegram **text** alert (no recording)
  when the delta exceeds `--light-threshold`, then stays quiet for `cooldown` seconds.
- **FPS**: rolling 1-second window. The measured FPS is what the VideoWriter uses, so playback
  speed matches reality.
- **Cleanup**: the capture loop runs inside `try/finally`, so `recorder.close()` (flush + send
  the final clip), `notifier.close()` (await in-flight uploads), `cap.release()`, and
  `cv2.destroyAllWindows()` all run even on Ctrl+C or an unexpected exception mid-loop.

## Telegram notifier

- `notifier.TelegramNotifier` reads `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` via python-dotenv.
  The `.env` file lives next to the script / exe (`app_dir() / ".env"`) and is `.gitignore`d.
  `.env.example` is committed as a template.
- `send_text()` / `send_video()` dispatch to a daemon thread so the main loop never blocks on the
  network. Failures print but do not raise. Dispatched threads are tracked so `close()` can
  `join()` them (bounded by a timeout) before the process exits — otherwise the daemon carrying
  the **final** clip is killed at interpreter shutdown and that upload silently never happens.
- `--location` (or `LOCATION` in `.env`) prepends `[label]` to every message/caption so several
  deployments sharing one chat stay distinguishable. The CLI flag overrides the `.env` value.
- Telegram bot API uploads max 50 MB. When a clip is bigger we fall back to a text-only notice;
  the file stays in `captures/` for the user to retrieve manually.
- `EventRecorder` calls `send_text` when an event starts and `send_video` when it ends. Line
  crossings do **not** notify — they would be too noisy. `LightChangeDetector` sends text only.

## PyInstaller build

`build.bat` runs PyInstaller in `--onedir` mode and bundles:

- `yolov8n.pt` next to the exe so the bundled distribution works offline
- `ultralytics` and `torch` collected with `--collect-all` to drag in their data files

`app_dir()` in `monitor.py` returns `Path(sys.executable).parent` under PyInstaller and
`Path(__file__).parent` otherwise, so `captures/` and `yolov8n.pt` are always resolved relative
to the running binary's directory.

`--onedir` (not `--onefile`) is intentional: onefile extracts a ~500 MB PyTorch payload to a
temp dir at every launch, which is slow and breaks file-relative paths.

## Conventions

- **English everywhere in the repo** (comments, strings, docs) — this project is intended for
  open-source release.
- Model weights (`*.pt`, `*.onnx`) and captured media are gitignored.
- COCO `person` class id = `0`. YOLO calls always pass `classes=[0]`.

## Known quirks

- HOG was trained mostly on frontal standing poses; profile / walking / sitting will be missed.
  YOLO handles these.
- On CPU, YOLOv8n runs at roughly 5–15 FPS. GPU / TensorRT / smaller models would help.
- DSHOW prints `VIDEOIO(DSHOW): backend ... can't be used to capture by index` while probing
  unused indices. Harmless.
