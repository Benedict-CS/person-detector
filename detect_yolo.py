"""Detect people with YOLOv8. First run auto-downloads yolov8n.pt (~6MB). Press q to quit."""
import time

import cv2
from ultralytics import YOLO

PERSON_CLASS = 0  # COCO class id for "person"


def main(camera_index: int = 0, model_name: str = "yolov8n.pt", conf: float = 0.4) -> None:
    print(f"Loading model {model_name}...")
    model = YOLO(model_name)

    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_index}")

    last_print = 0.0
    fps_t = time.time()
    fps_frames = 0
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = model.predict(
            frame, conf=conf, classes=[PERSON_CLASS], verbose=False
        )[0]

        count = 0
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            c = float(box.conf[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"person {c:.2f}",
                (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )
            count += 1

        fps_frames += 1
        if time.time() - fps_t >= 1.0:
            fps = fps_frames / (time.time() - fps_t)
            fps_t = time.time()
            fps_frames = 0

        cv2.putText(
            frame,
            f"people: {count}  fps: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

        now = time.time()
        if count > 0 and now - last_print > 1.0:
            print(f"[{time.strftime('%H:%M:%S')}] {count} person(s) detected")
            last_print = now

        cv2.imshow("yolo person detector (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted")
