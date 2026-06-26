"""Detect people in the camera feed using OpenCV's built-in HOG descriptor. Press q to quit."""
import time

import cv2


def main(camera_index: int = 0) -> None:
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_index}")

    last_print = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Downscale to speed up detection
        small = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))
        boxes, weights = hog.detectMultiScale(
            small, winStride=(8, 8), padding=(8, 8), scale=1.05
        )

        scale_x = frame.shape[1] / small.shape[1]
        scale_y = frame.shape[0] / small.shape[0]
        for (x, y, w, h), weight in zip(boxes, weights):
            x1 = int(x * scale_x)
            y1 = int(y * scale_y)
            x2 = int((x + w) * scale_x)
            y2 = int((y + h) * scale_y)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"person {float(weight):.2f}",
                (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

        count = len(boxes)
        cv2.putText(
            frame,
            f"people: {count}",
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

        cv2.imshow("person detector (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted")
