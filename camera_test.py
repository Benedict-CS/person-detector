"""List available cameras and preview the first one. Press q to quit."""
import cv2


def list_cameras(max_index: int = 5) -> list[int]:
    available = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                available.append(i)
            cap.release()
    return available


def preview(index: int) -> None:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {index}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera {index} resolution: {width}x{height}")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame read failed")
            break
        cv2.imshow(f"Camera {index} (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    cams = list_cameras()
    print(f"Detected camera indices: {cams}")
    if not cams:
        raise SystemExit("No camera found")
    preview(cams[0])
