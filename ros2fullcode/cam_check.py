import cv2

print("Checking cameras...\n")

for index in range(10):  # checks /dev/video0 to /dev/video9
    cap = cv2.VideoCapture(index)

    if cap.isOpened():
        ret, frame = cap.read()

        if ret:
            h, w = frame.shape[:2]
            print(f"[FOUND] Camera at index {index}  ->  Resolution: {w}x{h}")
        else:
            print(f"[OPENED] Camera at index {index} but failed to read frame")

        cap.release()
    else:
        print(f"[NONE] No camera at index {index}")

print("\nDone.")