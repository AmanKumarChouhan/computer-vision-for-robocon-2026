import cv2
import numpy as np
import multiprocessing as mp
from multiprocessing import shared_memory
import time

FRAME_W = 640
FRAME_H = 480
CHANNELS = 3

CAMERA_IDS = [0, 2, 4]
CAM_NAMES = ["FRONT", "LEFT", "RIGHT"]


def camera_worker(cam_id, shm_name, stop_event):

    shm = shared_memory.SharedMemory(name=shm_name)

    frame_np = np.ndarray(
        (FRAME_H, FRAME_W, CHANNELS),
        dtype=np.uint8,
        buffer=shm.buf
    )

    cap = cv2.VideoCapture(cam_id, cv2.CAP_V4L2)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    print(f"Camera {cam_id} started")

    while not stop_event.is_set():

        ret, frame = cap.read()

        if not ret:
            continue

        np.copyto(frame_np, frame)

    cap.release()
    shm.close()


def main():

    stop_event = mp.Event()

    shms = []
    processes = []

    for cam_id in CAMERA_IDS:

        shm = shared_memory.SharedMemory(
            create=True,
            size=FRAME_H * FRAME_W * CHANNELS
        )

        shms.append(shm)

        p = mp.Process(
            target=camera_worker,
            args=(cam_id, shm.name, stop_event)
        )

        p.start()

        processes.append(p)

    frame_views = []

    for shm in shms:

        frame_views.append(
            np.ndarray(
                (FRAME_H, FRAME_W, CHANNELS),
                dtype=np.uint8,
                buffer=shm.buf
            )
        )

    try:

        while True:

            front = frame_views[0].copy()
            left = frame_views[1].copy()
            right = frame_views[2].copy()

            combined = cv2.hconcat(
                [front, left, right]
            )

            cv2.imshow("3 Cameras", combined)

            if cv2.waitKey(1) == 27:
                break

    finally:

        stop_event.set()

        for p in processes:
            p.join()

        for shm in shms:
            shm.close()
            shm.unlink()

        cv2.destroyAllWindows()


if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()