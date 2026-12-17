#!/usr/bin/env python3
"""
3-Camera Dataset Collector
==========================
Preprocessing IDENTICAL to yolo_batched_v2.py:
  - Resolution : 640x480
  - Backend    : V4L2 + MJPG
  - Pipeline   : BGR → Gray → CLAHE(clip=2.0, tile=8x8) → 3-ch merge

Filenames are simple sequential (img_00001.jpg) so YOLO annotation
text files (img_00001.txt) pair up cleanly.

A metadata.csv maps every image back to its cube name + camera.

Controls:
  'r'    — set label to REAL
  'f'    — set label to FAKE
  's'    — capture 1 frame from all 3 cameras (3 images saved)
  'q'    — skip current cube
  'exit' — quit

After every SWAP_EVERY captures, the script pauses so you can
swap in a new set of 3 boxes.
"""

import cv2
import numpy as np
import os
import csv
import time

# ── CONFIGURATION ──────────────────────────────────────────────
DATASET_DIR    = "r1dataset/r1clean_images"
CAMERA_IDS     = [6, 2, 4]          # same as yolo_batched_v2.py
CAM_NAMES      = ["FRONT", "LEFT", "RIGHT"]
FRAME_W        = 640
FRAME_H        = 480
CAP_BACKEND    = cv2.CAP_V4L2

IMAGES_PER_CUBE = 10                # captures per cube (each = 3 imgs)
SWAP_EVERY      = 10                # pause after this many captures

# ── CLAHE (exact copy from yolo_batched_v2.py) ────────────────
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def apply_clahe(frame):
    gray       = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe_gray = _CLAHE.apply(gray)
    return cv2.merge([clahe_gray, clahe_gray, clahe_gray])

# ── MAIN ──────────────────────────────────────────────────────
def main():
    os.makedirs(DATASET_DIR, exist_ok=True)

    # --- Helper to find the next available number for a cube+label combo ---
    def next_counter(cube_id, label):
        prefix = f"{cube_id}_{label.lower()}_"
        existing = [f for f in os.listdir(DATASET_DIR)
                    if f.startswith(prefix) and f.endswith(".jpg")]
        if existing:
            nums = [int(f.replace(prefix, "").replace(".jpg", ""))
                    for f in existing]
            return max(nums) + 1
        return 1

    # --- Open metadata CSV (append mode) ---
    csv_path = os.path.join(DATASET_DIR, "metadata.csv")
    csv_exists = os.path.exists(csv_path)
    csv_file   = open(csv_path, "a", newline="")
    csv_writer = csv.writer(csv_file)
    if not csv_exists:
        csv_writer.writerow(["filename", "cube_id", "camera", "capture_num", "label"])

    # --- Open all 3 cameras ---
    caps = []
    for cam_id, cam_name in zip(CAMERA_IDS, CAM_NAMES):
        cap = cv2.VideoCapture(cam_id, CAP_BACKEND)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open /dev/video{cam_id} ({cam_name})")
        else:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"[OK] {cam_name} → /dev/video{cam_id} @ {w}x{h}")
        caps.append(cap)

    total_captures = 0   # counts across all cubes (for swap logic)
    current_label  = "REAL"  # default label, toggle with 'r' / 'f'

    print("\n─── 3-Camera Dataset Collector ───")
    print(f"  Save dir  : {DATASET_DIR}")
    print(f"  Swap every: {SWAP_EVERY} captures")
    print("  Controls  : 'r'=Real | 'f'=Fake | 's'=capture | 'q'=skip")
    print("──────────────────────────────────\n")

    while True:
        cube_id = input("Enter cube name (e.g. 'cube1_real') or 'exit': ").strip()
        if cube_id.lower() == "exit":
            break

        saved_count = 0
        print(f"\nReady for [{cube_id}]. Position boxes and press 's'.\n")

        while saved_count < IMAGES_PER_CUBE:
            # --- Read all 3 cameras ---
            frames_raw = []
            frames_processed = []
            all_ok = True

            for i, cap in enumerate(caps):
                ret, frame = cap.read()
                if not ret:
                    blank = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
                    cv2.putText(blank, f"CAM {CAMERA_IDS[i]} FAIL",
                                (80, FRAME_H // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                    frames_raw.append(blank)
                    frames_processed.append(frames_raw[-1])
                    all_ok = False
                    continue
                frames_raw.append(frame)
                frames_processed.append(apply_clahe(frame))

            # --- Build display (side-by-side with overlay) ---
            label_color = (0, 255, 0) if current_label == "REAL" else (0, 0, 255)
            display_panels = []
            for i, proc in enumerate(frames_processed):
                panel = proc.copy()
                cv2.putText(panel, CAM_NAMES[i], (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(panel, f"Cube: {cube_id}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(panel, f"Saved: {saved_count}/{IMAGES_PER_CUBE}", (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(panel, f"Total: {total_captures} / swap@{SWAP_EVERY}",
                            (10, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                # --- Show current label prominently ---
                cv2.putText(panel, f"LABEL: {current_label}",
                            (10, FRAME_H - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, label_color, 3)
                display_panels.append(panel)

            combined = cv2.hconcat(display_panels)
            cv2.imshow("Dataset Collector [s=capture | q=skip]", combined)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('r'):
                current_label = "REAL"
                print(f"  Label → REAL")
            elif key == ord('f'):
                current_label = "FAKE"
                print(f"  Label → FAKE")
            elif key == ord('s'):
                # --- Save clean preprocessed frame from each camera ---
                counter = next_counter(cube_id, current_label)
                for i, proc in enumerate(frames_processed):
                    fname = f"{cube_id}_{current_label.lower()}_{counter:05d}.jpg"
                    fpath = os.path.join(DATASET_DIR, fname)
                    cv2.imwrite(fpath, proc)
                    csv_writer.writerow([fname, cube_id, CAM_NAMES[i], saved_count, current_label])
                    counter += 1

                saved_count    += 1
                total_captures += 1
                csv_file.flush()

                print(f"  [{cube_id}] [{current_label}] capture {saved_count}/{IMAGES_PER_CUBE}  "
                      f"(total={total_captures}, last: {fname})")

                # --- Flash confirmation ---
                white = np.ones_like(combined, dtype=np.uint8) * 255
                cv2.imshow("Dataset Collector [s=capture | q=skip]", white)
                cv2.waitKey(80)

                # ── SWAP PAUSE ─────────────────────────────────────
                if total_captures % SWAP_EVERY == 0:
                    print(f"\n{'='*50}")
                    print(f"  *** SWAP BOXES NOW ***  ({total_captures} captures done)")
                    print(f"  Press 's' in the window when ready to continue...")
                    print(f"{'='*50}\n")

                    # Show swap screen
                    swap_screen = np.zeros_like(combined, dtype=np.uint8)
                    cv2.putText(swap_screen, "SWAP BOXES NOW",
                                (combined.shape[1]//2 - 250, combined.shape[0]//2 - 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
                    cv2.putText(swap_screen, f"{total_captures} captures done",
                                (combined.shape[1]//2 - 180, combined.shape[0]//2 + 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                    cv2.putText(swap_screen, "Press 's' to continue",
                                (combined.shape[1]//2 - 200, combined.shape[0]//2 + 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
                    cv2.imshow("Dataset Collector [s=capture | q=skip]", swap_screen)

                    # Wait until 's' is pressed
                    while True:
                        k = cv2.waitKey(100) & 0xFF
                        if k == ord('s'):
                            break
                        if k == ord('q'):
                            break

            elif key == ord('q'):
                print(f"  Skipping [{cube_id}]...")
                break

        if saved_count == IMAGES_PER_CUBE:
            print(f"  ✓ {cube_id} complete! "
                  f"({IMAGES_PER_CUBE} captures × 3 cams = {IMAGES_PER_CUBE * 3} images)\n")

    # --- Cleanup ---
    csv_file.close()
    for cap in caps:
        cap.release()
    cv2.destroyAllWindows()
    print(f"\nDone. {total_captures * 3} total images saved in {DATASET_DIR}/")
    print(f"Metadata: {csv_path}")


if __name__ == "__main__":
    main()
