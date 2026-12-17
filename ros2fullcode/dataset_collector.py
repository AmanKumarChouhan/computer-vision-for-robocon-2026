#!/usr/bin/env python3
"""
DATASET COLLECTOR — Standalone (no ROS 2)
==========================================
Runs all 3 cameras with the same CLAHE preprocessing + dual YOLO models as
newfinal.py. OpenCV imshow window shows all cameras side-by-side with HUD.

Keyboard controls (click the OpenCV window first):
  S  — Toggle clean video recording (CLAHE grayscale, NO overlays)
  C  — Capture screenshot (with full HUD overlay) from all 3 cams
  Q  — Quit cleanly

Output structure:
  dataset_collector_output/
  ├── videos/
  │   ├── session_001/FRONT.avi  LEFT.avi  RIGHT.avi
  │   └── session_002/ ...
  └── screenshots/
      ├── FRONT_001.jpg  LEFT_001.jpg  RIGHT_001.jpg
      └── ...
"""

import cv2
import torch
import numpy as np
import threading
import time
import os
import ctypes
import multiprocessing as mp
from collections import Counter
from ultralytics import YOLO

# ===============================================================
# CONFIG  (mirrors newfinal.py exactly)
# ===============================================================
BASE           = os.path.dirname(os.path.abspath(__file__))
SYM_MODEL_PATH = os.path.join(BASE, "twothousahndimges.pt")
BOX_MODEL_PATH = os.path.join(BASE, "largestboxmodel.pt")

CAMERA_IDS  = [2, 0, 4]          # FRONT, LEFT, RIGHT
CAM_NAMES   = ["FRONT", "LEFT", "RIGHT"]

FRAME_W       = 640
FRAME_H       = 480
YOLO_EVERY_N  = 5
SMOOTH_WINDOW = 3
CONF_LEVEL    = 0.70
BOX_CONF      = 0.5
MIN_IOU       = 0.0
CAP_BACKEND   = cv2.CAP_V4L2

# Output directory
OUT_DIR        = os.path.join(BASE, "..", "dataset_collector_output")
VIDEOS_DIR     = os.path.join(OUT_DIR, "videos")
SCREENSHOTS_DIR = os.path.join(OUT_DIR, "screenshots")

# ===============================================================
# TYPE ENCODING  (mirrors newfinal.py)
# ===============================================================
YOLO_CLASS_MAP = {0: "Fake", 1: "Real", 2: "R1"}
LABEL_COLOR    = {
    "Real": (0, 255, 0),
    "Fake": (0, 0, 255),
    "R1":   (255, 165, 0),
}

def class_index_to_label(cls_int: int) -> str:
    return YOLO_CLASS_MAP.get(int(cls_int), "Unknown")

# ===============================================================
# CLAHE  (identical to newfinal.py)
# ===============================================================
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def apply_clahe(frame: np.ndarray) -> np.ndarray:
    """BGR → CLAHE grayscale → 3-channel grayscale (same as production)."""
    gray       = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe_gray = _CLAHE.apply(gray)
    return cv2.merge([clahe_gray, clahe_gray, clahe_gray])

# ===============================================================
# IoU  (mirrors newfinal.py)
# ===============================================================
def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0

# ===============================================================
# LABEL SMOOTHER  (mirrors newfinal.py)
# ===============================================================
class LabelSmoother:
    def __init__(self, window: int = SMOOTH_WINDOW):
        self.window  = window
        self.history = []
        self.current = ""

    def update(self, label: str):
        if label:
            self.history.append(label)
            if len(self.history) > self.window:
                self.history.pop(0)
        if not self.history:
            return self.current
        top_label, top_count = Counter(self.history).most_common(1)[0]
        if top_count >= 2:
            self.current = top_label
        return self.current

    def get(self) -> str:
        return self.current

    def clear(self):
        self.history.clear()
        self.current = ""

# ===============================================================
# OUTPUT DIRECTORY HELPERS
# ===============================================================
def ensure_dirs():
    os.makedirs(VIDEOS_DIR,      exist_ok=True)
    os.makedirs(SCREENSHOTS_DIR, exist_ok=True)

def next_session_dir():
    """Find the next session_XXX folder that doesn't exist yet."""
    i = 1
    while True:
        d = os.path.join(VIDEOS_DIR, f"session_{i:03d}")
        if not os.path.exists(d):
            os.makedirs(d)
            return d, i
        i += 1

def next_screenshot_index():
    """Find the next available screenshot index (shared across all cams)."""
    i = 1
    while True:
        # Check if ANY camera file with this index already exists
        existing = [
            os.path.join(SCREENSHOTS_DIR, f"{n}_{i:03d}.jpg")
            for n in CAM_NAMES
        ]
        if not any(os.path.exists(p) for p in existing):
            return i
        i += 1

# ===============================================================
# CAMERA WORKER PROCESS  (pure I/O, no inference)
# ===============================================================
def cam_worker(cam_id, cam_name, shared_buf, buf_shape, stop_event):
    """Captures raw frames and writes them to shared memory."""
    cap = cv2.VideoCapture(cam_id, CAP_BACKEND)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    buf_np = np.frombuffer(shared_buf, dtype=np.uint8).reshape(buf_shape)

    if not cap.isOpened():
        print(f"\033[91m[{cam_name}] ❌  Cannot open /dev/video{cam_id}\033[0m")
        blank = np.zeros(buf_shape, dtype=np.uint8)
        cv2.putText(blank, f"CAM {cam_id} FAILED",
                    (50, buf_shape[0] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        np.copyto(buf_np, blank)
        return

    print(f"[{cam_name}] /dev/video{cam_id} opened ✔")

    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue
        np.copyto(buf_np, frame)

    cap.release()
    print(f"[{cam_name}] Worker stopped.")

# ===============================================================
# INFERENCE THREAD
# ===============================================================
class InferenceThread(threading.Thread):
    """
    Reads raw frames from shared memory, applies CLAHE, runs both YOLO models
    in batch, and updates self.huds[] for display and self.clean_frames[] for
    clean recording.
    """
    def __init__(self, raw_views, stop_event):
        super().__init__(daemon=True)
        self.raw_views   = raw_views
        self.stop_event  = stop_event

        # HUD data — one dict per camera
        self.huds = [
            {
                "box":      None,   # [x1,y1,x2,y2] of largest box detection
                "sym":      None,   # [x1,y1,x2,y2] of best symbol match
                "label":    None,   # stable label string
                "iou":      0.0,
                "area":     0,
                "center_x": 0,
            }
            for _ in range(len(CAMERA_IDS))
        ]

        # Clean CLAHE frames (no overlays) — written here, read by recorder
        self.clean_frames = [
            np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
            for _ in range(len(CAMERA_IDS))
        ]

        # Display frames (with HUD) — written here, read by display loop
        self.display_frames = [
            np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
            for _ in range(len(CAMERA_IDS))
        ]

        self.smoothers   = [LabelSmoother() for _ in range(len(CAMERA_IDS))]
        self.total_frames = 0
        self._lock        = threading.Lock()

    def run(self):
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(f"[INFERENCE] Using device: {device}")

        try:
            box_model = YOLO(BOX_MODEL_PATH).to(device)
            sym_model = YOLO(SYM_MODEL_PATH).to(device)
            sym_model.model.names = {0: "Fake", 1: "Real", 2: "R1"}

            # Warm up
            dummy = [np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)] * 3
            box_model.predict(dummy, conf=BOX_CONF,   verbose=False)
            sym_model.predict(dummy, conf=CONF_LEVEL, verbose=False)
            print("[INFERENCE] Models ready ✔")
        except Exception as e:
            print(f"\033[91m[INFERENCE] FATAL model load error: {e}\033[0m")
            return

        while not self.stop_event.is_set():
            self.total_frames += 1
            run_yolo = (self.total_frames % YOLO_EVERY_N == 0)

            # 1. Read raw frames from shared memory
            frames = [v.copy() for v in self.raw_views]

            # 2. CLAHE preprocess — these are the CLEAN frames (no overlays)
            preprocessed = [apply_clahe(f) for f in frames]

            with self._lock:
                for i in range(len(CAMERA_IDS)):
                    self.clean_frames[i] = preprocessed[i].copy()

            if run_yolo:
                # -----------------------------------------------
                # BOX MODEL — batch across all 3 cams
                # -----------------------------------------------
                box_results = box_model.predict(
                    preprocessed, conf=BOX_CONF, verbose=False)

                valid_cam_indices     = []
                classification_frames = []
                largest_boxes         = []
                largest_areas         = []

                new_huds = [dict(h) for h in self.huds]  # copy current state

                for i, res in enumerate(box_results):
                    largest_area = 0
                    largest_xyxy = None

                    if len(res.boxes) > 0:
                        for b in res.boxes:
                            xyxy = b.xyxy[0].tolist()
                            area = (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])
                            if area > largest_area:
                                largest_area = area
                                largest_xyxy = xyxy

                    if largest_xyxy is not None:
                        valid_cam_indices.append(i)
                        largest_boxes.append(largest_xyxy)
                        largest_areas.append(largest_area)

                        x1, y1, x2, y2 = map(int, largest_xyxy)
                        cx = int((x1 + x2) / 2)

                        # Print in RED exactly as newfinal.py does
                        print(
                            f"\033[91m{CAM_NAMES[i]}: "
                            f"x1={x1}, y1={y1}, x2={x2}, y2={y2}\033[0m"
                        )

                        new_huds[i].update({
                            "box":      largest_xyxy,
                            "area":     largest_area,
                            "center_x": cx,
                        })
                    else:
                        # No detection — reset spatial fields, keep label
                        self.smoothers[i].clear()
                        new_huds[i].update({
                            "box":      None,
                            "sym":      None,
                            "label":    None,
                            "iou":      0.0,
                            "area":     0,
                            "center_x": 0,
                        })

                # -----------------------------------------------
                # SYM MODEL — batch only over cams with a box
                # -----------------------------------------------
                if classification_frames or valid_cam_indices:
                    sym_batch = [preprocessed[i] for i in valid_cam_indices]
                    if sym_batch:
                        sym_results = sym_model.predict(
                            sym_batch, conf=CONF_LEVEL, verbose=False)

                        for batch_idx, res in enumerate(sym_results):
                            cam_idx = valid_cam_indices[batch_idx]
                            l_box   = largest_boxes[batch_idx]
                            l_area  = largest_areas[batch_idx]

                            best_iou      = 0.0
                            best_label    = None
                            best_sym_xyxy = None

                            if len(res.boxes) > 0:
                                for s in res.boxes:
                                    s_xyxy  = s.xyxy[0].tolist()
                                    s_cls   = int(s.cls[0])
                                    s_label = class_index_to_label(s_cls)
                                    iou     = compute_iou(l_box, s_xyxy)
                                    if iou > best_iou:
                                        best_iou      = iou
                                        best_label    = s_label
                                        best_sym_xyxy = s_xyxy

                            if best_iou < MIN_IOU:
                                best_label    = None
                                best_sym_xyxy = None

                            if best_label is not None:
                                self.smoothers[cam_idx].update(best_label)
                            else:
                                self.smoothers[cam_idx].clear()

                            stable_label = self.smoothers[cam_idx].get()

                            new_huds[cam_idx].update({
                                "sym":   best_sym_xyxy,
                                "label": stable_label,
                                "iou":   best_iou,
                                "area":  l_area,
                            })

                # Commit updated HUD data atomically
                with self._lock:
                    self.huds = new_huds

            # -----------------------------------------------
            # Draw HUD onto display frames
            # -----------------------------------------------
            with self._lock:
                for i in range(len(CAMERA_IDS)):
                    self.display_frames[i] = self._draw_hud(
                        i, preprocessed[i])

            time.sleep(0.001)

    def _draw_hud(self, i, clean_frame: np.ndarray) -> np.ndarray:
        """Draw full HUD overlay on a copy of the clean frame."""
        frame_draw = clean_frame.copy()
        hud = self.huds[i]

        # --- Bounding boxes ---
        if hud["box"] is not None:
            bx1, by1, bx2, by2 = map(int, hud["box"])
            cv2.rectangle(frame_draw, (bx1, by1), (bx2, by2),
                          (0, 255, 255), 2)          # yellow box

        if hud["sym"] is not None and hud["label"]:
            sx1, sy1, sx2, sy2 = map(int, hud["sym"])
            color = LABEL_COLOR.get(hud["label"], (0, 255, 0))
            cv2.rectangle(frame_draw, (sx1, sy1), (sx2, sy2), color, 3)

        display_label = hud["label"] if hud["label"] else "None"

        # --- Text lines (same as localhost HUD + extra bbox line) ---
        if hud["box"] is not None:
            bx1, by1, bx2, by2 = map(int, hud["box"])
            bbox_str = f"BOX: x1={bx1} y1={by1} x2={bx2} y2={by2}"
        else:
            bbox_str = "BOX: None"

        hud_lines = [
            f"CAM: {CAM_NAMES[i]}",
            f"AREA: {hud['area']:.0f}",
            f"IOU: {hud['iou']:.2f}",
            f"CLASS: {display_label}",
            f"CENTER_X: {hud['center_x']}",
            bbox_str,                                 # ← NEW
        ]

        y_offset = 30
        for line in hud_lines:
            cv2.putText(frame_draw, line, (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            y_offset += 25

        return frame_draw

    def get_clean_frames(self):
        """Thread-safe copy of clean (no-overlay) CLAHE frames."""
        with self._lock:
            return [f.copy() for f in self.clean_frames]

    def get_display_frames(self):
        """Thread-safe copy of HUD-annotated frames."""
        with self._lock:
            return [f.copy() for f in self.display_frames]

    def get_huds(self):
        """Thread-safe copy of HUD data dicts."""
        with self._lock:
            return [dict(h) for h in self.huds]

# ===============================================================
# VIDEO WRITER MANAGER
# ===============================================================
class VideoRecorder:
    def __init__(self):
        self.writers      = []
        self.session_dir  = None
        self.session_num  = None
        self.is_recording = False
        self._lock        = threading.Lock()

    def start(self):
        with self._lock:
            if self.is_recording:
                return
            self.session_dir, self.session_num = next_session_dir()
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            self.writers = []
            for name in CAM_NAMES:
                path = os.path.join(self.session_dir, f"{name}.avi")
                w = cv2.VideoWriter(path, fourcc, 20.0, (FRAME_W, FRAME_H))
                self.writers.append(w)
            self.is_recording = True
            print(
                f"\n\033[91m🔴  RECORDING STARTED — session_{self.session_num:03d} "
                f"→ {self.session_dir}\033[0m\n"
            )

    def stop(self):
        with self._lock:
            if not self.is_recording:
                return
            for w in self.writers:
                w.release()
            self.writers      = []
            self.is_recording = False
            print(
                f"\n\033[93m⏹   RECORDING STOPPED — "
                f"session_{self.session_num:03d} saved.\033[0m\n"
            )

    def write(self, clean_frames):
        """Write one frame per camera. Call every loop iteration."""
        with self._lock:
            if not self.is_recording:
                return
            for i, w in enumerate(self.writers):
                w.write(clean_frames[i])

    def toggle(self):
        if self.is_recording:
            self.stop()
        else:
            self.start()

# ===============================================================
# MAIN DISPLAY & CONTROL LOOP
# ===============================================================
def main():
    ensure_dirs()

    # ---- Shared memory for raw camera frames ----
    buf_shape = (FRAME_H, FRAME_W, 3)
    buf_size  = FRAME_H * FRAME_W * 3

    raw_bufs = []
    for _ in range(len(CAMERA_IDS)):
        buf = mp.RawArray(ctypes.c_uint8, buf_size)
        np.frombuffer(buf, dtype=np.uint8)[:] = 0
        raw_bufs.append(buf)

    stop_event = mp.Event()

    # ---- Start camera worker processes ----
    processes = []
    for i in range(len(CAMERA_IDS)):
        p = mp.Process(
            target=cam_worker,
            args=(CAMERA_IDS[i], CAM_NAMES[i], raw_bufs[i],
                  buf_shape, stop_event),
            daemon=True,
        )
        p.start()
        processes.append(p)

    print("[MAIN] Camera workers started. Giving cameras 2 s to warm up...")
    time.sleep(2.0)

    # ---- Create numpy views into shared memory ----
    raw_views = [
        np.frombuffer(buf, dtype=np.uint8).reshape(buf_shape)
        for buf in raw_bufs
    ]

    # ---- Start inference thread ----
    inference = InferenceThread(raw_views, stop_event)
    inference.start()
    print("[MAIN] Inference thread started.")

    # ---- Video recorder ----
    recorder = VideoRecorder()

    # ---- Screenshot counter ----
    screenshot_lock = threading.Lock()

    print("\n" + "="*60)
    print("  DATASET COLLECTOR READY")
    print("  S = toggle recording   C = screenshot   Q = quit")
    print("="*60 + "\n")

    window_name = "Dataset Collector  [S=record  C=screenshot  Q=quit]"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, FRAME_W * 3, FRAME_H)

    try:
        while True:
            # ---- Get current frames from inference thread ----
            clean_frames   = inference.get_clean_frames()
            display_frames = inference.get_display_frames()
            huds           = inference.get_huds()

            # ---- Write to recorder (if active) ----
            recorder.write(clean_frames)

            # ---- Build side-by-side display ----
            # Add recording indicator to FRONT cam header
            if recorder.is_recording:
                indicator = display_frames[0].copy()
                cv2.circle(indicator, (FRAME_W - 20, 20), 10,
                           (0, 0, 255), -1)   # red dot = recording
                cv2.putText(indicator, "REC", (FRAME_W - 55, 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (0, 0, 255), 2)
                display_frames[0] = indicator

            combined = cv2.hconcat(display_frames)
            cv2.imshow(window_name, combined)

            # ---- Keyboard handling ----
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == ord('Q'):
                print("\n[MAIN] Q pressed — shutting down...")
                break

            elif key == ord('s') or key == ord('S'):
                recorder.toggle()

            elif key == ord('c') or key == ord('C'):
                with screenshot_lock:
                    idx = next_screenshot_index()

                # Save all 3 cams (overlay frames, exactly what you see)
                for i, name in enumerate(CAM_NAMES):
                    path = os.path.join(
                        SCREENSHOTS_DIR, f"{name}_{idx:03d}.jpg")
                    cv2.imwrite(path, display_frames[i])

                # Print bbox coords in RED for all 3 cams
                print(f"\n\033[92m📸  Screenshot #{idx:03d} saved\033[0m")
                for i, name in enumerate(CAM_NAMES):
                    hud = huds[i]
                    if hud["box"] is not None:
                        bx1, by1, bx2, by2 = map(int, hud["box"])
                        print(
                            f"\033[91m  [{name}] "
                            f"x1={bx1}  x2={bx2}  "
                            f"y1={by1}  y2={by2}  "
                            f"area={hud['area']:.0f}\033[0m"
                        )
                    else:
                        print(f"  [{name}] no detection")
                print()

    except KeyboardInterrupt:
        print("\n[MAIN] KeyboardInterrupt — shutting down...")

    finally:
        # ---- Clean shutdown ----
        recorder.stop()
        stop_event.set()
        inference.join(timeout=3)

        for p in processes:
            p.terminate()
            p.join(timeout=2)

        cv2.destroyAllWindows()
        print("[MAIN] All done. Goodbye! 👋")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
