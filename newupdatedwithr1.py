#!/usr/bin/env python3
"""
Staggered YOLO — 3-Camera Setup (JETSON)
  - Multiprocessing (1 process per camera)
  - YOLO every N frames, last label held between runs
  - Label smoothing (majority vote of last 3 detections)
  - MJPEG stream → http://localhost:5001
  - ROS2 publisher: /box_detections → [left_type, front_type, right_type]

CLASS MAPPING (from Ultralytics dataset):
  index 0  →  class0  →  Fake   →  TYPE_FAKE = 3
  index 1  →  class1  →  Real   →  TYPE_REAL = 2
  index 2  →  r1kfs   →  R1     →  TYPE_R1   = 1
  none         →  None   →  TYPE_NONE = 0

PUBLISHER OUTPUT EXAMPLE:
  /box_detections → [left, front, right]
  [0, 2, 0]  = front=Real,  left=None, right=None
  [3, 2, 1]  = left=Fake,   front=Real, right=R1
  [1, 0, 3]  = left=R1,     front=None, right=Fake
  [0, 0, 0]  = all cameras see nothing
"""

import cv2
import torch
import numpy as np
import multiprocessing as mp
import ctypes
import threading
import time
import os
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from ultralytics import YOLO

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray

torch.backends.cudnn.benchmark = True

# ===============================================================
# CONFIG
# ===============================================================
BASE       = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "withr1sym.pt")

CAMERA_IDS    = [6, 2, 4]
CAM_NAMES     = ["FRONT", "LEFT", "RIGHT"]

CONF_LEVEL    = 0.70
FRAME_W       = 640
FRAME_H       = 480
YOLO_EVERY_N  = 5
SMOOTH_WINDOW = 3
CAP_BACKEND   = cv2.CAP_V4L2

# ===============================================================
# TYPE ENCODING
# ===============================================================
TYPE_NONE = 0   # nothing detected
TYPE_R1   = 1   # r1kfs   (index 2)
TYPE_REAL = 2   # class1  (index 1) → Real
TYPE_FAKE = 3   # class0  (index 0) → Fake

# ── Ground-truth class index → canonical label ─────────────────
# Keyed on YOLO class INDEX — works even if model.names
# returns generic "0"/"1"/"2" strings (common on Ultralytics platform)
YOLO_CLASS_MAP = {
    0: "Fake",   # class0
    1: "Real",   # class1
    2: "R1",     # r1kfs
}

# ── Label → display color (BGR) ────────────────────────────────
LABEL_COLOR = {
    "Real": (0, 255, 0),     # Green
    "Fake": (0, 0, 255),     # Red
    "R1":   (255, 165, 0),   # Blue-Orange
}

# ── Label → ROS type integer ───────────────────────────────────
LABEL_TYPE = {
    "Real": TYPE_REAL,
    "Fake": TYPE_FAKE,
    "R1":   TYPE_R1,
}

def class_index_to_label(cls_int: int) -> str:
    """Convert raw YOLO class index → 'Fake' / 'Real' / 'R1'.
    Works regardless of what model.names contains."""
    return YOLO_CLASS_MAP.get(int(cls_int), "Unknown")

def encode_type(label: str) -> int:
    """Map label string → ROS integer. Unknown/empty → TYPE_NONE."""
    return LABEL_TYPE.get(label, TYPE_NONE)

# ===============================================================
# CLAHE
# ===============================================================
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def apply_clahe(frame: np.ndarray) -> np.ndarray:
    gray       = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe_gray = _CLAHE.apply(gray)
    return cv2.merge([clahe_gray, clahe_gray, clahe_gray])

# ===============================================================
# LABEL SMOOTHER
# Majority vote over last SMOOTH_WINDOW detections.
# Prevents single-frame mis-classifications from flickering.
# ===============================================================
class LabelSmoother:
    def __init__(self, window: int = SMOOTH_WINDOW):
        self.window  = window
        self.history: list[str] = []
        self.current = ""
        self.conf    = 0.0

    def update(self, label: str, conf: float) -> str:
        if label:
            self.history.append(label)
            if len(self.history) > self.window:
                self.history.pop(0)
        if not self.history:
            return self.current
        top_label, top_count = Counter(self.history).most_common(1)[0]
        if top_count >= 2:
            self.current = top_label
            self.conf    = conf
        return self.current

    def get(self) -> tuple:
        return self.current, self.conf

    def clear(self):
        self.history.clear()
        self.current = ""
        self.conf    = 0.0

# ===============================================================
# CAMERA WORKER
# ===============================================================
def cam_worker(
    cam_id:       int,
    cam_name:     str,
    shared_buf:   mp.RawArray,
    buf_shape:    tuple,
    result_queue: mp.Queue,
    stop_event:   mp.Event,
):
    # ── CUDA init inside worker (spawn creates fresh process) ───
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        torch.cuda.init()
        device = "cuda:0"
        print(f"[{cam_name}] GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = "cpu"
        print(f"[{cam_name}] ⚠️  GPU not found — using CPU")

    # ── Load model ──────────────────────────────────────────────
    try:
        model = YOLO(MODEL_PATH).to(device)
        # Force correct names regardless of what the .pt file stores
        model.model.names = {0: "Fake", 1: "Real", 2: "R1"}
        # Warm up CUDA kernels
        dummy = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        model.predict(dummy, conf=CONF_LEVEL, verbose=False)
        print(f"[{cam_name}] Model ready on {device} ✅")
        print(f"[{cam_name}] Classes: {model.model.names}")
    except Exception as e:
        print(f"[{cam_name}] Model load failed: {e}")
        return

    # ── Open camera ─────────────────────────────────────────────
    cap = cv2.VideoCapture(cam_id, CAP_BACKEND)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    if not cap.isOpened():
        print(f"[{cam_name}] ❌ Cannot open /dev/video{cam_id} — writing blank frame")
        blank  = np.zeros(buf_shape, dtype=np.uint8)
        cv2.putText(blank, f"CAM {cam_id} FAILED",
                    (50, buf_shape[0] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        buf_np = np.frombuffer(shared_buf, dtype=np.uint8).reshape(buf_shape)
        np.copyto(buf_np, blank)
        return

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[{cam_name}] /dev/video{cam_id} opened — {actual_w}x{actual_h}")

    smoother     = LabelSmoother()
    total_frames = 0
    yolo_runs    = 0
    last_boxes   = None   # holds last YOLO annotated frame between runs
    prev_time    = time.time()
    buf_np       = np.frombuffer(shared_buf, dtype=np.uint8).reshape(buf_shape)

    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        total_frames += 1
        model_input   = apply_clahe(frame)

        # ── YOLO inference every N frames ──────────────────────
        if total_frames % YOLO_EVERY_N == 0:
            yolo_runs += 1
            results = model.predict(model_input, conf=CONF_LEVEL, verbose=False)

            if len(results[0].boxes) > 0:
                cls_int = int(results[0].boxes[0].cls[0])
                conf    = float(results[0].boxes[0].conf[0])
                label   = class_index_to_label(cls_int)

                print(f"[{cam_name}] cls={cls_int} → {label} conf={conf:.2f}")

                smoother.update(label, conf)
                last_boxes = results[0].plot()   # ← hold annotated frame
            else:
                smoother.clear()
                last_boxes = None

        # ── Build display frame ─────────────────────────────────
        # Hold last_boxes between YOLO runs so feed never goes blank
        frame_draw             = last_boxes.copy() if last_boxes is not None else model_input.copy()
        stable_label, stable_conf = smoother.get()

        # ── FPS ────────────────────────────────────────────────
        now       = time.time()
        fps       = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        savings   = (1.0 - yolo_runs / max(total_frames, 1)) * 100

        # ── HUD overlays ───────────────────────────────────────
        cv2.putText(frame_draw, f"FPS: {fps:.1f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if stable_label:
            color = LABEL_COLOR.get(stable_label, (255, 255, 255))
            cv2.putText(frame_draw,
                        f"{stable_label}  conf={stable_conf:.2f}",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        else:
            cv2.putText(frame_draw, "None",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 2)

        cv2.putText(frame_draw,
                    f"CAM: {cam_name} [idx={cam_id}] | YOLO/{YOLO_EVERY_N}",
                    (10, FRAME_H - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(frame_draw, f"GPU Savings: {savings:.0f}%",
                    (10, FRAME_H - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        # ── Write to shared memory ──────────────────────────────
        frame_out = cv2.resize(frame_draw, (FRAME_W, FRAME_H))
        np.copyto(buf_np, frame_out)

        try:
            result_queue.put_nowait((stable_label, stable_conf, savings))
        except Exception:
            pass

    cap.release()
    print(f"[{cam_name}] Worker stopped.")

# ===============================================================
# MJPEG HTTP SERVER
# ===============================================================
class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True

def make_stream_handler(buf_views: list, stop_event: mp.Event):
    class StreamHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-type",
                             "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while not stop_event.is_set():
                    frames = []
                    for v in buf_views:
                        f = v.copy()
                        if f.shape == (FRAME_H, FRAME_W, 3):
                            frames.append(f)
                        else:
                            frames.append(
                                np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8))

                    combined = cv2.hconcat(frames)
                    ok, jpeg = cv2.imencode(
                        ".jpg", combined,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 60])
                    if not ok:
                        time.sleep(0.033)
                        continue

                    data = jpeg.tobytes()
                    self.wfile.write(b"--frame\r\n")
                    self.send_header("Content-type",   "image/jpeg")
                    self.send_header("Content-length", len(data))
                    self.end_headers()
                    self.wfile.write(data)
                    self.wfile.write(b"\r\n")
                    time.sleep(0.033)
            except Exception:
                pass

    return StreamHandler

# ===============================================================
# ROS2 PUBLISHER
#
# TOPIC: /box_detections
# TYPE:  std_msgs/Int32MultiArray
# DATA:  [left_type, front_type, right_type]
#
# ENCODING:
#   0 = None  (nothing detected or below confidence)
#   1 = R1    (r1kfs symbol, class index 2)
#   2 = Real  (class1)
#   3 = Fake  (class0)
#
# EXAMPLES:
#   [0, 2, 0]  → front=Real,  left=None,  right=None
#   [3, 2, 1]  → left=Fake,   front=Real, right=R1
#   [1, 0, 3]  → left=R1,     front=None, right=Fake
#   [2, 2, 2]  → all cameras see Real
#   [0, 0, 0]  → nothing detected on any camera
#   [3, 3, 3]  → all cameras see Fake
# ===============================================================
class MultiCamPublisher(Node):
    def __init__(self, queues):
        super().__init__("multi_cam_publisher")
        self.queues = queues
        self.pub    = self.create_publisher(
            Int32MultiArray, "/box_detections", 10)
        self.latest = {name: ("", 0.0, 0.0) for name in CAM_NAMES}
        self.create_timer(1.0 / 30.0, self._publish)

        self.get_logger().info("MultiCamPublisher ready.")
        self.get_logger().info("  Topic  : /box_detections")
        self.get_logger().info("  Layout : [left_type, front_type, right_type]")
        self.get_logger().info("  Encode : 0=None  1=R1  2=Real  3=Fake")
        self.get_logger().info("  Classes: class0=Fake  class1=Real  r1kfs=R1")
        self.get_logger().info("  Feed   : http://localhost:5000")

    def _publish(self):
        # Drain queues — keep only latest per camera
        for i, name in enumerate(CAM_NAMES):
            try:
                while True:
                    self.latest[name] = self.queues[i].get_nowait()
            except Exception:
                pass

        left_type  = encode_type(self.latest["LEFT"][0])
        front_type = encode_type(self.latest["FRONT"][0])
        right_type = encode_type(self.latest["RIGHT"][0])

        msg      = Int32MultiArray()
        msg.data = [left_type, front_type, right_type]
        self.pub.publish(msg)

        # Human readable log
        def name(t):
            return {0:"None", 1:"R1", 2:"Real", 3:"Fake"}.get(t, "?")

        self.get_logger().info(
            f"[{left_type},{front_type},{right_type}]  "
            f"LEFT={name(left_type)}  "
            f"FRONT={name(front_type)}  "
            f"RIGHT={name(right_type)}"
        )

# ===============================================================
# MAIN
# ===============================================================
def main():
    n_cams    = len(CAMERA_IDS)
    buf_shape = (FRAME_H, FRAME_W, 3)
    buf_size  = FRAME_H * FRAME_W * 3

    # Pre-fill with black so MJPEG server never encodes garbage
    shared_bufs = []
    for _ in range(n_cams):
        buf = mp.RawArray(ctypes.c_uint8, buf_size)
        np.frombuffer(buf, dtype=np.uint8)[:] = 0
        shared_bufs.append(buf)

    queues     = [mp.Queue(maxsize=5) for _ in range(n_cams)]
    stop_event = mp.Event()

    processes = []
    for i in range(n_cams):
        p = mp.Process(
            target=cam_worker,
            args=(CAMERA_IDS[i], CAM_NAMES[i], shared_bufs[i],
                  buf_shape, queues[i], stop_event),
            daemon=True,
        )
        p.start()
        processes.append(p)
        print(f"[MAIN] Started {CAM_NAMES[i]} worker (/dev/video{CAMERA_IDS[i]})")

    buf_views = [
        np.frombuffer(shared_bufs[i], dtype=np.uint8).reshape(buf_shape)
        for i in range(n_cams)
    ]

    handler       = make_stream_handler(buf_views, stop_event)
    server        = ThreadingHTTPServer(("0.0.0.0", 5001), handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    print("\n=======================================================")
    print(" Staggered YOLO — JETSON 3-Camera Setup")
    print(f" Cameras  : /dev/video{CAMERA_IDS[0]}  "
          f"/dev/video{CAMERA_IDS[1]}  "
          f"/dev/video{CAMERA_IDS[2]}")
    print(f" YOLO     : every {YOLO_EVERY_N} frames")
    print(f" Smoother : window={SMOOTH_WINDOW} (majority vote)")
    print(" Classes  : class0=Fake(3)  class1=Real(2)  r1kfs=R1(1)")
    print(" FEED     : http://localhost:5000")
    print(" TOPIC    : /box_detections → [left, front, right]")
    print("            0=None  1=R1  2=Real  3=Fake")
    print(" Ctrl+C   : quit")
    print("=======================================================")
    print()
    print(" Publisher examples:")
    print("   [0, 2, 0] → front=Real,  left=None,  right=None")
    print("   [3, 2, 1] → left=Fake,   front=Real, right=R1")
    print("   [1, 0, 3] → left=R1,     front=None, right=Fake")
    print("   [0, 0, 0] → nothing detected on any camera")
    print("=======================================================\n")

    rclpy.init()
    node = MultiCamPublisher(queues)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        print("\n[MAIN] Shutting down...")
        stop_event.set()
        server.shutdown()
        for p in processes:
            p.join(timeout=3)
        node.destroy_node()
        rclpy.shutdown()
        print("[MAIN] Done.")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()