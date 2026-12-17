#!/usr/bin/env python3
"""
Windows Replay — 3-Camera YOLO (withr1sym.pt) + ROS2
=====================================================
Replays pre-recorded videos with same pipeline as videoround.py:
  - CLAHE preprocessing
  - Label smoothing (majority vote)
  - Proximity filter (area threshold)
  - MJPEG stream → http://localhost:5000
  - ROS2 publisher: /box_detections → [left_type, front_type, right_type]

CAMERA LABEL CORRECTION (from recording):
  front.avi  →  RIGHT camera
  left.avi   →  FRONT camera
  right.avi  →  LEFT camera

CLASS MAPPING:
  index 0  →  Fake   →  TYPE_FAKE = 3
  index 1  →  Real   →  TYPE_REAL = 2
  index 2  →  R1     →  TYPE_R1   = 1
  none     →  None   →  TYPE_NONE = 0

ROS2 TOPIC: /box_detections
  [left, front, right]
  [0, 2, 0]  = front=Real,  left=None, right=None
  [3, 2, 1]  = left=Fake,   front=Real, right=R1

Usage:
    python replay_windows.py
    python replay_windows.py --speed 0.5
    python replay_windows.py --loop
"""

import cv2
import torch
import numpy as np
import time
import os
import sys
import argparse
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from ultralytics import YOLO

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray

# ===============================================================
# CONFIG
# ===============================================================
BASE          = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(BASE, "withr1sym.pt")
DEFAULT_SESSION = os.path.join(BASE, "session_20260510_083353")

# Corrected mapping: file → actual camera position
FILE_TO_CAM = {
    "left.avi":  "FRONT",
    "right.avi": "LEFT",
    "front.avi": "RIGHT",
}

CAM_ORDER     = ["FRONT", "LEFT", "RIGHT"]
CAM_NAMES     = ["FRONT", "LEFT", "RIGHT"]
CONF_LEVEL    = 0.70
FRAME_W       = 640
FRAME_H       = 480
YOLO_EVERY_N  = 5
SMOOTH_WINDOW = 3
MIN_AREA      = 10000

# ── Publish threshold ──────────────────────────────────────────
# Detection is shown on-screen regardless, but only published
# to /box_detections if stable confidence ≥ this value.
PUBLISH_CONF_THRESHOLD = 0.75

# ===============================================================
# TYPE ENCODING (identical to newupdatedwithr1.py)
# ===============================================================
TYPE_NONE = 0
TYPE_R1   = 1
TYPE_REAL = 2
TYPE_FAKE = 3

YOLO_CLASS_MAP = {0: "Fake", 1: "Real", 2: "R1"}

LABEL_COLOR = {
    "Real": (0, 255, 0),
    "Fake": (0, 0, 255),
    "R1":   (255, 165, 0),
}

LABEL_TYPE = {
    "Real": TYPE_REAL,
    "Fake": TYPE_FAKE,
    "R1":   TYPE_R1,
}

def class_index_to_label(cls_int):
    return YOLO_CLASS_MAP.get(int(cls_int), "Unknown")

def encode_type(label):
    return LABEL_TYPE.get(label, TYPE_NONE)

def type_name(t):
    return {0: "None", 1: "R1", 2: "Real", 3: "Fake"}.get(t, "?")

# ===============================================================
# CLAHE
# ===============================================================
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def apply_clahe(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe_gray = _CLAHE.apply(gray)
    return cv2.merge([clahe_gray, clahe_gray, clahe_gray])

# ===============================================================
# LABEL SMOOTHER
# ===============================================================
class LabelSmoother:
    def __init__(self, window=SMOOTH_WINDOW):
        self.window  = window
        self.history = []
        self.current = ""
        self.conf    = 0.0

    def update(self, label, conf):
        if label:
            self.history.append(label)
            if len(self.history) > self.window:
                self.history.pop(0)
        if not self.history:
            return self.current
        top, cnt = Counter(self.history).most_common(1)[0]
        if cnt >= 2:
            self.current = top
            self.conf    = conf
        return self.current

    def get(self):
        return self.current, self.conf

    def clear(self):
        self.history.clear()
        self.current = ""
        self.conf    = 0.0

# ===============================================================
# PER-CAMERA PROCESSOR
# ===============================================================
class CamProcessor:
    def __init__(self, cam_name, video_path, model):
        self.name      = cam_name
        self.model     = model
        self.smoother  = LabelSmoother()
        self.idx       = 0
        self.yolo_runs = 0
        self.last_boxes = None

        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Cannot open: {video_path}")
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps   = self.cap.get(cv2.CAP_PROP_FPS) or 20.0

    def next_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None, "", 0.0, True

        self.idx += 1
        model_input = apply_clahe(frame)

        if self.idx % YOLO_EVERY_N == 0:
            self.yolo_runs += 1
            results = self.model.predict(model_input, conf=CONF_LEVEL, verbose=False)

            best_area, best_cls, best_conf = 0, -1, 0.0
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                area = float((x2 - x1) * (y2 - y1))
                if area > best_area:
                    best_area  = area
                    best_cls   = int(box.cls[0])
                    best_conf  = float(box.conf[0])

            if best_area > MIN_AREA:
                label = class_index_to_label(best_cls)
                self.smoother.update(label, best_conf)
                self.last_boxes = results[0].plot()
                print(f"[{self.name}] cls={best_cls} → {label} conf={best_conf:.2f}")
            else:
                self.smoother.clear()
                self.last_boxes = results[0].plot() if len(results[0].boxes) > 0 else None

        # Build display frame
        frame_draw = self.last_boxes.copy() if self.last_boxes is not None else model_input.copy()
        stable_label, stable_conf = self.smoother.get()

        # HUD
        cv2.putText(frame_draw, f"Frame: {self.idx}/{self.total}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        if stable_label:
            color = LABEL_COLOR.get(stable_label, (255, 255, 255))
            cv2.putText(frame_draw, f"{stable_label}  conf={stable_conf:.2f}",
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        else:
            cv2.putText(frame_draw, "None",
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 2)

        cv2.putText(frame_draw, f"CAM: {self.name} [REPLAY]",
                    (10, FRAME_H - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        return frame_draw, stable_label, stable_conf, False

    def release(self):
        self.cap.release()

# ===============================================================
# MJPEG HTTP SERVER (simple stream only)
# ===============================================================
class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True

_lock = threading.Lock()
_jpeg = None

def update_jpeg(combined):
    global _jpeg
    ok, jpg = cv2.imencode(".jpg", combined, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
    if ok:
        with _lock:
            _jpeg = jpg.tobytes()

class StreamHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-type",
                         "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                with _lock:
                    data = _jpeg
                if data is None:
                    time.sleep(0.05)
                    continue
                self.wfile.write(b"--frame\r\n")
                self.send_header("Content-type", "image/jpeg")
                self.send_header("Content-length", len(data))
                self.end_headers()
                self.wfile.write(data)
                self.wfile.write(b"\r\n")
                time.sleep(0.033)
        except Exception:
            pass

# ===============================================================
# ROS2 PUBLISHER  (identical pattern to newupdatedwithr1.py)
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
class ReplayPublisher(Node):
    """ROS2 node that publishes detection results from replayed videos."""

    def __init__(self):
        super().__init__("replay_cam_publisher")
        self.pub = self.create_publisher(
            Int32MultiArray, "/box_detections", 10)

        # Latest labels + confidences per camera, updated from main loop
        self._latest_lock = threading.Lock()
        self._latest = {name: ("", 0.0) for name in CAM_NAMES}

        # Timer at 30 Hz — same rate as newupdatedwithr1.py
        self.create_timer(1.0 / 30.0, self._publish)

        self.get_logger().info("ReplayPublisher ready.")
        self.get_logger().info("  Topic  : /box_detections")
        self.get_logger().info("  Layout : [left_type, front_type, right_type]")
        self.get_logger().info("  Encode : 0=None  1=R1  2=Real  3=Fake")
        self.get_logger().info(f"  PubThr : {PUBLISH_CONF_THRESHOLD}  (only publish above this)")
        self.get_logger().info("  Classes: class0=Fake  class1=Real  r1kfs=R1")
        self.get_logger().info("  Feed   : http://localhost:5000")

    def update_labels(self, labels_dict, confs_dict):
        """Thread-safe update of per-camera labels + confidences."""
        with self._latest_lock:
            for cam in labels_dict:
                self._latest[cam] = (labels_dict[cam], confs_dict.get(cam, 0.0))

    def _publish(self):
        with self._latest_lock:
            # Only encode label if confidence meets the publish threshold
            def _gate(cam):
                lbl, conf = self._latest.get(cam, ("", 0.0))
                if lbl and conf >= PUBLISH_CONF_THRESHOLD:
                    return encode_type(lbl)
                return TYPE_NONE

            left_type  = _gate("LEFT")
            front_type = _gate("FRONT")
            right_type = _gate("RIGHT")

        msg      = Int32MultiArray()
        msg.data = [left_type, front_type, right_type]
        self.pub.publish(msg)

        self.get_logger().info(
            f"[{left_type},{front_type},{right_type}]  "
            f"LEFT={type_name(left_type):4s}  "
            f"FRONT={type_name(front_type):4s}  "
            f"RIGHT={type_name(right_type):4s}"
        )

# ===============================================================
# MAIN
# ===============================================================
def main():
    parser = argparse.ArgumentParser(description="Windows YOLO Replay + ROS2")
    parser.add_argument("--session", default=DEFAULT_SESSION)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--loop", action="store_true")
    args = parser.parse_args()

    session_dir = args.session
    if not os.path.isdir(session_dir):
        print(f"❌ Session not found: {session_dir}")
        sys.exit(1)

    # Build corrected cam→file mapping
    video_map = {}
    for fname, cam_name in FILE_TO_CAM.items():
        p = os.path.join(session_dir, fname)
        if os.path.exists(p):
            video_map[cam_name] = p

    if not video_map:
        print("❌ No video files found!")
        sys.exit(1)

    # Load YOLO model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n  Loading model on {device}...")
    sys.stdout.flush()

    model = YOLO(args.model).to(device)
    model.model.names = {0: "Fake", 1: "Real", 2: "R1"}

    dummy = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    model.predict(dummy, conf=CONF_LEVEL, verbose=False)
    print(f"  Model ready on {device} ✅")
    print(f"  Classes: {model.model.names}")

    # Start MJPEG server
    server = ThreadingHTTPServer(("0.0.0.0", 5000), StreamHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    # Initialize ROS2
    rclpy.init()
    ros_node = ReplayPublisher()

    # Spin ROS2 in a background thread so main loop can run freely
    ros_spin_thread = threading.Thread(
        target=rclpy.spin, args=(ros_node,), daemon=True)
    ros_spin_thread.start()

    print(f"\n{'='*60}")
    print(f" Windows Replay — 3-Camera YOLO (withr1sym.pt) + ROS2")
    print(f"{'='*60}")
    print(f" Session  : {os.path.basename(session_dir)}")
    print(f" Model    : {os.path.basename(args.model)}")
    print(f" Speed    : {args.speed}x")
    print(f" Cameras  : {list(video_map.keys())}")
    print(f" FEED     : http://localhost:5000")
    print(f" TOPIC    : /box_detections → [left, front, right]")
    print(f" Classes  : class0=Fake(3)  class1=Real(2)  r1kfs=R1(1)")
    print(f" Output   : [left, front, right]")
    print(f"            0=None  1=R1  2=Real  3=Fake")
    print(f" Ctrl+C   : quit")
    print(f"{'='*60}")
    print()
    print(f" Output examples:")
    print(f"   [0, 2, 0] → front=Real,  left=None,  right=None")
    print(f"   [3, 2, 1] → left=Fake,   front=Real, right=R1")
    print(f"   [1, 0, 3] → left=R1,     front=None, right=Fake")
    print(f"   [0, 0, 0] → nothing detected on any camera")
    print(f"{'='*60}\n")
    sys.stdout.flush()

    # Corrected file → camera mapping info
    for fname, cam_name in FILE_TO_CAM.items():
        print(f"  {fname:12s} → {cam_name}")
    print()
    sys.stdout.flush()

    keep_running = True
    while keep_running:
        procs = {}
        for cam in CAM_ORDER:
            if cam in video_map:
                procs[cam] = CamProcessor(cam, video_map[cam], model)
                print(f"  [{cam}] {os.path.basename(video_map[cam])} — "
                      f"{procs[cam].total} frames @ {procs[cam].fps:.0f}fps")
        print()
        sys.stdout.flush()

        src_fps  = list(procs.values())[0].fps if procs else 20.0
        delay    = 1.0 / (src_fps * args.speed)
        gframe   = 0
        done_set = set()

        try:
            while True:
                gframe += 1
                t0 = time.time()
                frames = []
                labels = {}
                confs  = {}

                for cam in CAM_ORDER:
                    if cam not in procs or cam in done_set:
                        blank = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
                        cv2.putText(blank, f"{cam} DONE",
                                    (FRAME_W // 4, FRAME_H // 2),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)
                        frames.append(blank)
                        labels[cam] = ""
                        confs[cam]  = 0.0
                        continue

                    fd, lbl, conf, done = procs[cam].next_frame()
                    if done:
                        done_set.add(cam)
                        blank = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
                        cv2.putText(blank, f"{cam} DONE",
                                    (FRAME_W // 4, FRAME_H // 2),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)
                        frames.append(blank)
                        labels[cam] = ""
                        confs[cam]  = 0.0
                    else:
                        frames.append(fd)
                        labels[cam] = lbl
                        confs[cam]  = conf

                # ── Push labels + confidences to ROS2 publisher ────
                ros_node.update_labels(labels, confs)

                # Update MJPEG stream
                combined = cv2.hconcat(frames) if len(frames) > 1 else frames[0]
                update_jpeg(combined)

                # All cameras done?
                if len(done_set) >= len(procs):
                    if args.loop:
                        print("\n  [REPLAY] All videos finished. Looping...\n")
                        break
                    else:
                        print("\n  [REPLAY] All videos finished.")
                        keep_running = False
                        break

                # Frame pacing
                sleep_t = delay - (time.time() - t0)
                if sleep_t > 0:
                    time.sleep(sleep_t)

        except KeyboardInterrupt:
            print("\n\n[MAIN] Shutting down...")
            keep_running = False

        for p in procs.values():
            p.release()

    server.shutdown()
    ros_node.destroy_node()
    rclpy.shutdown()
    print("[MAIN] Done.")


if __name__ == "__main__":
    main()
