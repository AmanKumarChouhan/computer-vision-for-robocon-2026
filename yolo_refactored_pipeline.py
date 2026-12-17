#!/usr/bin/env python3
"""
Refactored Staggered YOLO — 3-Camera Setup (JETSON)
  - Multiprocessing (1 process per camera)
  - Pipeline: final2.pt (find largest box) -> withr1sym.pt (classify based on highest IoU)
  - MJPEG stream → http://localhost:5001
  - ROS2 publisher: /box_detections → [left_type, front_type, right_type]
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
SYM_MODEL_PATH = os.path.join(BASE, "withr1sym.pt")
BOX_MODEL_PATH = os.path.join(BASE, "final2.pt")

CAMERA_IDS    = [6, 2, 4]
CAM_NAMES     = ["FRONT", "LEFT", "RIGHT"]

CONF_LEVEL    = 0.70
BOX_CONF      = 0.85
FRAME_W       = 640
FRAME_H       = 480
YOLO_EVERY_N  = 5
SMOOTH_WINDOW = 3
CAP_BACKEND   = cv2.CAP_V4L2

# ===============================================================
# TYPE ENCODING
# ===============================================================
TYPE_NONE = 0
TYPE_R1   = 1
TYPE_REAL = 2
TYPE_FAKE = 3

YOLO_CLASS_MAP = {
    0: "Fake",
    1: "Real",
    2: "R1",
}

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

def class_index_to_label(cls_int: int) -> str:
    return YOLO_CLASS_MAP.get(int(cls_int), "Unknown")

def encode_type(label: str) -> int:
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
# ===============================================================
class LabelSmoother:
    def __init__(self, window: int = SMOOTH_WINDOW):
        self.window  = window
        self.history = []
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
# IoU COMPUTATION
# ===============================================================
def compute_iou(box1, box2):
    """
    Compute Intersection over Union (IoU) between two bounding boxes.
    box format: [x1, y1, x2, y2]
    """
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
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        torch.cuda.init()
        device = "cuda:0"
        print(f"[{cam_name}] GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = "cpu"
        print(f"[{cam_name}] ⚠️  GPU not found — using CPU")

    # Load symbol classification model (withr1sym)
    try:
        sym_model = YOLO(SYM_MODEL_PATH).to(device)
        sym_model.model.names = {0: "Fake", 1: "Real", 2: "R1"}
        dummy = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        sym_model.predict(dummy, conf=CONF_LEVEL, verbose=False)
        print(f"[{cam_name}] Symbol model ready on {device} ✅")
    except Exception as e:
        print(f"[{cam_name}] Symbol model load failed: {e}")
        return

    # Load box detection model (final2)
    try:
        box_model = YOLO(BOX_MODEL_PATH).to(device)
        box_model.predict(dummy, conf=BOX_CONF, verbose=False)
        print(f"[{cam_name}] Box model ready on {device} ✅")
    except Exception as e:
        print(f"[{cam_name}] Box model load failed: {e}")
        return

    cap = cv2.VideoCapture(cam_id, CAP_BACKEND)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    if not cap.isOpened():
        print(f"[{cam_name}] ❌ Cannot open /dev/video{cam_id}")
        blank  = np.zeros(buf_shape, dtype=np.uint8)
        cv2.putText(blank, f"CAM {cam_id} FAILED",
                    (50, buf_shape[0] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        buf_np = np.frombuffer(shared_buf, dtype=np.uint8).reshape(buf_shape)
        np.copyto(buf_np, blank)
        return

    smoother     = LabelSmoother()
    total_frames = 0
    last_boxes   = None
    buf_np       = np.frombuffer(shared_buf, dtype=np.uint8).reshape(buf_shape)

    # Variables for HUD
    last_area = 0
    last_iou = 0.0

    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        total_frames += 1

        if total_frames % YOLO_EVERY_N == 0:
            
            # STEP 1: Run ONLY final2.pt on the raw RGB frame
            box_results = box_model.predict(frame, conf=BOX_CONF, verbose=False)
            
            largest_box_area = 0
            largest_box_xyxy = None
            
            # STEP 2: Inspect all boxes and keep ONLY the largest one
            if len(box_results[0].boxes) > 0:
                for b in box_results[0].boxes:
                    xyxy = b.xyxy[0].tolist()
                    w = xyxy[2] - xyxy[0]
                    h = xyxy[3] - xyxy[1]
                    area = w * h
                    if area > largest_box_area:
                        largest_box_area = area
                        largest_box_xyxy = xyxy

            if largest_box_xyxy is not None:
                # ── CLASSIFICATION STAGE ──
                # A box exists, so run withr1sym.pt on FULL FRAME (with CLAHE applied as it was trained)
                model_input = apply_clahe(frame)
                sym_results = sym_model.predict(model_input, conf=CONF_LEVEL, verbose=False)
                
                best_iou = 0.0
                best_label = None
                best_conf = 0.0
                best_sym_xyxy = None
                
                # ── MATCHING STAGE ──
                # Match the largest final2 box to the symbols using IoU
                if len(sym_results[0].boxes) > 0:
                    for s in sym_results[0].boxes:
                        s_xyxy = s.xyxy[0].tolist()
                        s_cls = int(s.cls[0])
                        s_conf = float(s.conf[0])
                        s_label = class_index_to_label(s_cls)
                        
                        iou = compute_iou(largest_box_xyxy, s_xyxy)
                        if iou > best_iou:
                            best_iou = iou
                            best_label = s_label
                            best_conf = s_conf
                            best_sym_xyxy = s_xyxy
                
                if best_label is not None:
                    smoother.update(best_label, best_conf)
                    last_area = largest_box_area
                    last_iou = best_iou
                else:
                    # If final2 found a box, but sym_model didn't match anything
                    smoother.clear()
                    last_area = largest_box_area
                    last_iou = 0.0
                    
                # Create debug overlay
                annotated = frame.copy()
                
                # 1. Draw largest final2 box (Yellow)
                bx1, by1, bx2, by2 = map(int, largest_box_xyxy)
                cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0, 255, 255), 2)
                
                # 2. Draw matched symbol box (Color coded)
                if best_label is not None:
                    sx1, sy1, sx2, sy2 = map(int, best_sym_xyxy)
                    color = LABEL_COLOR.get(best_label, (0, 255, 0))
                    cv2.rectangle(annotated, (sx1, sy1), (sx2, sy2), color, 3)
                    
                last_boxes = annotated
            else:
                # STEP 3: If NO final2.pt box exists, publish None, do NOT run withr1sym.pt
                smoother.clear()
                last_boxes = None
                last_area = 0
                last_iou = 0.0

        # Build display frame
        frame_draw = last_boxes.copy() if last_boxes is not None else frame.copy()
        stable_label, stable_conf = smoother.get()

        # ── DISPLAY REQUIREMENTS HUD ──
        # Displaying CAM, AREA, IOU, and CLASS in a structured layout
        display_label = stable_label if stable_label else "None"
        
        hud_lines = [
            f"CAM: {cam_name}",
            f"AREA: {last_area:.0f}",
            f"IOU: {last_iou:.2f}",
            f"CLASS: {display_label}"
        ]
        
        y_offset = 30
        for line in hud_lines:
            cv2.putText(frame_draw, line, (10, y_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y_offset += 25

        # Write to shared memory
        frame_out = cv2.resize(frame_draw, (FRAME_W, FRAME_H))
        np.copyto(buf_np, frame_out)

        try:
            result_queue.put_nowait((stable_label, stable_conf, 0.0)) # Removed savings to match requirements
        except Exception:
            pass

    cap.release()
    print(f"[{cam_name}] Worker stopped.")

# ===============================================================
# MJPEG HTTP SERVER
# ===============================================================
class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True

_DASHBOARD_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>3-Camera YOLO Dashboard</title>
<style>
  * { margin:0; padding:0; box-sizing:border-box; }
  body { background:#111; color:#eee; font-family:monospace;
         display:flex; flex-direction:column; align-items:center;
         min-height:100vh; }
  h1 { margin:18px 0 8px; font-size:1.4em; letter-spacing:2px; }
  .grid { display:flex; flex-wrap:wrap; justify-content:center; gap:10px;
          padding:10px; }
  .cam-box { background:#1a1a1a; border:2px solid #333; border-radius:8px;
             overflow:hidden; text-align:center; }
  .cam-box img { display:block; width:100%; max-width:640px; height:auto; }
  .cam-label { padding:6px; font-size:1.1em; font-weight:bold;
               background:#222; letter-spacing:1px; }
  .status { font-size:0.75em; color:#888; margin-top:4px; }
  .all-link { margin:12px 0; }
  .all-link a { color:#4fc3f7; text-decoration:none; }
</style>
</head><body>
<h1>&#x1F3A5; YOLO 3-Camera Feed</h1>
<div class="grid">
  <div class="cam-box">
    <div class="cam-label">&#x1F7E2; FRONT (video{cam_front})</div>
    <img src="/cam/0" alt="FRONT">
  </div>
  <div class="cam-box">
    <div class="cam-label">&#x1F7E1; LEFT (video{cam_left})</div>
    <img src="/cam/1" alt="LEFT">
  </div>
  <div class="cam-box">
    <div class="cam-label">&#x1F534; RIGHT (video{cam_right})</div>
    <img src="/cam/2" alt="RIGHT">
  </div>
</div>
<div class="all-link">
  <a href="/stream">&#x27A1; Combined stream (all 3 side-by-side)</a>
</div>
<p class="status">MJPEG streams update at ~30 fps &bull; Ctrl+C on terminal to stop</p>
</body></html>"""

def _mjpeg_stream(wfile, send_header, end_headers, frame_fn, stop_event):
    try:
        while not stop_event.is_set():
            img = frame_fn()
            ok, jpeg = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
            if not ok:
                time.sleep(0.033); continue
            data = jpeg.tobytes()
            wfile.write(b"--frame\r\n")
            send_header("Content-type",   "image/jpeg")
            send_header("Content-length", len(data))
            end_headers()
            wfile.write(data)
            wfile.write(b"\r\n")
            time.sleep(0.033)
    except Exception:
        pass

def make_stream_handler(buf_views: list, stop_event: mp.Event):
    class StreamHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            path = self.path.rstrip("/")
            if path.startswith("/cam/"):
                try:
                    idx = int(path.split("/cam/")[1])
                except (ValueError, IndexError):
                    self.send_error(404); return
                if idx < 0 or idx >= len(buf_views):
                    self.send_error(404); return
                self.send_response(200)
                self.send_header("Content-type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                def single_frame(i=idx):
                    f = buf_views[i].copy()
                    if f.shape != (FRAME_H, FRAME_W, 3):
                        return np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
                    return f
                _mjpeg_stream(self.wfile, self.send_header, self.end_headers, single_frame, stop_event)
                return

            if path == "/stream":
                self.send_response(200)
                self.send_header("Content-type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                def combined_frame():
                    frames = []
                    for v in buf_views:
                        f = v.copy()
                        if f.shape == (FRAME_H, FRAME_W, 3):
                            frames.append(f)
                        else:
                            frames.append(np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8))
                    return cv2.hconcat(frames)
                _mjpeg_stream(self.wfile, self.send_header, self.end_headers, combined_frame, stop_event)
                return

            html = _DASHBOARD_HTML.replace("{cam_front}", str(CAMERA_IDS[0])) \
                                  .replace("{cam_left}", str(CAMERA_IDS[1])) \
                                  .replace("{cam_right}", str(CAMERA_IDS[2]))
            self.send_response(200)
            self.send_header("Content-type", "text/html")
            self.end_headers()
            self.wfile.write(html.encode())

    return StreamHandler

# ===============================================================
# ROS2 PUBLISHER
# ===============================================================
class MultiCamPublisher(Node):
    def __init__(self, queues):
        super().__init__("multi_cam_publisher")
        self.queues = queues
        self.pub    = self.create_publisher(Int32MultiArray, "/box_detections", 10)
        self.latest = {name: ("", 0.0, 0.0) for name in CAM_NAMES}
        self.create_timer(1.0 / 30.0, self._publish)

    def _publish(self):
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
            args=(CAMERA_IDS[i], CAM_NAMES[i], shared_bufs[i], buf_shape, queues[i], stop_event),
            daemon=True,
        )
        p.start()
        processes.append(p)
        print(f"[MAIN] Started {CAM_NAMES[i]} worker (/dev/video{CAMERA_IDS[i]})")

    buf_views = [np.frombuffer(shared_bufs[i], dtype=np.uint8).reshape(buf_shape) for i in range(n_cams)]

    handler       = make_stream_handler(buf_views, stop_event)
    server        = ThreadingHTTPServer(("0.0.0.0", 5001), handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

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
