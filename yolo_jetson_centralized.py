#!/usr/bin/env python3
"""
Centralized Classifier YOLO — 3-Camera Setup (NVIDIA JETSON OPTIMIZED)

Architecture:
- Camera Workers (3x): Only run `final2.pt`. Dump raw frames to zero-copy shared memory.
- Main Process (1x): Runs `withr1sym.pt`. Reads frames directly from shared memory.
- Multiprocessing Queues: ONLY carry tiny metadata dictionaries (no massive image copying).
- Memory Footprint: Reduced from 6 YOLO models down to 4 YOLO models on the GPU.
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
MIN_IOU       = 0.30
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

def class_index_to_label(cls_int: int) -> str:
    return YOLO_CLASS_MAP.get(int(cls_int), "Unknown")

def encode_type(label: str) -> int:
    return {"Real": TYPE_REAL, "Fake": TYPE_FAKE, "R1": TYPE_R1}.get(label, TYPE_NONE)

# ===============================================================
# UTILITIES
# ===============================================================
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def apply_clahe(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe_gray = _CLAHE.apply(gray)
    return cv2.merge([clahe_gray, clahe_gray, clahe_gray])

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

class LabelSmoother:
    def __init__(self, window: int = SMOOTH_WINDOW):
        self.window = window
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
# CAMERA WORKER (CHILD PROCESS)
# ===============================================================
def cam_worker(cam_id: int, cam_idx: int, shared_raw_buf: mp.RawArray, buf_shape: tuple, meta_queue: mp.Queue, stop_event: mp.Event):
    """
    Responsibilities:
    - Captures frames from USB camera.
    - Writes frames directly into `shared_raw_buf` (zero-copy shared memory).
    - Runs ONLY `final2.pt` to locate the largest box.
    - NEVER loads the heavy classification model (`withr1sym.pt`).
    - Sends a tiny dictionary (metadata) through `meta_queue`, skipping massive image copying.
    """
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        torch.cuda.init()
        device = "cuda:0"
    else:
        device = "cpu"

    try:
        box_model = YOLO(BOX_MODEL_PATH).to(device)
        dummy = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        box_model.predict(dummy, conf=BOX_CONF, verbose=False)
        print(f"[{CAM_NAMES[cam_idx]}] final2.pt ready on {device}")
    except Exception as e:
        print(f"[{CAM_NAMES[cam_idx]}] Box model load failed: {e}")
        return

    cap = cv2.VideoCapture(cam_id, CAP_BACKEND)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    raw_buf_np = np.frombuffer(shared_raw_buf, dtype=np.uint8).reshape(buf_shape)

    if not cap.isOpened():
        print(f"[{CAM_NAMES[cam_idx]}] Cannot open video{cam_id}")
        return

    total_frames = 0
    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        total_frames += 1

        # WRITE ZERO-COPY SHARED MEMORY: Instantly available to Main Process
        np.copyto(raw_buf_np, frame)

        if total_frames % YOLO_EVERY_N == 0:
            box_results = box_model.predict(frame, conf=BOX_CONF, verbose=False)
            
            largest_area = 0
            largest_xyxy = None
            
            if len(box_results[0].boxes) > 0:
                for b in box_results[0].boxes:
                    xyxy = b.xyxy[0].tolist()
                    area = (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])
                    if area > largest_area:
                        largest_area = area
                        largest_xyxy = xyxy

            if largest_xyxy is not None:
                meta = {
                    "cam_idx": cam_idx,
                    "box_present": True,
                    "largest_box_xyxy": largest_xyxy,
                    "largest_box_area": largest_area
                }
            else:
                meta = {
                    "cam_idx": cam_idx,
                    "box_present": False
                }
                
            try:
                # ONLY SEND METADATA (avoids copying 0.9MB frames over queues)
                meta_queue.put_nowait(meta)
            except Exception:
                pass

    cap.release()
    print(f"[{CAM_NAMES[cam_idx]}] Stopped.")

# ===============================================================
# MAIN PROCESS CLASSIFIER & ROS2 PUBLISHER
# ===============================================================
class CentralizedPublisher(Node):
    """
    Responsibilities:
    - Loads exactly ONE instance of the heavy `withr1sym.pt` classifier.
    - Reads zero-copy shared memory frames ONLY when a box is detected.
    - Draws the HUD graphics onto a separate display buffer for the MJPEG stream.
    - Publishes the final Int32MultiArray topic to ROS 2.
    """
    def __init__(self, raw_views, display_views, meta_queues):
        super().__init__("multi_cam_publisher")
        self.raw_views = raw_views
        self.display_views = display_views
        self.meta_queues = meta_queues
        
        self.smoothers = [LabelSmoother() for _ in range(len(CAMERA_IDS))]
        self.huds = [{"box": None, "sym": None, "label": None, "iou": 0.0, "area": 0} for _ in range(len(CAMERA_IDS))]
        
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.sym_model = YOLO(SYM_MODEL_PATH).to(device)
        self.sym_model.model.names = {0: "Fake", 1: "Real", 2: "R1"}
        dummy = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        self.sym_model.predict(dummy, conf=CONF_LEVEL, verbose=False)
        self.get_logger().info(f"CENTRALIZED Classifier ready on {device}")

        self.pub = self.create_publisher(Int32MultiArray, "/box_detections", 10)
        self.create_timer(1.0 / 30.0, self.update_loop)

    def update_loop(self):
        for i in range(len(self.meta_queues)):
            meta = None
            try:
                while True:
                    meta = self.meta_queues[i].get_nowait()
            except Exception:
                pass
                
            if meta is not None:
                self.process_classification(meta, i)
            
            self.draw_and_update_display(i)

        # Publish exactly as required: [left, front, right]
        # Indices: 0=FRONT, 1=LEFT, 2=RIGHT
        left_type  = encode_type(self.smoothers[1].get())
        front_type = encode_type(self.smoothers[0].get())
        right_type = encode_type(self.smoothers[2].get())

        msg = Int32MultiArray()
        msg.data = [left_type, front_type, right_type]
        self.pub.publish(msg)

    def process_classification(self, meta, cam_idx):
        if not meta["box_present"]:
            self.smoothers[cam_idx].clear()
            self.huds[cam_idx] = {"box": None, "sym": None, "label": None, "iou": 0.0, "area": 0}
            return

        # Fetch frame from shared memory
        frame = self.raw_views[cam_idx].copy()
        largest_box = meta["largest_box_xyxy"]
        area = meta["largest_box_area"]
        
        # Apply CLAHE on the FULL FRAME
        model_input = apply_clahe(frame)
        sym_results = self.sym_model.predict(model_input, conf=CONF_LEVEL, verbose=False)
        
        best_iou = 0.0
        best_label = None
        best_sym_xyxy = None
        
        if len(sym_results[0].boxes) > 0:
            for s in sym_results[0].boxes:
                s_xyxy = s.xyxy[0].tolist()
                s_cls = int(s.cls[0])
                s_label = class_index_to_label(s_cls)
                
                iou = compute_iou(largest_box, s_xyxy)
                if iou > best_iou:
                    best_iou = iou
                    best_label = s_label
                    best_sym_xyxy = s_xyxy
        
        if best_iou < MIN_IOU:
            best_label = None
            best_sym_xyxy = None
            
        if best_label is not None:
            self.smoothers[cam_idx].update(best_label)
        else:
            self.smoothers[cam_idx].clear()
            
        self.huds[cam_idx] = {
            "box": largest_box,
            "sym": best_sym_xyxy,
            "label": best_label,
            "iou": best_iou,
            "area": area
        }

    def draw_and_update_display(self, cam_idx):
        frame_draw = self.raw_views[cam_idx].copy()
        hud = self.huds[cam_idx]
        
        if hud["box"] is not None:
            bx1, by1, bx2, by2 = map(int, hud["box"])
            cv2.rectangle(frame_draw, (bx1, by1), (bx2, by2), (0, 255, 255), 2)
            
        if hud["sym"] is not None and hud["label"]:
            sx1, sy1, sx2, sy2 = map(int, hud["sym"])
            color = LABEL_COLOR.get(hud["label"], (0, 255, 0))
            cv2.rectangle(frame_draw, (sx1, sy1), (sx2, sy2), color, 3)
            
        display_label = self.smoothers[cam_idx].get()
        if not display_label:
            display_label = "None"
            
        hud_lines = [
            f"CAM: {CAM_NAMES[cam_idx]}",
            f"AREA: {hud['area']:.0f}",
            f"IOU: {hud['iou']:.2f}",
            f"CLASS: {display_label}"
        ]
        
        y_offset = 30
        for line in hud_lines:
            cv2.putText(frame_draw, line, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y_offset += 25
            
        # Write to display buffer for MJPEG server
        np.copyto(self.display_views[cam_idx], frame_draw)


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
  body { background:#111; color:#eee; font-family:monospace; display:flex; flex-direction:column; align-items:center; min-height:100vh; }
  h1 { margin:18px 0 8px; font-size:1.4em; letter-spacing:2px; }
  .grid { display:flex; flex-wrap:wrap; justify-content:center; gap:10px; padding:10px; }
  .cam-box { background:#1a1a1a; border:2px solid #333; border-radius:8px; overflow:hidden; text-align:center; }
  .cam-box img { display:block; width:100%; max-width:640px; height:auto; }
  .cam-label { padding:6px; font-size:1.1em; font-weight:bold; background:#222; letter-spacing:1px; }
  .status { font-size:0.75em; color:#888; margin-top:4px; }
  .all-link { margin:12px 0; }
  .all-link a { color:#4fc3f7; text-decoration:none; }
</style>
</head><body>
<h1>&#x1F3A5; Centralized YOLO Feed</h1>
<div class="grid">
  <div class="cam-box"><div class="cam-label">&#x1F7E2; FRONT (video{cam_front})</div><img src="/cam/0" alt="FRONT"></div>
  <div class="cam-box"><div class="cam-label">&#x1F7E1; LEFT (video{cam_left})</div><img src="/cam/1" alt="LEFT"></div>
  <div class="cam-box"><div class="cam-label">&#x1F534; RIGHT (video{cam_right})</div><img src="/cam/2" alt="RIGHT"></div>
</div>
<div class="all-link"><a href="/stream">&#x27A1; Combined stream (all 3 side-by-side)</a></div>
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
            send_header("Content-length", str(len(data)))
            end_headers()
            wfile.write(data)
            wfile.write(b"\r\n")
            time.sleep(0.033)
    except Exception:
        pass

def make_stream_handler(display_views: list, stop_event: mp.Event):
    class StreamHandler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_GET(self):
            path = self.path.rstrip("/")
            if path.startswith("/cam/"):
                try: idx = int(path.split("/cam/")[1])
                except Exception: self.send_error(404); return
                if idx < 0 or idx >= len(display_views): self.send_error(404); return
                self.send_response(200)
                self.send_header("Content-type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                def single_frame(): return display_views[idx].copy()
                _mjpeg_stream(self.wfile, self.send_header, self.end_headers, single_frame, stop_event)
                return

            if path == "/stream":
                self.send_response(200)
                self.send_header("Content-type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                def combined_frame():
                    return cv2.hconcat([v.copy() for v in display_views])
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
# MAIN
# ===============================================================
def main():
    n_cams = len(CAMERA_IDS)
    buf_shape = (FRAME_H, FRAME_W, 3)
    buf_size = FRAME_H * FRAME_W * 3

    # Raw frame buffers written by camera workers
    shared_raw_bufs = [mp.RawArray(ctypes.c_uint8, buf_size) for _ in range(n_cams)]
    raw_views = [np.frombuffer(b, dtype=np.uint8).reshape(buf_shape) for b in shared_raw_bufs]
    
    # Display frame buffers updated by the main process
    shared_disp_bufs = [mp.RawArray(ctypes.c_uint8, buf_size) for _ in range(n_cams)]
    disp_views = [np.frombuffer(b, dtype=np.uint8).reshape(buf_shape) for b in shared_disp_bufs]

    for v in disp_views: v[:] = 0
    for v in raw_views: v[:] = 0

    meta_queues = [mp.Queue(maxsize=10) for _ in range(n_cams)]
    stop_event = mp.Event()

    processes = []
    for i in range(n_cams):
        p = mp.Process(
            target=cam_worker,
            args=(CAMERA_IDS[i], i, shared_raw_bufs[i], buf_shape, meta_queues[i], stop_event),
            daemon=True,
        )
        p.start()
        processes.append(p)

    handler = make_stream_handler(disp_views, stop_event)
    server = ThreadingHTTPServer(("0.0.0.0", 5001), handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    rclpy.init()
    node = CentralizedPublisher(raw_views, disp_views, meta_queues)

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
