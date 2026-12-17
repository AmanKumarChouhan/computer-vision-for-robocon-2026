#!/usr/bin/env python3
"""
Threaded 2-Model YOLO Architecture — 3-Camera Setup (NVIDIA JETSON)

Architecture:
- Camera Threads (3x): Pure I/O. Uses cv2.VideoCapture to constantly read the latest frame.
- Inference Thread (1x): Pulls freshest frames from Camera Threads. Loads exactly ONE instance of `final2.pt` and ONE instance of `withr1sym.pt`.
- HTTP Thread (1x): MJPEG Streamer serving port 5001.
- Main Thread: ROS 2 Publisher.
- GPU Footprint: Exactly 2 models total. Absolute minimum VRAM usage.
"""

import cv2
import torch
import numpy as np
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
# CAMERA THREAD (PURE I/O)
# ===============================================================
class CameraThread(threading.Thread):
    def __init__(self, cam_id, cam_idx):
        super().__init__(daemon=True)
        self.cam_id = cam_id
        self.cam_idx = cam_idx
        self.frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        self.lock = threading.Lock()
        self.is_running = True

    def run(self):
        cap = cv2.VideoCapture(self.cam_id, CAP_BACKEND)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Critical for minimizing latency

        if not cap.isOpened():
            print(f"[{CAM_NAMES[self.cam_idx]}] ❌ Cannot open video{self.cam_id}")
            blank = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
            cv2.putText(blank, f"CAM {self.cam_id} FAILED", (50, FRAME_H//2), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
            with self.lock:
                self.frame = blank
            return

        print(f"[{CAM_NAMES[self.cam_idx]}] Started capturing video{self.cam_id}")
        
        while self.is_running:
            ret, f = cap.read()
            if ret:
                with self.lock:
                    self.frame = f.copy()
            else:
                time.sleep(0.01)
                
        cap.release()

    def get_frame(self):
        with self.lock:
            return self.frame.copy()

# ===============================================================
# INFERENCE THREAD (THE 2-MODEL GPU ENGINE)
# ===============================================================
class InferenceThread(threading.Thread):
    def __init__(self, cam_threads, display_views, ros_state):
        super().__init__(daemon=True)
        self.cam_threads = cam_threads
        self.display_views = display_views
        self.ros_state = ros_state
        self.is_running = True
        
        self.smoothers = [LabelSmoother() for _ in range(len(CAMERA_IDS))]
        self.huds = [{"box": None, "sym": None, "label": None, "iou": 0.0, "area": 0} for _ in range(len(CAMERA_IDS))]
        self.total_frames = 0

    def run(self):
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(f"[INFERENCE] Starting engine on {device}...")
        
        # Load EXACTLY ONE instance of each model
        try:
            box_model = YOLO(BOX_MODEL_PATH).to(device)
            sym_model = YOLO(SYM_MODEL_PATH).to(device)
            sym_model.model.names = {0: "Fake", 1: "Real", 2: "R1"}
            
            # Warm up GPU
            dummy = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
            box_model.predict(dummy, conf=BOX_CONF, verbose=False)
            sym_model.predict(dummy, conf=CONF_LEVEL, verbose=False)
            print("[INFERENCE] Both YOLO models ready. Total models in VRAM: 2.")
        except Exception as e:
            print(f"[INFERENCE] FATAL: Model load failed: {e}")
            return

        while self.is_running:
            self.total_frames += 1
            run_yolo = (self.total_frames % YOLO_EVERY_N == 0)

            for i, cam in enumerate(self.cam_threads):
                frame = cam.get_frame()
                
                if run_yolo:
                    self.process_frame(i, frame, box_model, sym_model)
                
                self.draw_hud(i, frame)
                
            time.sleep(0.001)

    def process_frame(self, i, frame, box_model, sym_model):
        # STEP 1: Run box model on raw RGB frame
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
                    
        if largest_xyxy is None:
            self.smoothers[i].clear()
            self.huds[i] = {"box": None, "sym": None, "label": None, "iou": 0.0, "area": 0}
            self.ros_state[i] = TYPE_NONE
            return
            
        # STEP 2: Largest box found. Run symbol model on CLAHE frame.
        model_input = apply_clahe(frame)
        sym_results = sym_model.predict(model_input, conf=CONF_LEVEL, verbose=False)
        
        best_iou = 0.0
        best_label = None
        best_sym_xyxy = None
        
        if len(sym_results[0].boxes) > 0:
            for s in sym_results[0].boxes:
                s_xyxy = s.xyxy[0].tolist()
                s_cls = int(s.cls[0])
                s_label = class_index_to_label(s_cls)
                
                iou = compute_iou(largest_xyxy, s_xyxy)
                if iou > best_iou:
                    best_iou = iou
                    best_label = s_label
                    best_sym_xyxy = s_xyxy
                    
        # Robustness Check
        if best_iou < MIN_IOU:
            best_label = None
            best_sym_xyxy = None
            
        if best_label is not None:
            self.smoothers[i].update(best_label)
        else:
            self.smoothers[i].clear()
            
        stable_label = self.smoothers[i].get()
        
        self.huds[i] = {
            "box": largest_xyxy,
            "sym": best_sym_xyxy,
            "label": stable_label,
            "iou": best_iou,
            "area": largest_area
        }
        
        self.ros_state[i] = encode_type(stable_label)

    def draw_hud(self, i, frame):
        frame_draw = frame.copy()
        hud = self.huds[i]
        
        if hud["box"] is not None:
            bx1, by1, bx2, by2 = map(int, hud["box"])
            cv2.rectangle(frame_draw, (bx1, by1), (bx2, by2), (0, 255, 255), 2)
            
        if hud["sym"] is not None and hud["label"]:
            sx1, sy1, sx2, sy2 = map(int, hud["sym"])
            color = LABEL_COLOR.get(hud["label"], (0, 255, 0))
            cv2.rectangle(frame_draw, (sx1, sy1), (sx2, sy2), color, 3)
            
        display_label = hud["label"] if hud["label"] else "None"
        
        hud_lines = [
            f"CAM: {CAM_NAMES[i]}",
            f"AREA: {hud['area']:.0f}",
            f"IOU: {hud['iou']:.2f}",
            f"CLASS: {display_label}"
        ]
        
        y_offset = 30
        for line in hud_lines:
            cv2.putText(frame_draw, line, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y_offset += 25
            
        # Safely transfer to the HTTP server display buffer
        self.display_views[i][:] = frame_draw


# ===============================================================
# ROS 2 PUBLISHER NODE
# ===============================================================
class ROS2Publisher(Node):
    def __init__(self, ros_state):
        super().__init__("multi_cam_publisher")
        self.ros_state = ros_state
        self.pub = self.create_publisher(Int32MultiArray, "/box_detections", 10)
        self.create_timer(1.0 / 30.0, self.publish_state)
        
    def publish_state(self):
        # 0=FRONT, 1=LEFT, 2=RIGHT
        left_type  = self.ros_state[1]
        front_type = self.ros_state[0]
        right_type = self.ros_state[2]

        msg = Int32MultiArray()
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
<h1>&#x1F3A5; Minimal GPU Threaded Feed</h1>
<div class="grid">
  <div class="cam-box"><div class="cam-label">&#x1F7E2; FRONT (video{cam_front})</div><img src="/cam/0" alt="FRONT"></div>
  <div class="cam-box"><div class="cam-label">&#x1F7E1; LEFT (video{cam_left})</div><img src="/cam/1" alt="LEFT"></div>
  <div class="cam-box"><div class="cam-label">&#x1F534; RIGHT (video{cam_right})</div><img src="/cam/2" alt="RIGHT"></div>
</div>
<div class="all-link"><a href="/stream">&#x27A1; Combined stream (all 3 side-by-side)</a></div>
</body></html>"""

def _mjpeg_stream(wfile, send_header, end_headers, frame_fn, is_running):
    try:
        while is_running():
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

def make_stream_handler(display_views: list, is_running_check):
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
                _mjpeg_stream(self.wfile, self.send_header, self.end_headers, single_frame, is_running_check)
                return

            if path == "/stream":
                self.send_response(200)
                self.send_header("Content-type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                def combined_frame():
                    return cv2.hconcat([v.copy() for v in display_views])
                _mjpeg_stream(self.wfile, self.send_header, self.end_headers, combined_frame, is_running_check)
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
    print("=======================================================")
    print(" Starting 2-Model Threaded YOLO Architecture")
    print(" GPU Target: NVIDIA Jetson")
    print(" Total Models in VRAM: Exactly 2")
    print("=======================================================")

    n_cams = len(CAMERA_IDS)
    
    # Thread-safe array to hold frames ready for display
    display_views = [np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8) for _ in range(n_cams)]
    
    # Thread-safe array to hold final ROS labels: [0,0,0]
    ros_state = [TYPE_NONE] * n_cams

    # 1. Start Camera I/O Threads
    cam_threads = []
    for i in range(n_cams):
        t = CameraThread(CAMERA_IDS[i], i)
        t.start()
        cam_threads.append(t)

    # 2. Start Inference Engine Thread
    inference_thread = InferenceThread(cam_threads, display_views, ros_state)
    inference_thread.start()

    # 3. Start MJPEG Server Thread
    def is_running_check(): return inference_thread.is_running
    handler = make_stream_handler(display_views, is_running_check)
    server = ThreadingHTTPServer(("0.0.0.0", 5001), handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    # 4. Start ROS 2 Publisher in Main Thread
    rclpy.init()
    node = ROS2Publisher(ros_state)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        print("\n[MAIN] Shutting down cleanly...")
        inference_thread.is_running = False
        for t in cam_threads:
            t.is_running = False
        server.shutdown()
        
        node.destroy_node()
        rclpy.shutdown()
        print("[MAIN] Done.")

if __name__ == "__main__":
    main()
