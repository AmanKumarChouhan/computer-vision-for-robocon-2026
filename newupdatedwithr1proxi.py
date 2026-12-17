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

# ── Area gating config (final2.pt uniform box model) ───────────
BOX_MODEL_PATH = os.path.join(BASE, "final2.pt")
BOX_CONF       = 0.85          # confidence threshold for final2
MIN_KFS_AREA   = 3000          # px² — calibrate via debug overlay on stream
IOU_THRESHOLD  = 0.3           # IoU threshold for matching sym↔box detections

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
# IoU COMPUTATION & DETECTION MATCHING
# ===============================================================
def compute_iou(box1, box2):
    """Compute IoU between two [x1,y1,x2,y2] boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def match_and_filter(sym_result, box_result, min_area, iou_thresh):
    """
    Match withr1sym detections with final2 uniform boxes via IoU.
    Filter by minimum area.  Select the detection with the LARGEST
    final2 box area (closest to the robot).

    If a withr1sym detection has NO matching final2 box (IoU below
    threshold), it is DISCARDED — the box model must confirm the
    detection's physical presence before we trust it.

    Returns
    -------
    best_label : str or None
    best_conf  : float
    debug_info : list[dict]   (per-detection data for HUD overlay)
    """
    sym_boxes = sym_result.boxes
    box_boxes = box_result.boxes
    debug_info = []
    candidates = []          # (label, conf, area, debug_idx)

    for si in range(len(sym_boxes)):
        s_xyxy = sym_boxes[si].xyxy[0].tolist()
        s_cls  = int(sym_boxes[si].cls[0])
        s_conf = float(sym_boxes[si].conf[0])
        s_label = class_index_to_label(s_cls)

        best_iou  = 0.0
        best_area = 0.0
        for bi in range(len(box_boxes)):
            b_xyxy = box_boxes[bi].xyxy[0].tolist()
            iou = compute_iou(s_xyxy, b_xyxy)
            if iou > best_iou:
                best_iou  = iou
                bw = b_xyxy[2] - b_xyxy[0]
                bh = b_xyxy[3] - b_xyxy[1]
                best_area = bw * bh

        matched     = best_iou >= iou_thresh
        passed_area = matched and (best_area >= min_area)

        info = dict(sym_xyxy=s_xyxy, label=s_label, conf=s_conf,
                    area=best_area, iou=best_iou,
                    matched=matched, passed_area=passed_area,
                    selected=False)
        debug_info.append(info)

        if passed_area:
            candidates.append((s_label, s_conf, best_area,
                               len(debug_info) - 1))

    # Pick the candidate with the LARGEST final2 box area
    if candidates:
        candidates.sort(key=lambda c: c[2], reverse=True)
        bl, bc, _, di = candidates[0]
        debug_info[di]['selected'] = True
        return bl, bc, debug_info

    return None, 0.0, debug_info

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

    # ── Load final2.pt (uniform box model for area gating) ─────
    try:
        box_model = YOLO(BOX_MODEL_PATH).to(device)
        box_model.predict(dummy, conf=BOX_CONF, verbose=False)
        print(f"[{cam_name}] Box model (final2) ready on {device} ✅")
    except Exception as e:
        print(f"[{cam_name}] Box model load failed: {e}")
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
            sym_results = model.predict(
                model_input, conf=CONF_LEVEL, verbose=False)

            if len(sym_results[0].boxes) > 0:
                # ── Run final2 on RAW frame (no CLAHE) ─────────
                # final2.pt was trained without CLAHE, so pass the
                # original camera frame.  Only invoked when withr1sym
                # found something → minimal extra GPU cost.
                box_results = box_model.predict(
                    frame, conf=BOX_CONF, verbose=False)

                # ── Match, filter by area, pick largest ────────
                best_label, best_conf, dbg = match_and_filter(
                    sym_results[0], box_results[0],
                    MIN_KFS_AREA, IOU_THRESHOLD,
                )

                # ── Annotated frame + area debug overlay ───────
                annotated = sym_results[0].plot()
                for info in dbg:
                    bx = int(info['sym_xyxy'][0])
                    by = int(info['sym_xyxy'][1])
                    a  = info['area']

                    if info['selected']:
                        tc = (0, 255, 0)
                        tag = f"A:{a:.0f} [SEL]"
                    elif not info['matched']:
                        # Discarded: withr1sym saw it but final2
                        # had no overlapping box → unreliable.
                        tc = (0, 165, 255)
                        tag = f"NO MATCH IoU:{info['iou']:.2f}"
                    elif not info['passed_area']:
                        tc = (0, 0, 255)
                        tag = f"A:{a:.0f} [SMALL]"
                    else:
                        tc = (255, 255, 0)
                        tag = f"A:{a:.0f}"

                    cv2.putText(annotated, tag,
                                (bx, max(by - 10, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, tc, 2)

                if best_label is not None:
                    smoother.update(best_label, best_conf)
                    print(f"[{cam_name}] SELECTED: {best_label} "
                          f"conf={best_conf:.2f}")
                else:
                    smoother.clear()
                    print(f"[{cam_name}] All KFS filtered "
                          f"(area<{MIN_KFS_AREA} or unmatched)")

                last_boxes = annotated   # keep debug overlay visible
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

        # ── Area-gate threshold (always visible for calibration) ──
        cv2.putText(frame_draw,
                    f"MIN_AREA: {MIN_KFS_AREA}px2",
                    (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 255), 1)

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
# MJPEG HTTP SERVER  (HTML dashboard + per-camera streams)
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
    """Generic MJPEG push loop. frame_fn() → numpy BGR image."""
    try:
        while not stop_event.is_set():
            img = frame_fn()
            ok, jpeg = cv2.imencode(
                ".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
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

            # ── Individual camera stream: /cam/0  /cam/1  /cam/2 ──
            if path.startswith("/cam/"):
                try:
                    idx = int(path.split("/cam/")[1])
                except (ValueError, IndexError):
                    self.send_error(404); return
                if idx < 0 or idx >= len(buf_views):
                    self.send_error(404); return

                self.send_response(200)
                self.send_header(
                    "Content-type",
                    "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()

                def single_frame(i=idx):
                    f = buf_views[i].copy()
                    if f.shape != (FRAME_H, FRAME_W, 3):
                        return np.zeros(
                            (FRAME_H, FRAME_W, 3), dtype=np.uint8)
                    return f

                _mjpeg_stream(self.wfile, self.send_header,
                              self.end_headers, single_frame, stop_event)
                return

            # ── Combined stream: /stream ──────────────────────────
            if path == "/stream":
                self.send_response(200)
                self.send_header(
                    "Content-type",
                    "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()

                def combined_frame():
                    frames = []
                    for v in buf_views:
                        f = v.copy()
                        if f.shape == (FRAME_H, FRAME_W, 3):
                            frames.append(f)
                        else:
                            frames.append(
                                np.zeros((FRAME_H, FRAME_W, 3),
                                         dtype=np.uint8))
                    return cv2.hconcat(frames)

                _mjpeg_stream(self.wfile, self.send_header,
                              self.end_headers, combined_frame, stop_event)
                return

            # ── Dashboard HTML: / ─────────────────────────────────
            html = _DASHBOARD_HTML.format(
                cam_front=CAMERA_IDS[0],
                cam_left=CAMERA_IDS[1],
                cam_right=CAMERA_IDS[2],
            )
            self.send_response(200)
            self.send_header("Content-type", "text/html")
            self.end_headers()
            self.wfile.write(html.encode())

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