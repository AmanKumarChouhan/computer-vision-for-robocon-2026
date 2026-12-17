#!/usr/bin/env python3
"""
master_node.py — Unified Mode-Based Detection Node

Modes (sent via ROS2 topic /run_command as String):
  "camera"    → Multi-camera batched YOLO inference (3 cams, 2 models)
  "spearhead" → Single-camera spear detection (exp2.pt)
  "arena"     → Single-camera arena/box detection (withr1sym.pt)
  "stop"      → Stops any running mode, idles

Usage:
  ros2 topic pub /run_command std_msgs/String "data: 'camera'"
  ros2 topic pub /run_command std_msgs/String "data: 'spearhead'"
  ros2 topic pub /run_command std_msgs/String "data: 'arena'"
  ros2 topic pub /run_command std_msgs/String "data: 'stop'"

MJPEG Stream: http://localhost:5000
"""

import cv2
import numpy as np
import threading
import time
import os
from collections import Counter

import torch
import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Bool, Int32MultiArray, Float32MultiArray, Float32

from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

# ===============================================================
# PATHS
# ===============================================================
BASE             = os.path.dirname(os.path.abspath(__file__))
SYM_MODEL_PATH   = os.path.join(BASE, "withr1sym.pt")
BOX_MODEL_PATH   = os.path.join(BASE, "boxdetection200.pt")
SPEAR_MODEL_PATH = os.path.join(BASE, "exp2.pt")

# ===============================================================
# CONFIGURATION CONSTANTS (Camera Mode)
# ===============================================================
CAMERA_IDS    = [0, 2, 4]
CAM_NAMES     = ["FRONT", "LEFT", "RIGHT"]
ALIGN_DOWN_TARGET_X = 250
ALIGN_DOWN_TARGET_AREA = 48000
ALIGN_UP_TARGET_X = 218
ALIGN_UP_TARGET_AREA = 65000
ALIGN_X_TOLERANCE = 5
ALIGN_AREA_TOLERANCE = 1000
KP_X = 0.8
KP_AREA = 0.0015
MAX_CMD = 40.0
CONF_LEVEL    = 0.70
BOX_CONF      = 0.5
MIN_IOU       = 0.0
FRAME_W       = 640
FRAME_H       = 480
YOLO_EVERY_N  = 5
SMOOTH_WINDOW = 3

TYPE_NONE = 0
TYPE_R1   = 1
TYPE_REAL = 2
TYPE_FAKE = 3

YOLO_CLASS_MAP = {0: "Fake", 1: "Real", 2: "R1"}
LABEL_COLOR = {"Real": (0, 255, 0), "Fake": (0, 0, 255), "R1": (255, 165, 0)}

def class_index_to_label(cls_int: int) -> str:
    return YOLO_CLASS_MAP.get(int(cls_int), "Unknown")

def encode_type(label: str) -> int:
    return {"Real": TYPE_REAL, "Fake": TYPE_FAKE, "R1": TYPE_R1}.get(label, TYPE_NONE)

def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0: return 0.0
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0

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
# SHARED MJPEG FRAME  (whichever mode is active writes here)
# ===============================================================
_latest_frame = None
_frame_lock   = threading.Lock()

def set_display_frame(frame: np.ndarray):
    """Any active mode calls this to push a frame to the web stream."""
    global _latest_frame
    with _frame_lock:
        _latest_frame = frame.copy()

# ===============================================================
# MJPEG HTTP SERVER  (always running, port 5000)
# ===============================================================
class _ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True

class _StreamHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-type", "text/html")
            self.end_headers()
            html = b"""
            <html><head><title>Master Detection Stream</title></head>
            <body style="background:#111;color:#eee;text-align:center;font-family:sans-serif;">
            <h2>Master Detection Node - Live Stream</h2>
            <img src="/stream" width="90%">
            </body></html>
            """
            self.wfile.write(html)
            return

        if self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-type",
                             "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    with _frame_lock:
                        frame = _latest_frame.copy() if _latest_frame is not None else None
                    if frame is None:
                        time.sleep(0.05)
                        continue
                    ok, jpeg = cv2.imencode(
                        ".jpg", frame,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 70])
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

def start_mjpeg_server():
    server = _ThreadingHTTPServer(("0.0.0.0", 5000), _StreamHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    print("[MASTER] MJPEG stream: http://localhost:5000")
    return server

# ===============================================================
# MODE BASE CLASS
# ===============================================================
class BaseMode:
    """
    All modes inherit from this.
    Each mode must implement run(stop_event, node).
    When stop_event.is_set(), the loop must exit cleanly
    and release ALL resources (camera, model, etc).
    """
    name = "base"

    def run(self, stop_event: threading.Event, node: Node):
        raise NotImplementedError

# ===============================================================
# MODE: SPEARHEAD
# ===============================================================
class SpearheadMode(BaseMode):
    name = "spearhead"

    ROI_X1, ROI_Y1 = 160, 80
    ROI_X2, ROI_Y2 = 323, 239

    def run(self, stop_event: threading.Event, node: Node):
        from ultralytics import YOLO

        print("[SPEARHEAD] Loading model...")
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model  = YOLO(SPEAR_MODEL_PATH)
        model.to(device)
        print(f"[SPEARHEAD] Model ready on {device}")

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[SPEARHEAD] ERROR: Cannot open /dev/video0")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        print("[SPEARHEAD] Camera /dev/video0 opened.")

        pub = node.pubs["spear_detection"]

        try:
            while not stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray_3ch = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

                results  = model(gray_3ch, imgsz=640, conf=0.8, verbose=False)
                annotated = results[0].plot()

                in_roi = False
                for box in results[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0
                    cxi, cyi = int(cx), int(cy)

                    cv2.drawMarker(annotated, (cxi, cyi),
                                   (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
                    cv2.putText(annotated, f"({cxi},{cyi})",
                                (cxi + 6, cyi - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

                    if (self.ROI_X1 <= cx <= self.ROI_X2
                            and self.ROI_Y1 <= cy <= self.ROI_Y2):
                        in_roi = True

                msg      = Bool()
                msg.data = in_roi
                pub.publish(msg)

                roi_color = (0, 255, 0) if in_roi else (0, 255, 255)
                cv2.rectangle(annotated,
                              (self.ROI_X1, self.ROI_Y1),
                              (self.ROI_X2, self.ROI_Y2),
                              roi_color, 2)
                cv2.putText(annotated,
                            "ROI: DETECTED" if in_roi else "ROI: clear",
                            (self.ROI_X1, self.ROI_Y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, roi_color, 2)

                set_display_frame(annotated)
                time.sleep(0.001)

        finally:
            cap.release()
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("[SPEARHEAD] Camera released. Model unloaded.")

# ===============================================================
# MODE: ARENA
# ===============================================================
class ArenaMode(BaseMode):
    name = "arena"

    ROI_X1, ROI_Y1 = 30,  40
    ROI_X2, ROI_Y2 = 200, 250

    _clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def _apply_clahe(self, frame: np.ndarray) -> np.ndarray:
        gray      = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe_out = self._clahe.apply(gray)
        return cv2.merge([clahe_out, clahe_out, clahe_out])

    def run(self, stop_event: threading.Event, node: Node):
        from ultralytics import YOLO

        print("[ARENA] Loading model...")
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model  = YOLO(SYM_MODEL_PATH)
        model.to(device)
        print(f"[ARENA] Model ready on {device}")

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[ARENA] ERROR: Cannot open /dev/video0")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        print("[ARENA] Camera /dev/video0 opened.")

        pub = node.pubs["box_present"]

        try:
            while not stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                processed = self._apply_clahe(frame)

                results   = model(processed, imgsz=640, conf=0.75, verbose=False)
                annotated = results[0].plot()

                in_roi = False
                for box in results[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0
                    cxi, cyi = int(cx), int(cy)

                    cv2.drawMarker(annotated, (cxi, cyi),
                                   (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
                    cv2.putText(annotated, f"({cxi},{cyi})",
                                (cxi + 6, cyi - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

                    if (self.ROI_X1 <= cx <= self.ROI_X2
                            and self.ROI_Y1 <= cy <= self.ROI_Y2):
                        in_roi = True

                msg      = Bool()
                msg.data = in_roi
                pub.publish(msg)

                roi_color = (0, 255, 0) if in_roi else (0, 255, 255)
                cv2.rectangle(annotated,
                              (self.ROI_X1, self.ROI_Y1),
                              (self.ROI_X2, self.ROI_Y2),
                              roi_color, 2)
                cv2.putText(annotated,
                            "ROI: DETECTED" if in_roi else "ROI: clear",
                            (self.ROI_X1, self.ROI_Y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, roi_color, 2)

                set_display_frame(annotated)
                time.sleep(0.001)

        finally:
            cap.release()
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("[ARENA] Camera released. Model unloaded.")

# ===============================================================
# MODE: CAMERA
# ===============================================================
def cam_worker_thread(cam_id, cam_name, shared_buf, buf_shape, stop_event):
    cap = cv2.VideoCapture(cam_id, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    if not cap.isOpened():
        print(f"[{cam_name}] ❌ Cannot open /dev/video{cam_id}")
        blank  = np.zeros(buf_shape, dtype=np.uint8)
        cv2.putText(blank, f"CAM {cam_id} FAILED",
                    (50, buf_shape[0] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        shared_buf[:] = blank
        return

    print(f"[{cam_name}] /dev/video{cam_id} opened.")

    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue
        shared_buf[:] = frame

    cap.release()
    print(f"[{cam_name}] Worker stopped.")

class CameraMode(BaseMode):
    name = "camera"

    def run(self, stop_event: threading.Event, node: Node):
        from ultralytics import YOLO

        print("[CAMERA] Mode started.")
        n_cams = len(CAMERA_IDS)
        buf_shape = (FRAME_H, FRAME_W, 3)

        raw_views = [np.zeros(buf_shape, dtype=np.uint8) for _ in range(n_cams)]
        disp_views = [np.zeros(buf_shape, dtype=np.uint8) for _ in range(n_cams)]

        workers = []
        for i in range(n_cams):
            t = threading.Thread(
                target=cam_worker_thread,
                args=(CAMERA_IDS[i], CAM_NAMES[i], raw_views[i], buf_shape, stop_event),
                daemon=True
            )
            t.start()
            workers.append(t)

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(f"[CAMERA] Loading models on {device}...")
        try:
            box_model = YOLO(BOX_MODEL_PATH).to(device)
            sym_model = YOLO(SYM_MODEL_PATH).to(device)
            sym_model.model.names = {0: "Fake", 1: "Real", 2: "R1"}

            # Warm up
            dummy_batch = [np.zeros(buf_shape, dtype=np.uint8)] * 3
            box_model.predict(dummy_batch, conf=BOX_CONF, verbose=False)
            sym_model.predict(dummy_batch, conf=CONF_LEVEL, verbose=False)
            print("[CAMERA] Models ready.")
        except Exception as e:
            print(f"[CAMERA] Fatal model load error: {e}")
            return

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        def apply_clahe(f):
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            c = clahe.apply(g)
            return cv2.merge([c, c, c])

        ros_state = [TYPE_NONE] * n_cams
        smoothers = [LabelSmoother() for _ in range(n_cams)]
        huds = [{"box": None, "sym": None, "label": None, "iou": 0.0, "area": 0} for _ in range(n_cams)]

        total_frames = 0
        left_alignment = [0.0, 0.0, 0.0, 0.0]
        alignment_complete = False

        try:
            while not stop_event.is_set():
                total_frames += 1
                run_yolo = (total_frames % YOLO_EVERY_N == 0)

                frames = [v.copy() for v in raw_views]

                if run_yolo:
                    preprocessed = [apply_clahe(f) for f in frames]
                    box_results = box_model.predict(preprocessed, conf=BOX_CONF, verbose=False)

                    valid_cam_indices = []
                    classification_frames = []
                    largest_boxes = []
                    largest_areas = []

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

                            if i == 1: # LEFT camera
                                center_x = int((largest_xyxy[0] + largest_xyxy[2]) / 2)
                                
                                c_state = node.shared_state["climb_state"]
                                target_x = ALIGN_UP_TARGET_X if c_state == "alignup" else ALIGN_DOWN_TARGET_X
                                target_area = ALIGN_UP_TARGET_AREA if c_state == "alignup" else ALIGN_DOWN_TARGET_AREA
                                
                                x_error = target_x - center_x
                                area_error = target_area - largest_area

                                aligned_x = abs(x_error) <= ALIGN_X_TOLERANCE
                                aligned_area = abs(area_error) <= ALIGN_AREA_TOLERANCE

                                if aligned_x and aligned_area:
                                    left_alignment = [0.0, 0.0, 0.0, 0.0]
                                    alignment_complete = True
                                else:
                                    alignment_complete = False
                                    kp_area = node.shared_state["kp_area"]
                                    kp_x = node.shared_state["kp_x"]
                                    
                                    cmd_x = max(-MAX_CMD, min(MAX_CMD, kp_area * area_error))
                                    cmd_y = max(-MAX_CMD, min(MAX_CMD, kp_x * x_error))

                                    left_alignment = [float(cmd_y), -float(cmd_x), 0.0, 0.0]

                            classification_frames.append(preprocessed[i])
                        else:
                            smoothers[i].clear()
                            if i == 1: left_alignment = [0.0, 0.0, 0.0, 0.0]
                            huds[i] = {"box": None, "sym": None, "label": None, "iou": 0.0, "area": 0}
                            ros_state[i] = TYPE_NONE

                    if len(classification_frames) > 0:
                        sym_results = sym_model.predict(classification_frames, conf=CONF_LEVEL, verbose=False)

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
                                smoothers[cam_idx].update(best_label)
                            else:
                                smoothers[cam_idx].clear()

                            stable_label = smoothers[cam_idx].get()
                            huds[cam_idx] = {
                                "box":   l_box,
                                "sym":   best_sym_xyxy,
                                "label": stable_label,
                                "iou":   best_iou,
                                "area":  l_area,
                            }
                            ros_state[cam_idx] = encode_type(stable_label)

                # Draw HUD
                for i in range(n_cams):
                    frame_draw = frames[i].copy()
                    hud = huds[i]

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
                        f"CLASS: {display_label}",
                    ]

                    y_offset = 30
                    for line in hud_lines:
                        cv2.putText(frame_draw, line, (10, y_offset),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        y_offset += 25

                    disp_views[i] = frame_draw

                # Publish
                if run_yolo:
                    left_type  = ros_state[1]
                    front_type = ros_state[0]
                    right_type = ros_state[2]

                    msg = Int32MultiArray()
                    msg.data = [left_type, front_type, right_type]
                    node.pubs["box_detections"].publish(msg)

                    rpm_msg = Float32MultiArray()
                    c_state = node.shared_state["climb_state"]
                    
                    if c_state in ["alignup", "aligndown"]:
                        rpm_msg.data = left_alignment
                        node.pubs["rpm_sp"].publish(rpm_msg)
                    else:
                        rpm_msg.data = [0.0, 0.0, 0.0, 0.0]

                    if alignment_complete and c_state in ["alignup", "aligndown"]:
                        idle_msg = String()
                        idle_msg.data = "idle"
                        node.pubs["climb_state"].publish(idle_msg)
                        alignment_complete = False

                # Combine for MJPEG
                combined = cv2.hconcat(disp_views)
                set_display_frame(combined)

                time.sleep(0.001)

        finally:
            del box_model
            del sym_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("[CAMERA] Models unloaded. Mode stopped.")

# ===============================================================
# MODE REGISTRY
# ===============================================================
MODE_REGISTRY = {
    "spearhead": SpearheadMode,
    "arena":     ArenaMode,
    "camera":    CameraMode,
}

# ===============================================================
# MASTER ROS2 NODE
# ===============================================================
class MasterDetectionNode(Node):
    def __init__(self):
        super().__init__("master_detection_node")

        # ── Publishers ───────────────────────────────────────────
        self.pubs = {
            "box_detections": self.create_publisher(Int32MultiArray, "/box_detections", 10),
            "rpm_sp": self.create_publisher(Float32MultiArray, "/rpm_sp", 10),
            "climb_state": self.create_publisher(String, "/climb_state", 10),
            "spear_detection": self.create_publisher(Bool, "/spear_detection", 10),
            "box_present": self.create_publisher(Bool, "/box_present", 10),
        }

        # ── Shared State (Updated via Subscriptions) ─────────────
        self.shared_state = {
            "climb_state": "",
            "kp_x": KP_X,
            "kp_area": KP_AREA
        }

        # ── Subscribers ──────────────────────────────────────────
        self.create_subscription(String, "/run_command", self._on_command, 10)
        self.create_subscription(String, "/climb_state", self._on_climb_state, 10)
        self.create_subscription(Float32, "/kp_x", self._on_kp_x, 10)
        self.create_subscription(Float32, "/kp_area", self._on_kp_area, 10)

        self._current_mode_name = None
        self._stop_event        = threading.Event()
        self._mode_thread       = None

        self.get_logger().info("=" * 50)
        self.get_logger().info("  Master Detection Node READY")
        self.get_logger().info("  Listening on: /run_command")
        self.get_logger().info("  Commands: camera | spearhead | arena | stop")
        self.get_logger().info("  Stream:   http://localhost:5000")
        self.get_logger().info("=" * 50)

    # ── Callbacks for Shared State ───────────────────────────────
    def _on_climb_state(self, msg: String):
        self.shared_state["climb_state"] = msg.data

    def _on_kp_x(self, msg: Float32):
        self.shared_state["kp_x"] = msg.data

    def _on_kp_area(self, msg: Float32):
        self.shared_state["kp_area"] = msg.data

    # ── Command handler ──────────────────────────────────────────
    def _on_command(self, msg: String):
        command = msg.data.strip().lower()
        self.get_logger().info(f"[CMD] Received: '{command}'")

        if command == self._current_mode_name:
            self.get_logger().info(f"[CMD] '{command}' already running — ignoring.")
            return

        if command not in MODE_REGISTRY and command != "stop":
            self.get_logger().warn(
                f"[CMD] Unknown command '{command}'. "
                f"Valid: {list(MODE_REGISTRY.keys()) + ['stop']}")
            return

        self._switch_mode(command)

    # ── Mode switcher ────────────────────────────────────────────
    def _switch_mode(self, new_mode: str):
        if self._mode_thread is not None and self._mode_thread.is_alive():
            self.get_logger().info(f"[MODE] Stopping '{self._current_mode_name}'...")
            self._stop_event.set()
            self._mode_thread.join(timeout=8)
            if self._mode_thread.is_alive():
                self.get_logger().warn(f"[MODE] '{self._current_mode_name}' did not stop in 8s!")
            else:
                self.get_logger().info(f"[MODE] '{self._current_mode_name}' stopped cleanly.")

        self._stop_event.clear()
        self._current_mode_name = new_mode

        if new_mode == "stop":
            self.get_logger().info("[MODE] System idle.")
            self._mode_thread = None
            return

        mode_instance = MODE_REGISTRY[new_mode]()
        self._mode_thread = threading.Thread(
            target=mode_instance.run,
            args=(self._stop_event, self),
            daemon=True,
            name=f"mode-{new_mode}"
        )
        self._mode_thread.start()
        self.get_logger().info(f"[MODE] '{new_mode}' started.")

    def destroy_node(self):
        self.get_logger().info("[MASTER] Shutting down...")
        self._stop_event.set()
        if self._mode_thread and self._mode_thread.is_alive():
            self._mode_thread.join(timeout=5)
        super().destroy_node()


# ===============================================================
# MAIN
# ===============================================================
def main():
    start_mjpeg_server()
    rclpy.init()
    node = MasterDetectionNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        print("[MASTER] Done.")

if __name__ == "__main__":
    main()
