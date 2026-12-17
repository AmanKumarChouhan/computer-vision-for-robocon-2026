#!/usr/bin/env python3
"""
BATCHED INFERENCE v2 — Multiprocessing Camera Workers + Centralized GPU Engine

Architecture:
  Camera workers (mp.Process + mp.RawArray): ONLY capture frames. No YOLO.
  Main process: Loads 1x final2.pt + 1x withr1sym.pt.
                Reads frames from shared memory.
                Runs TRUE batched inference on all 3 cameras at once.
  MJPEG stream: http://localhost:5001  (combined side-by-side)
  ROS2 topic:   /box_detections → [left_type, front_type, right_type]

GPU MEMORY: Exactly 2 models total (down from 6).
"""
from multiprocessing.synchronize import Event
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
from std_msgs.msg import Int32MultiArray, Float32MultiArray, String, Float32, Bool

torch.backends.cudnn.benchmark = True

#THIS IS NEW CODE 

# ===============================================================
# CONFIG
# ===============================================================
BASE           = os.path.dirname(os.path.abspath(__file__))
SYM_MODEL_PATH = os.path.join(BASE, "twothousahndimges.pt")
BOX_MODEL_PATH = os.path.join(BASE, "largestboxmodel.pt")

CAMERA_IDS    = [2,0,4]
CAM_NAMES     = ["FRONT", "LEFT", "RIGHT"] 

# Alignment constants

# ALIGN_DOWN_TARGET_AREA = 48000

# ALIGN_UP_TARGET_X = 218
# ALIGN_UP_TARGET_AREA = 65000


# FRONT_ALIGN_UP_TARGET_X = 286
# FRONT_ALIGN_UP_TARGET_AREA = 59000
FRONT_ALIGN_UP_TARGET_X = 257
FRONT_ALIGN_UP_TARGET_AREA = 48700

# FRONT_ALIGN_DOWN_TARGET_X = 290
# FRONT_ALIGN_DOWN_TARGET_AREA = 40000
FRONT_ALIGN_DOWN_TARGET_X = 298
FRONT_ALIGN_DOWN_TARGET_AREA = 37000

# LEFT_ALIGN_DOWN_TARGET_X = 285
# LEFT_ALIGN_DOWN_TARGET_AREA = 32000

LEFT_ALIGN_DOWN_TARGET_X = 207
LEFT_ALIGN_DOWN_TARGET_AREA = 28000


# LEFT_ALIGN_UP_TARGET_X = 273
# LEFT_ALIGN_UP_TARGET_AREA = 46000

#1-8
#5-10
#


#
LEFT_ALIGN_UP_TARGET_X = 241
LEFT_ALIGN_UP_TARGET_AREA = 36300


RIGHT_ALIGN_DOWN_TARGET_X = 362
RIGHT_ALIGN_DOWN_TARGET_AREA = 43300

RIGHT_ALIGN_UP_TARGET_X = 317
RIGHT_ALIGN_UP_TARGET_AREA = 54700



ARM_ALIGN_UP_TARGET_X1 = 66
ARM_ALIGN_UP_TARGET_X2 = 291
ARM_ALIGN_UP_TARGET_AREA = 65000

ARM_ALIGN_DOWN_TARGET_X1 = 82
ARM_ALIGN_DOWN_TARGET_X2 = 298
ARM_ALIGN_DOWN_TARGET_AREA = 55600

ARM_ALIGN_UP_LIDAR = 47
ARM_ALIGN_DOWN_LIDAR = 490


# ALIGN_UP_TARGET_AREA = 61000
# TARGET_X = 218
# TARGET_AREA = 65000 #PICKUP


# TARGET_X = 250
# TARGET_AREA = 48000 #PICKDOWN

# ---------------------------------------------------------------
# RAMP (arena) detection config  ← triggered by climb_state="ramp"
# Only detections whose CENTER falls inside this box trigger /box_present.
# Change these 4 values to move/resize the ROI without touching any logic.
# ---------------------------------------------------------------
RAMP_ROI_X1 = 30    # left edge of ROI (pixels from left of frame)
RAMP_ROI_Y1 = 40    # top edge of ROI
RAMP_ROI_X2 = 200   # right edge of ROI
RAMP_ROI_Y2 = 250   # bottom edge of ROI
RAMP_CONF   = 0.75  # minimum confidence for ramp YOLO detections

ALIGN_X_TOLERANCE = 5  # pixels
ALIGN_AREA_TOLERANCE = 150  # area units
KP_X = 0.49
KI_X = 0.00
KD_X = 0.0
KP_AREA = 0.23
MAX_CMD = 50.0
CONF_LEVEL    = 0.70
BOX_CONF      = 0.5
MIN_IOU       = 0.0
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
# CLAHE  (used for both models now)
# ===============================================================
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def apply_clahe(frame: np.ndarray) -> np.ndarray:
    gray       = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe_gray = _CLAHE.apply(gray)
    return cv2.merge([clahe_gray, clahe_gray, clahe_gray])

# ===============================================================
# IoU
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
# ARUCO HELPERS  (AprilTag 36h11, left camera only)
# ===============================================================
ARUCO_TARGET_ID    = 17
ARUCO_DICT_TYPE    = cv2.aruco.DICT_APRILTAG_36h11
ARUCO_STAGE_ANGLES = {0: 0, 1: 60, 2: 120, 3: 180}
ARUCO_TOLERANCE    = 20   # ± degrees
ARUCO_STAGE_STRINGS = {
    0: "waiting_to_dock",
    1: "done_docking",
    2: "none",
    3: "none",
}
ARUCO_STABILITY_FRAMES = 5

def build_aruco_detector(dict_type):
    """Compatible with OpenCV 4.7+ (new API) and older versions."""
    aruco_dict   = cv2.aruco.getPredefinedDictionary(dict_type)
    aruco_params = cv2.aruco.DetectorParameters()
    try:
        detector    = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)
        use_new_api = True
    except AttributeError:
        detector    = None
        use_new_api = False
    return aruco_dict, aruco_params, detector, use_new_api

def aruco_detect_markers(bgr_frame, aruco_dict, aruco_params, detector, use_new_api):
    """Run detection on a BGR frame. Grayscale conversion is done internally."""
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    if use_new_api:
        corners, ids, _ = detector.detectMarkers(gray)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=aruco_params)
    return corners, ids

def aruco_angle_from_corners(corners):
    """Estimate marker rotation from corner-0 → corner-1 edge vector."""
    top_left  = corners[0][0]
    top_right = corners[0][1]
    dx = top_right[0] - top_left[0]
    dy = top_right[1] - top_left[1]
    return np.degrees(np.arctan2(dy, dx)) % 360

def aruco_classify_stage(angle_deg):
    """Map angle to stage 0-3 using shortest angular distance."""
    best_stage, best_dist = None, float("inf")
    for stage, target in ARUCO_STAGE_ANGLES.items():
        dist = abs((angle_deg - target + 180) % 360 - 180)
        if dist < best_dist:
            best_dist  = dist
            best_stage = stage
    return best_stage if best_dist <= ARUCO_TOLERANCE else None

# ===============================================================
# LABEL SMOOTHER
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
# CAMERA WORKER (mp.Process)
# ===============================================================
def cam_worker(cam_id, cam_name, shared_buf, buf_shape, stop_event):
    """Pure I/O camera capture worker. Writes raw frames to shared memory."""

    cap = cv2.VideoCapture(cam_id, CAP_BACKEND)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    if not cap.isOpened():
        #print(f"[{cam_name}] ❌ Cannot open /dev/video{cam_id}")
        buf_np = np.frombuffer(shared_buf, dtype=np.uint8).reshape(buf_shape)
        blank  = np.zeros(buf_shape, dtype=np.uint8)
        cv2.putText(blank, f"CAM {cam_id} FAILED",
                    (50, buf_shape[0] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        np.copyto(buf_np, blank)
        return

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    #print(f"[{cam_name}] /dev/video{cam_id} opened — {actual_w}x{actual_h}")

    buf_np = np.frombuffer(shared_buf, dtype=np.uint8).reshape(buf_shape)

    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue
        # Write raw frame directly to shared memory — zero copy for main process
        np.copyto(buf_np, frame)

    cap.release()
    print(f"[{cam_name}] Worker stopped.")


# ===============================================================
# MJPEG HTTP SERVER
# ===============================================================
class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True

def make_stream_handler(display_views: list, stop_event: Event):
    """
    Serves a combined side-by-side MJPEG stream at http://localhost:5001
    Display views are the HUD-annotated frames updated by the inference thread.
    """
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
                    for v in display_views:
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
# ===============================================================
class MultiCamPublisher(Node):
    def __init__(self, ros_state,inference):
        super().__init__("multi_cam_publisher")
        self.ros_state = ros_state
        self.pub = self.create_publisher(Int32MultiArray, "/box_detections", 10)
        self.create_timer(1.0 / 30.0, self._publish)
        self.rpm_pub = self.create_publisher(
            Float32MultiArray,
            "/rpm_sp",
            10
        )
        self.inference = inference
        self.climb_state = ""
        self.climb_state_sub = self.create_subscription(
            String,
            "/climb_state",
            self.climb_state_callback,
            10
        )
        self.kp_x_sub = self.create_subscription(
            Float32,
            "/kp_x",
            self.kp_x_callback,
            10
        )
        self.ki_x_sub = self.create_subscription(
            Float32,
            "/ki_x",
            self.ki_x_callback,
            10
        )

        self.kd_x_sub = self.create_subscription(
            Float32,
            "/kd_x",
            self.kd_x_callback,
            10
        )

        self.kp_area_sub = self.create_subscription(
            Float32,
            "/kp_area",
            self.kp_area_callback,
            10
        )
        self.lidar_sub = self.create_subscription(
            Float32MultiArray,
            '/sensor_values',
            self.sensor_callback,
            10
        )
        
        self.kp_rotate_sub = self.create_subscription(Float32, '/yaw', self.yaw_callback, 10)
        
        self.climb_state_pub = self.create_publisher(
            String,
            "/climb_state",
            10
        )

        # ArUco stage publisher (separate topic)
        self.aruco_pub = self.create_publisher(String, "/april_stages", 10)

        # Ramp / arena detection publisher  ← Bool True/False on /box_present
        # True  = a detection center is inside the ROI
        # False = nothing in the ROI (or ramp mode is off)
        self.box_present_pub = self.create_publisher(Bool, "/box_present", 10)

        self.get_logger().info("MultiCamPublisher ready.")
        self.get_logger().info("  Topic  : /box_detections")
        self.get_logger().info("  Layout : [left_type, front_type, right_type]")
        self.get_logger().info("  Encode : 0=None  1=R1  2=Real  3=Fake")
        self.get_logger().info("  Feed   : http://localhost:5001")
        self.get_logger().info("  ArUco  : /april_stages  (triggered by 'aruco_scan')")
    def sensor_callback(self, msg):
        try:
            # self.distances = msg.data[:4]   # [front, right, back, left]
            # self.yaw_phone = msg.data[4]
            # self.roll = msg.data[5]
            self.inference.left_lidar = msg.data[3]
        except:
            pass
    def yaw_callback(self, msg):
        self.inference.current_yaw = msg.data
        self.get_logger().info(f"Current Yaw: {msg.data:.2f}")
    def kp_x_callback(self, msg):
        self.inference.kp_x = msg.data

    def ki_x_callback(self, msg):
        self.inference.ki_x = msg.data

    def kd_x_callback(self, msg):
        self.inference.kd_x = msg.data

    def kp_area_callback(self, msg):
        self.inference.kp_area = msg.data
    def climb_state_callback(self, msg):
        # self.climb_state = msg.data
        self.climb_state = msg.data
        self.inference.climb_state = msg.data

        # Toggle ArUco detection on/off based on climb_state
        if msg.data == "aruco_scan":
            self.inference.run_aruco = True
            self.get_logger().info("[ARUCO] Detection ENABLED")
        else:
            self.inference.run_aruco = False

        # Toggle ramp/arena detection on/off based on climb_state
        # Send: ros2 topic pub /climb_state std_msgs/msg/String "data: 'ramp'"
        if msg.data == "ramp":
            self.inference.run_ramp = True
            self.get_logger().info("[RAMP] Detection ENABLED — publishing /box_present")
        else:
            self.inference.run_ramp = False

        if msg.data in ["alignup", "aligndown", "armalignup", "armaligndown"]:
            self.inference.target_yaw = self.inference.current_yaw
            self.inference.x_locked = False
            self.inference.x_lock_start_time = None
            if msg.data in ["armalignup", "armaligndown"]:
                self.inference.x_integral = 0.0
                self.inference.prev_x_error = 0.0
        # if msg.data == "alignup":
        #     self.inference.target_x = ALIGN_UP_TARGET_X
        #     self.inference.target_area = ALIGN_UP_TARGET_AREA

        # elif msg.data == "aligndown":
        #     self.inference.target_x = ALIGN_DOWN_TARGET_X
        #     self.inference.target_area = ALIGN_DOWN_TARGET_AREA

    def _publish(self):
        if self.inference.alignment_complete and self.climb_state in ["alignup", "aligndown","armaligndown","armalignup"]:
                idle_msg = String()
                idle_msg.data = "idle"
                self.climb_state_pub.publish(idle_msg)

                self.inference.alignment_complete = False

        # Publish ArUco stage only when aruco_scan is active
        if self.inference.run_aruco:
            aruco_msg = String()
            aruco_msg.data = self.inference.current_aruco_stage
            self.aruco_pub.publish(aruco_msg)

        # Publish ramp ROI result only when ramp mode is active
        # self.inference.ramp_in_roi is set each frame by InferenceThread
        if self.inference.run_ramp:
            ramp_msg = Bool()
            ramp_msg.data = self.inference.ramp_in_roi  # True = object in ROI
            self.box_present_pub.publish(ramp_msg)
        # 0=FRONT, 1=LEFT, 2=RIGHT
        left_type  = self.ros_state[1]
        front_type = self.ros_state[0]
        right_type = self.ros_state[2]

        msg      = Int32MultiArray()
        msg.data = [left_type, front_type, right_type]
        self.pub.publish(msg)

        rpm_msg = Float32MultiArray()
        
        if self.climb_state in ["alignup", "aligndown","armaligndown", "armalignup"]:
            rpm_msg.data = self.inference.left_alignment
            #print("CLIMB STATE:", self.climb_state)
            #print("ALIGNMENT:", self.inference.left_alignment)
            self.rpm_pub.publish(rpm_msg)
        else:
            rpm_msg.data = [0.0, 0.0, 0.0, 0.0]
        

        def name(t):
            return {0:"None", 1:"R1", 2:"Real", 3:"Fake"}.get(t, "?")
        


        self.get_logger().info(
            f"[{left_type},{front_type},{right_type}]  "
            f"LEFT={name(left_type)}  "
            f"FRONT={name(front_type)}  "
            f"RIGHT={name(right_type)}"
        )


# ===============================================================
# INFERENCE THREAD
# ===============================================================
class InferenceThread(threading.Thread):
    def __init__(self, raw_views, display_views, ros_state, stop_event):
        super().__init__(daemon=True)
        self.raw_views     = raw_views      # shared memory frame buffers (raw camera output)
        self.display_views = display_views  # HUD-annotated display buffers
        self.ros_state     = ros_state      # [TYPE_NONE, TYPE_NONE, TYPE_NONE]
        self.stop_event    = stop_event
        self.left_alignment = [0.0, 0.0, 0.0, 0.0]
        self.smoothers = [LabelSmoother() for _ in range(len(CAMERA_IDS))]
        self.huds      = [{"box": None, "sym": None, "label": None,
                           "iou": 0.0, "area": 0} for _ in range(len(CAMERA_IDS))]
        self.total_frames = 0
        self.kp_x = KP_X
        self.ki_x = KI_X
        self.kd_x = KD_X
        self.kp_area = KP_AREA
        self.climb_state = ""
        self.rotate_kp = 1.0
        self.target_yaw = 0.0
        self.current_yaw = 0.0
        self.left_lidar = 0.0
        self.x_lock_start_time = None

        self.x_locked = False
        self.x_error_velocity = 0.0
        # self.target_x = ALIGN_DOWN_TARGET_X
        # self.target_area = ALIGN_DOWN_TARGET_AREA
        self.alignment_complete = False
        self.align_start_time = None
        self.x_integral = 0.0
        self.prev_x_error = 0.0
        self.prev_time = time.time()

        # --- ArUco detection (left camera, AprilTag 36h11 ID 17) ---
        self.run_aruco = False

        # --- Ramp / arena detection (left camera, box_model, ROI check) ---
        # run_ramp : set True by MultiCamPublisher when climb_state == "ramp"
        # ramp_in_roi : True when a detection center is inside RAMP_ROI_X1/Y1/X2/Y2
        self.run_ramp   = False
        self.ramp_in_roi = False
        self.aruco_dict, self.aruco_params, self.aruco_detector, self.use_new_api = \
            build_aruco_detector(ARUCO_DICT_TYPE)
        self.current_aruco_stage = "none"      # shared with publisher
        self._aruco_history      = []           # stability filter buffer
        self._aruco_confirmed    = None         # last stable stage

    def clamp(self, value, low, high):
        return max(low, min(high, value))

    def run(self):
        #print(self.climb_state)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        #print(f"[INFERENCE] Loading models on {device}...")

        try:
            box_model = YOLO(BOX_MODEL_PATH).to(device)
            sym_model = YOLO(SYM_MODEL_PATH).to(device)
            sym_model.model.names = {0: "Fake", 1: "Real", 2: "R1"}

            # Warm up with a batch of 3 so CUDA kernels are compiled
            dummy_batch = [np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)] * 3
            box_model.predict(dummy_batch, conf=BOX_CONF, verbose=False)
            sym_model.predict(dummy_batch, conf=CONF_LEVEL, verbose=False)
            #print(f"[INFERENCE] Models ready. Total in VRAM: 2. Device: {device}")
        except Exception as e:
            #print(f"[INFERENCE] FATAL model load error: {e}")
            return

        while not self.stop_event.is_set():
            # print("Inference running")
            loop_start = time.perf_counter()
            self.total_frames += 1
            run_yolo = (self.total_frames % YOLO_EVERY_N == 0)

            now = time.time()
            dt = now - self.prev_time

            if dt <= 0:
                dt = 0.001

            self.prev_time = now

            # 1. READ FRAMES FROM SHARED MEMORY
            acq_start = time.perf_counter()
            frames = [v.copy() for v in self.raw_views]
            acq_time = time.perf_counter() - acq_start

            # ===================================================
            # ARUCO DETECTION  — left camera only (frames[1])
            # Triggered when self.run_aruco == True
            # (set by MultiCamPublisher on /climb_state "aruco_scan")
            # ===================================================
            if self.run_aruco:
                corners, ids = aruco_detect_markers(
                    frames[1],                          # raw BGR left cam
                    self.aruco_dict, self.aruco_params,
                    self.aruco_detector, self.use_new_api
                )

                raw_stage    = None
                marker_found = False

                if ids is not None:
                    for k, marker_id in enumerate(ids.flatten()):
                        if marker_id != ARUCO_TARGET_ID:
                            continue
                        marker_found = True
                        angle_deg    = aruco_angle_from_corners(corners[k])
                        raw_stage    = aruco_classify_stage(angle_deg)
                        print(f"[ARUCO] id={marker_id} angle={angle_deg:.1f}° stage={raw_stage}")
                        break   # only care about first matching marker

                # Stability filter — require ARUCO_STABILITY_FRAMES consistent readings
                if marker_found and raw_stage is not None:
                    self._aruco_history.append(raw_stage)
                else:
                    self._aruco_history.clear()

                # Keep buffer trimmed
                if len(self._aruco_history) > ARUCO_STABILITY_FRAMES:
                    self._aruco_history = self._aruco_history[-ARUCO_STABILITY_FRAMES:]

                is_stable = (
                    len(self._aruco_history) == ARUCO_STABILITY_FRAMES
                    and len(set(self._aruco_history)) == 1
                )

                if is_stable:
                    self._aruco_confirmed  = self._aruco_history[-1]
                    self.current_aruco_stage = ARUCO_STAGE_STRINGS.get(
                        self._aruco_confirmed, "none"
                    )
                    print(f"[ARUCO] STABLE → {self.current_aruco_stage}")
            else:
                # Reset when detection is off so stale data is not published
                self._aruco_history.clear()
                self._aruco_confirmed    = None
                self.current_aruco_stage = "none"

            # ===================================================
            # RAMP DETECTION  — left camera only (frames[1])
            # Triggered when self.run_ramp == True
            # (set by MultiCamPublisher on /climb_state "ramp")
            #
            # HOW IT WORKS:
            #   1. Apply CLAHE to left cam frame (same preprocessing as YOLO)
            #   2. Run box_model on that single frame
            #   3. For every detected box, calculate its center (cx, cy)
            #   4. If center is inside the ROI rectangle → ramp_in_roi = True
            #   5. Publisher sends that Bool to /box_present at 30 Hz
            #
            # TO CHANGE ROI: edit RAMP_ROI_X1/Y1/X2/Y2 at the top of this file
            # TO CHANGE CONFIDENCE: edit RAMP_CONF at the top of this file
            # ===================================================
            if self.run_ramp:
                # Step 1: preprocess left cam frame with CLAHE (BGR → gray 3ch)
                ramp_frame = apply_clahe(frames[1])

                # Step 2: run box detection model on the single preprocessed frame
                ramp_results = box_model.predict(ramp_frame, conf=RAMP_CONF, verbose=False)

                # Step 3 & 4: check if any detection center is inside the ROI
                in_roi = False
                for box in ramp_results[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    cx = (x1 + x2) / 2.0   # horizontal center of this detection
                    cy = (y1 + y2) / 2.0   # vertical center of this detection
                    if RAMP_ROI_X1 <= cx <= RAMP_ROI_X2 and RAMP_ROI_Y1 <= cy <= RAMP_ROI_Y2:
                        in_roi = True
                        break   # one match is enough

                self.ramp_in_roi = in_roi
                print(f"[RAMP] in_roi={in_roi}")

            else:
                # Reset when ramp mode is off — prevents stale True from being published
                self.ramp_in_roi = False

            box_time = 0.0
            sym_time = 0.0

            if run_yolo:
                # ===================================================
                # Preprocess all 3 frames before they hit ANY model
                # ===================================================
                preprocessed_frames = [apply_clahe(f) for f in frames]

                # ===================================================
                # 2. FINAL2.PT — TRUE BATCH INFERENCE (all 3 cameras)
                #    --> Now uses preprocessed frames
                # ===================================================
                box_start = time.perf_counter()
                # print("boxin")
                box_results = box_model.predict(preprocessed_frames, conf=BOX_CONF, verbose=True)
                # print("boxout")
                box_time = time.perf_counter() - box_start

                # Build dynamic classification batch
                valid_cam_indices    = []
                classification_frames = []
                largest_boxes        = []
                largest_areas        = []
                self.left_alignment = [0.0, 0.0, 0.0, 0.0]
                self.alignment_complete = False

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
                        x1, y1, x2, y2 = map(int, largest_xyxy)
                        print(f"\033[91m{CAM_NAMES[i]}: x1={x1}, y1={y1}, x2={x2}, y2={y2}\033[0m")
                        largest_areas.append(largest_area)
                        # FRONT camera only (index 0)
                        if i == 0:
                            center_x = int((largest_xyxy[0] + largest_xyxy[2]) / 2)
                            print(f"CENTER | area={largest_area:.0f} | center_x={center_x}"*10)
                            if self.climb_state == 'alignup':
                                target_x = FRONT_ALIGN_UP_TARGET_X
                                target_area = FRONT_ALIGN_UP_TARGET_AREA
                            elif self.climb_state == 'aligndown':
                                target_x = FRONT_ALIGN_DOWN_TARGET_X
                                target_area = FRONT_ALIGN_DOWN_TARGET_AREA
                            else:
                                pass
                            if self.climb_state in ['alignup','aligndown']:
                                x_error = target_x - center_x
                                area_error = target_area - largest_area

                                aligned_x = abs(x_error) <= ALIGN_X_TOLERANCE
                                aligned_area = abs(area_error) <= ALIGN_AREA_TOLERANCE

                                if aligned_x and aligned_area:
                                    self.left_alignment = [0.0, 0.0, 0.0, 0.0]
                                    self.alignment_complete = True
                                else:
                                    self.alignment_complete = False

                                    cmd_y = self.kp_area * area_error
                                    cmd_x = self.kp_x * x_error

                                    cmd_x = self.clamp(cmd_x, -MAX_CMD, MAX_CMD)
                                    cmd_y = self.clamp(cmd_y, -MAX_CMD, MAX_CMD)

                                    # self.left_alignment = [
                                    #     -float(cmd_x),   #x
                                    #     float(cmd_y),   #y
                                    #     0.0,
                                    #     0.0
                                    # ]
                                    self.left_alignment = [
                                        float(cmd_x),   #x
                                        float(cmd_y),   #y
                                        0.0,
                                        0.0
                                    ]
                                print(f"Cam front: {self.left_alignment}")

                        elif i == 1:
                            center_x = int((largest_xyxy[0] + largest_xyxy[2]) / 2)
                            print(f"LEFT | area={largest_area:.0f} | center_x={center_x}"*10)
                            print("Align to LEFT")
                            if self.climb_state == 'alignup':
                                target_x = LEFT_ALIGN_UP_TARGET_X
                                target_area = LEFT_ALIGN_UP_TARGET_AREA
                            elif self.climb_state == 'aligndown':
                                target_x = LEFT_ALIGN_DOWN_TARGET_X
                                target_area = LEFT_ALIGN_DOWN_TARGET_AREA

                            elif self.climb_state == 'armalignup':
                                target_x1 = ARM_ALIGN_UP_TARGET_X1
                                target_x2 = ARM_ALIGN_UP_TARGET_X2
                                target_area = ARM_ALIGN_UP_TARGET_AREA
                            elif self.climb_state == 'armaligndown':
                                target_x1 = ARM_ALIGN_DOWN_TARGET_X1
                                target_x2 = ARM_ALIGN_DOWN_TARGET_X2
                                target_area = ARM_ALIGN_DOWN_TARGET_AREA

                            else:
                                pass
                            if self.climb_state in ['armalignup','armaligndown','alignup','aligndown']:
                                if x1 < target_x1:
                                    x_error = -(x1 - target_x1)
                                    print(f"\033[93mx_error: {x_error}\033[0m")
                                elif x2 > target_x2:
                                    x_error = -(x2 - target_x2)
                                    print(f"\033[93mx_error: {x_error}\033[0m")
                                else:
                                    x_error = 0
                                    print(f"\033[93mx_error: {x_error}\033[0m")
                                area_error = target_area - largest_area


                                if self.climb_state in ['armalignup', 'armaligndown']:
                                                                        # print("vekjvnekjrve")
                                    if not self.x_locked:
                                        aligned_x = abs(x_error) <= ALIGN_X_TOLERANCE
                                        x_error_velocity = abs(x_error - self.prev_x_error) / dt

                                        if aligned_x and x_error_velocity < 0.10:
                                            if self.x_lock_start_time is None:
                                                self.x_lock_start_time = time.time()
                                            elif time.time() - self.x_lock_start_time >= 0.1:
                                                self.x_locked = True
                                                self.x_lock_start_time = None
                                        else:
                                            self.x_lock_start_time = None
                                        # cmd_y = self.kp_x * x_error

                                        # cmd_y = self.clamp(cmd_y, -MAX_CMD, MAX_CMD)

                                        self.x_integral += x_error * dt
                                        self.x_integral = self.clamp(self.x_integral, -500, 500)

                                        x_derivative = (x_error - self.prev_x_error) / dt
                                        self.prev_x_error = x_error

                                        cmd_y = (
                                            self.kp_x * x_error
                                            + self.ki_x * self.x_integral
                                            + self.kd_x * x_derivative
                                        )

                                        yaw = self.current_yaw
                                        yaw_error = (self.target_yaw - yaw + 180) % 360 - 180

                                        cmd_w = self.rotate_kp * yaw_error
                                        cmd_w = self.clamp(cmd_w, -30, 30)
                                        cmd_w = -cmd_w

                                        self.left_alignment = [
                                            0.0,
                                            -float(cmd_y),
                                            float(cmd_w),
                                            0.0
                                        ]

                                    else:

                                        # Camera correction
                                        # cmd_y = self.kp_x * x_error
                                        # cmd_y = self.clamp(cmd_y, -MAX_CMD, MAX_CMD)

                                        self.x_integral += x_error * dt
                                        self.x_integral = self.clamp(self.x_integral, -500, 500)

                                        x_derivative = (x_error - self.prev_x_error) / dt
                                        self.prev_x_error = x_error

                                        cmd_y = (
                                            self.kp_x * x_error
                                            + self.ki_x * self.x_integral
                                            + self.kd_x * x_derivative
                                        )

                                        cmd_y = self.clamp(cmd_y, -MAX_CMD, MAX_CMD)

                                        # Lidar correction
                                        if self.climb_state == "armalignup":
                                            lidar_error = ARM_ALIGN_UP_LIDAR - self.left_lidar
                                        else:
                                            lidar_error = ARM_ALIGN_DOWN_LIDAR - self.left_lidar

                                        cmd_x = self.kp_area * lidar_error
                                        cmd_x = self.clamp(cmd_x, -MAX_CMD, MAX_CMD)

                                        # Yaw correction
                                        yaw = self.current_yaw
                                        yaw_error = (self.target_yaw - yaw + 180) % 360 - 180

                                        cmd_w = self.rotate_kp * yaw_error
                                        cmd_w = self.clamp(cmd_w, -30, 30)
                                        cmd_w = -cmd_w

                                        self.left_alignment = [
                                            float(cmd_x),   # Lidar
                                            -float(cmd_y),   # Camera
                                            float(cmd_w),   # Yaw
                                            0.0
                                        ]

                                        # if abs(lidar_error) < 5 and abs(x_error) <= ALIGN_X_TOLERANCE:
                                        #     self.left_alignment = [0.0, 0.0, 0.0, 0.0]
                                        #     self.alignment_complete = True
                                        #     self.x_locked = False

                                        if abs(lidar_error) < 15 and abs(x_error) <= ALIGN_X_TOLERANCE:

                                            if self.align_start_time is None:
                                                self.align_start_time = time.time()

                                            elif time.time() - self.align_start_time >= 0.5:
                                                self.left_alignment = [0.0, 0.0, 0.0, 0.0]
                                                self.alignment_complete = True
                                                self.x_locked = False
                                                self.x_integral = 0.0
                                                self.prev_x_error = 0.0
                                                self.align_start_time = None

                                        else:
                                            self.align_start_time = None

                                    # else:

                                    #     if self.climb_state == "armalignup":
                                    #         lidar_error = ARM_ALIGN_UP_LIDAR - self.left_lidar
                                    #     else:
                                    #         lidar_error = ARM_ALIGN_DOWN_LIDAR - self.left_lidar

                                    #     cmd_x = self.kp_area * lidar_error
                                    #     cmd_x = self.clamp(cmd_x, -MAX_CMD, MAX_CMD)

                                    #     yaw = self.current_yaw
                                    #     yaw_error = (self.target_yaw - yaw + 180) % 360 - 180

                                    #     cmd_w = self.rotate_kp * yaw_error
                                    #     cmd_w = self.clamp(cmd_w, -30, 30)
                                    #     cmd_w = -cmd_w

                                    #     self.left_alignment = [
                                    #         float(cmd_x),
                                    #         0.0,
                                    #         float(cmd_w),
                                    #         0.0
                                    #     ]

                                    #     if abs(lidar_error) < 5:
                                    #         self.left_alignment = [0.0, 0.0, 0.0, 0.0]
                                    #         self.alignment_complete = True
                                    #         self.x_locked = False
                                            
                                                                

                                aligned_x = abs(x_error) <= ALIGN_X_TOLERANCE
                                aligned_area = abs(area_error) <= ALIGN_AREA_TOLERANCE


                                if self.climb_state in ['armalignup', 'armaligndown']:
                                    pass
                                elif aligned_x and aligned_area:
                                    self.left_alignment = [0.0, 0.0, 0.0, 0.0]
                                    self.alignment_complete = True
                                else:
                                    self.alignment_complete = False

                                    cmd_x = self.kp_area * area_error
                                    cmd_y = self.kp_x * x_error
                                    yaw = self.current_yaw
                                    # self.get_logger().info(f"YAW: {yaw}")
                                    yaw_error = (self.target_yaw - yaw + 180) % 360 - 180

                                    cmd_w = self.rotate_kp * yaw_error

                                    cmd_x = self.clamp(cmd_x, -MAX_CMD, MAX_CMD)
                                    cmd_y = self.clamp(cmd_y, -MAX_CMD, MAX_CMD)

                                    cmd_x = self.clamp(cmd_x, -MAX_CMD, MAX_CMD)
                                    cmd_y = self.clamp(cmd_y, -MAX_CMD, MAX_CMD)




                                    cmd_w = self.clamp(cmd_w, -30, 30)
                                    cmd_w = -cmd_w

                                    # self.left_alignment = [
                                    #     float(cmd_y),
                                    #     -float(cmd_x),
                                    #     0.0,
                                    #     0.0
                                    # ]
                                    self.left_alignment = [
                                        -float(cmd_x),
                                        -float(cmd_y),
                                        
                                        float(cmd_w),
                                        0.0
                                    ]
                                print(f"Cam left: {self.left_alignment}")

                        elif i == 2:
                            center_x = int((largest_xyxy[0] + largest_xyxy[2]) / 2)
                            print(f"RIGHT | area={largest_area:.0f} | center_x={center_x}"*10)
                            print("Align to RIGHT")
                            if self.climb_state == 'alignup':
                                target_x = RIGHT_ALIGN_UP_TARGET_X
                                target_area = RIGHT_ALIGN_UP_TARGET_AREA
                            elif self.climb_state == 'aligndown':
                                target_x = RIGHT_ALIGN_DOWN_TARGET_X
                                target_area = RIGHT_ALIGN_DOWN_TARGET_AREA
                            else:
                                pass
                            if self.climb_state in ['alignup','aligndown']:
                                x_error = target_x - center_x
                                area_error = target_area - largest_area

                                aligned_x = abs(x_error) <= ALIGN_X_TOLERANCE
                                aligned_area = abs(area_error) <= ALIGN_AREA_TOLERANCE

                                if aligned_x and aligned_area:
                                    self.left_alignment = [0.0, 0.0, 0.0, 0.0]
                                    self.alignment_complete = True
                                else:
                                    self.alignment_complete = False

                                    cmd_x = self.kp_area * area_error
                                    cmd_y = self.kp_x * x_error

                                    cmd_x = self.clamp(cmd_x, -MAX_CMD, MAX_CMD)
                                    cmd_y = self.clamp(cmd_y, -MAX_CMD, MAX_CMD)

                                    self.left_alignment = [
                                        float(cmd_x),
                                        float(cmd_y),
                                        0.0,
                                        0.0
                                    ]
                                print(f"Cam right: {self.left_alignment}")

                            # cmd_x = self.kp_area * area_error
                            # cmd_y = self.kp_x * x_error

                            # cmd_x = self.clamp(cmd_x, -MAX_CMD, MAX_CMD)
                            # cmd_y = self.clamp(cmd_y, -MAX_CMD, MAX_CMD)

                            # self.left_alignment = [
                            #     float(cmd_y),
                            #     # 0.0,
                            #     -1*float(cmd_x),
                            #     0.0,
                            #     0.0
                            # ]
                        # Re-use the exact same preprocessed frame! No need to apply CLAHE twice.
                        classification_frames.append(preprocessed_frames[i])
                    # else:
                    #     # No box — clear this camera
                    #     self.smoothers[i].clear()
                    #     if i == 0:
                    #         self.left_alignment = [0.0, 0.0, 0.0, 0.0]
                    #     if i==1:
                    #         self.left_alignment = [0.0, 0.0, 0.0, 0.0]
                    #     if i==2:
                    #         self.left_alignment = [0.0, 0.0, 0.0, 0.0]
                    #     self.huds[i] = {"box": None, "sym": None, "label": None,
                    #                     "iou": 0.0, "area": 0}
                    #     self.ros_state[i] = TYPE_NONE
                    else:
                        self.smoothers[i].clear()

                        self.huds[i] = {
                            "box": None,
                            "sym": None,
                            "label": None,
                            "iou": 0.0,
                            "area": 0
                        }

                        self.ros_state[i] = TYPE_NONE

                # ===================================================
                # 3. WITHR1SYM.PT — DYNAMIC BATCH INFERENCE
                #    --> Now uses the exact same preprocessed frames
                # ===================================================
                if len(classification_frames) > 0:
                    sym_start = time.perf_counter()
                    print("symin")
                    sym_results = sym_model.predict(
                        classification_frames, conf=CONF_LEVEL, verbose=False)
                    print("symout")
                    
                    sym_time = time.perf_counter() - sym_start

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

                        self.huds[cam_idx] = {
                            "box":   l_box,
                            "sym":   best_sym_xyxy,
                            "label": stable_label,
                            "iou":   best_iou,
                            "area":  l_area,
                        }
                        self.ros_state[cam_idx] = encode_type(stable_label)

            # ===================================================
            # 4. DRAW HUD ON DISPLAY BUFFERS
            #    We still draw on the original 'frames' array
            #    so the web stream shows natural RGB!
            # ===================================================
            for i in range(len(CAMERA_IDS)):
                self._draw_hud(i, frames[i])
                # self.display_views[i][:] = frames[i]

            loop_time = time.perf_counter() - loop_start
            fps = 1.0 / loop_time if loop_time > 0 else 0.0

            if run_yolo:
                n_cls = len(classification_frames) if run_yolo else 0
                print(
                    f"[TIMING] Acq: {acq_time*1000:.1f}ms | "
                    f"final2 batch(3): {box_time*1000:.1f}ms | "
                    f"withr1sym batch({n_cls}): {sym_time*1000:.1f}ms | "
                    f"Loop: {loop_time*1000:.1f}ms | FPS: {fps:.1f}"
                )

            time.sleep(0.001)

    def _draw_hud(self, i, frame):
        frame_draw = frame.copy()
        hud = self.huds[i]

        # Draw largest final2 box (yellow)
        if hud["box"] is not None:
            bx1, by1, bx2, by2 = map(int, hud["box"])
            cv2.rectangle(frame_draw, (bx1, by1), (bx2, by2), (0, 255, 255), 2)

        # Draw matched symbol box (colored by label)
        if hud["sym"] is not None and hud["label"]:
            sx1, sy1, sx2, sy2 = map(int, hud["sym"])
            color = LABEL_COLOR.get(hud["label"], (0, 255, 0))
            cv2.rectangle(frame_draw, (sx1, sy1), (sx2, sy2), color, 3)

        display_label = hud["label"] if hud["label"] else "None"

        # HUD text overlays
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

        # Write to display buffer (read by MJPEG server)
        np.copyto(self.display_views[i], frame_draw)


# ===============================================================
# MAIN
# ===============================================================
def main():
    n_cams    = len(CAMERA_IDS)
    buf_shape = (FRAME_H, FRAME_W, 3)
    buf_size  = FRAME_H * FRAME_W * 3

    # --- Shared memory for RAW camera frames (written by workers) ---
    raw_bufs = []
    for _ in range(n_cams):
        buf = mp.RawArray(ctypes.c_uint8, buf_size)
        np.frombuffer(buf, dtype=np.uint8)[:] = 0
        raw_bufs.append(buf)

    # --- Shared memory for DISPLAY frames (written by inference thread) ---
    disp_bufs = []
    for _ in range(n_cams):
        buf = mp.RawArray(ctypes.c_uint8, buf_size)
        np.frombuffer(buf, dtype=np.uint8)[:] = 0
        disp_bufs.append(buf)

    stop_event = mp.Event()

    # --- Start camera worker processes ---
    processes = []
    for i in range(n_cams):
        p = mp.Process(
            target=cam_worker,
            args=(CAMERA_IDS[i], CAM_NAMES[i], raw_bufs[i],
                  buf_shape, stop_event),
            daemon=True,
        )
        p.start()
        processes.append(p)
        print(f"[MAIN] Started {CAM_NAMES[i]} worker (/dev/video{CAMERA_IDS[i]})")

    # --- NumPy views into shared memory ---
    raw_views = [
        np.frombuffer(raw_bufs[i], dtype=np.uint8).reshape(buf_shape)
        for i in range(n_cams)
    ]
    disp_views = [
        np.frombuffer(disp_bufs[i], dtype=np.uint8).reshape(buf_shape)
        for i in range(n_cams)
    ]

    # --- ROS state array (updated by inference thread, read by publisher) ---
    ros_state = [TYPE_NONE] * n_cams

    # --- Start inference thread (owns the GPU) ---
    inference = InferenceThread(raw_views, disp_views, ros_state, stop_event)
    inference.start()

    # --- Start MJPEG server ---
    handler       = make_stream_handler(disp_views, stop_event)
    server        = ThreadingHTTPServer(("0.0.0.0", 5000), handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    print("\n=======================================================")
    print(" BATCHED INFERENCE v2 — Jetson Orin Nano")
    print(f" Cameras  : /dev/video{CAMERA_IDS[0]}  "
          f"/dev/video{CAMERA_IDS[1]}  "
          f"/dev/video{CAMERA_IDS[2]}")
    print(f" Models   : 1x final2.pt + 1x withr1sym.pt = 2 total")
    print(f" Batch    : final2(bs=3) → withr1sym(bs=dynamic)")
    print(f" YOLO     : every {YOLO_EVERY_N} frames")
    print(f" Smoother : window={SMOOTH_WINDOW} (majority vote)")
    print(" Classes  : class0=Fake(3)  class1=Real(2)  r1kfs=R1(1)")
    print(" FEED     : http://localhost:5001")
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

    # --- Start ROS2 publisher in main thread ---
    rclpy.init()
    node = MultiCamPublisher(
        ros_state,
        inference
    )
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