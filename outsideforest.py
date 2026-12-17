#!/usr/bin/env python3
"""
outsideforest.py — 3-ROI Step Detection (single camera)

Uses withr1sym.pt with CLAHE preprocessing.
Three ROIs (left-to-right) map to Step 1, Step 2, Step 3.
For each ROI the highest-confidence detection whose center falls
inside the box determines the step type.

CLASS MAPPING (from Ultralytics dataset):
  index 0  →  class0  →  Fake   →  TYPE_FAKE = 3
  index 1  →  class1  →  Real   →  TYPE_REAL = 2
  index 2  →  r1kfs   →  R1     →  TYPE_R1   = 1
  none     →  None    →  TYPE_NONE = 0

ROS2 PUBLISHER:
  /forest_steps  →  Int32MultiArray  →  [step1, step2, step3]
  Example: [2, 1, 3]  =  Step1=Real, Step2=R1, Step3=Fake

COORDINATE FINDER:
  - Grid overlay with pixel labels every 80 px
  - Live mouse position shown at bottom-left
  - LEFT-CLICK prints exact (x, y) to terminal
  - Use these coordinates to set the ROI_* constants below

Press 'q' to quit.
"""

import cv2
import torch
import numpy as np
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray

from ultralytics import YOLO

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_PATH = "withr1sym.pt"
CONFIDENCE = 0.7
CAMERA_ID  = 1

# ─────────────────────────────────────────────
# CLASS MAPPING
# ─────────────────────────────────────────────
TYPE_NONE = 0
TYPE_R1   = 1
TYPE_REAL = 2
TYPE_FAKE = 3

# Map YOLO class index → our type code
CLASS_TO_TYPE = {
    0: TYPE_FAKE,   # class0 → Fake
    1: TYPE_REAL,   # class1 → Real
    2: TYPE_R1,     # r1kfs  → R1
}

TYPE_LABELS = {
    TYPE_NONE: "None",
    TYPE_R1:   "R1",
    TYPE_REAL: "Real",
    TYPE_FAKE: "Fake",
}

# ─────────────────────────────────────────────
# ROI DEFINITIONS  (x1, y1, x2, y2)
# ROI 1 = leftmost  → Step 1
# ROI 2 = middle    → Step 2
# ROI 3 = rightmost → Step 3
#
# *** USE THE COORDINATE FINDER (mouse + grid)
#     TO DETERMINE THESE VALUES, THEN UPDATE ***
# ─────────────────────────────────────────────
ROI_1 = (10,  60,  160, 260)    # Step 1 — LEFT   (adjust!)
ROI_2 = (220, 60,  400, 260)    # Step 2 — CENTER (adjust!)
ROI_3 = (460, 60,  630, 260)    # Step 3 — RIGHT  (adjust!)

ROIS = [ROI_1, ROI_2, ROI_3]
ROI_NAMES = ["Step1", "Step2", "Step3"]
ROI_COLORS_DEFAULT = [
    (0, 255, 255),  # yellow
    (0, 255, 255),
    (0, 255, 255),
]
ROI_COLORS_ACTIVE = [
    (0, 255, 0),    # green when detection inside
    (0, 255, 0),
    (0, 255, 0),
]

# ─────────────────────────────────────────────
# COORDINATE GRID SETTINGS
# ─────────────────────────────────────────────
GRID_SPACING    = 80
GRID_COLOR      = (80, 80, 80)
GRID_LABEL_CLR  = (200, 200, 200)

# ─────────────────────────────────────────────
# MOUSE CALLBACK — live coordinate readout
# ─────────────────────────────────────────────
mouse_x, mouse_y = 0, 0

def mouse_callback(event, x, y, flags, param):
    global mouse_x, mouse_y
    mouse_x, mouse_y = x, y
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"  [CLICK] x={x}, y={y}")

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def draw_dashed_rect(img, pt1, pt2, color, thickness=2, dash_len=10):
    x1, y1 = pt1
    x2, y2 = pt2
    for x in range(x1, x2, dash_len * 2):
        cv2.line(img, (x, y1), (min(x + dash_len, x2), y1), color, thickness)
    for x in range(x1, x2, dash_len * 2):
        cv2.line(img, (x, y2), (min(x + dash_len, x2), y2), color, thickness)
    for y in range(y1, y2, dash_len * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash_len, y2)), color, thickness)
    for y in range(y1, y2, dash_len * 2):
        cv2.line(img, (x2, y), (x2, min(y + dash_len, y2)), color, thickness)

def draw_coord_grid(img, spacing, color, label_color):
    h, w = img.shape[:2]
    for x in range(0, w, spacing):
        cv2.line(img, (x, 0), (x, h), color, 1)
        cv2.putText(img, str(x), (x + 2, 12),
                    cv2.FONT_HERSHEY_PLAIN, 0.8, label_color, 1)
    for y in range(0, h, spacing):
        cv2.line(img, (0, y), (w, y), color, 1)
        cv2.putText(img, str(y), (2, y - 3),
                    cv2.FONT_HERSHEY_PLAIN, 0.8, label_color, 1)

# ─────────────────────────────────────────────
# CLAHE (same preprocessing used during training)
# ─────────────────────────────────────────────
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def apply_clahe(frame: np.ndarray) -> np.ndarray:
    """BGR → grayscale → CLAHE → 3-channel grayscale."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe_gray = _CLAHE.apply(gray)
    return cv2.merge([clahe_gray, clahe_gray, clahe_gray])

# ─────────────────────────────────────────────
# ROS2 NODE
# ─────────────────────────────────────────────
class ForestStepsNode(Node):
    def __init__(self):
        super().__init__('forest_steps_node')
        self.pub = self.create_publisher(Int32MultiArray, '/forest_steps', 10)
        self.get_logger().info(
            "ForestStepsNode ready — publishing [step1, step2, step3] on /forest_steps"
        )

    def publish_steps(self, step_types: list):
        """Publish [step1_type, step2_type, step3_type]."""
        msg = Int32MultiArray()
        msg.data = step_types
        self.pub.publish(msg)

# ─────────────────────────────────────────────
# GPU CHECK + MODEL LOAD
# ─────────────────────────────────────────────
torch.backends.cudnn.benchmark = True
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n  🚀 Running on: {device}")
if device == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")

model = YOLO(MODEL_PATH)
model.to(device)

# ─────────────────────────────────────────────
# CAMERA
# ─────────────────────────────────────────────
cap = cv2.VideoCapture(CAMERA_ID)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("  ❌ Could not open camera.")
    exit()

# ─────────────────────────────────────────────
# ROS2 INIT
# ─────────────────────────────────────────────
rclpy.init()
node = ForestStepsNode()

# ─────────────────────────────────────────────
# WINDOW + MOUSE
# ─────────────────────────────────────────────
WINDOW_NAME = "OutsideForest Detection"
cv2.namedWindow(WINDOW_NAME)
cv2.setMouseCallback(WINDOW_NAME, mouse_callback)

print("\n  === COORDINATE FINDER MODE ===")
print("  Grid lines every 80 px with labels")
print("  Mouse coords shown live at bottom-left")
print("  LEFT-CLICK to print exact (x, y) to terminal")
print(f"  ROI 1 (Step1): {ROI_1}")
print(f"  ROI 2 (Step2): {ROI_2}")
print(f"  ROI 3 (Step3): {ROI_3}")
print("  Press 'q' to quit\n")

# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────
prev_time = time.time()

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ── CLAHE preprocessing (matches training) ──
        model_input = apply_clahe(frame)

        # ── YOLO inference ──
        results = model(model_input, conf=CONFIDENCE, device=device, verbose=False)
        annotated = results[0].plot()

        # ── FPS / memory overlay ──
        current_time = time.time()
        fps = 1.0 / max(current_time - prev_time, 1e-6)
        prev_time = current_time

        if device == "cuda":
            mem = torch.cuda.memory_allocated(0) / 1024**2
            mem_text = f"GPU Mem: {mem:.0f} MB"
        else:
            mem_text = "CPU mode"

        cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(annotated, mem_text, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        # ── Coordinate grid ──
        draw_coord_grid(annotated, GRID_SPACING, GRID_COLOR, GRID_LABEL_CLR)

        # ── Classify each ROI ──
        step_types = [TYPE_NONE, TYPE_NONE, TYPE_NONE]

        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            cls_id = int(box.cls[0])
            conf_val = float(box.conf[0])

            # Draw center crosshair on every detection
            cxi, cyi = int(cx), int(cy)
            cv2.drawMarker(annotated, (cxi, cyi), (0, 0, 255),
                           cv2.MARKER_CROSS, 14, 2)
            cv2.putText(annotated, f"({cxi},{cyi})", (cxi + 6, cyi - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

            # Check which ROI this detection falls into
            for i, (rx1, ry1, rx2, ry2) in enumerate(ROIS):
                if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                    det_type = CLASS_TO_TYPE.get(cls_id, TYPE_NONE)
                    # Keep the highest-confidence detection per ROI
                    if step_types[i] == TYPE_NONE or conf_val > 0:
                        step_types[i] = det_type

        # ── Publish [step1, step2, step3] ──
        node.publish_steps(step_types)

        # ── Draw ROIs + status labels ──
        for i, (rx1, ry1, rx2, ry2) in enumerate(ROIS):
            active = step_types[i] != TYPE_NONE
            color = ROI_COLORS_ACTIVE[i] if active else ROI_COLORS_DEFAULT[i]
            draw_dashed_rect(annotated, (rx1, ry1), (rx2, ry2), color, 2)

            # Corner coordinates
            cv2.putText(annotated, f"({rx1},{ry1})", (rx1, ry1 - 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
            cv2.putText(annotated, f"({rx2},{ry2})", (rx2 - 60, ry2 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

            # Step label + detected type
            type_name = TYPE_LABELS[step_types[i]]
            label = f"{ROI_NAMES[i]}: {type_name}"
            cv2.putText(annotated, label, (rx1, ry1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        # ── Summary bar at the top ──
        summary = "  |  ".join(
            f"{ROI_NAMES[i]}: {TYPE_LABELS[step_types[i]]}"
            for i in range(3)
        )
        cv2.putText(annotated, summary, (10, 475),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # ── Live mouse position ──
        cv2.putText(annotated, f"Mouse: ({mouse_x}, {mouse_y})", (440, 475),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # ── Show ──
        try:
            cv2.imshow(WINDOW_NAME, annotated)
        except cv2.error:
            pass

        # ── ROS2 spin ──
        rclpy.spin_once(node, timeout_sec=0)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("\nInterrupted.")

# ─────────────────────────────────────────────
# CLEANUP
# ─────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()
node.destroy_node()
rclpy.shutdown()
print("  ✅ Done.")
