import cv2
import numpy as np
from ultralytics import YOLO
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool

# --- Additional imports for CUDA check, web stream, and threading ---
import torch
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

# -----------------------------
# LOAD MODEL
# -----------------------------
model = YOLO("withr1sym.pt")   # path to your trained model

# -----------------------------
# CUDA STATUS CHECK
# -----------------------------
# Print whether YOLO is using CUDA (GPU) or CPU to the terminal.
if torch.cuda.is_available():
    print(f"\n  ✅ CUDA is AVAILABLE — GPU: {torch.cuda.get_device_name(0)}")
    model.to('cuda')
else:
    print("\n  ⚠️  CUDA is NOT available — running on CPU")
print(f"  Model device: {next(model.model.parameters()).device}\n")

# -----------------------------
# REGION OF INTEREST (ROI)
# -----------------------------
# Define the smaller bounding-box region (x1, y1, x2, y2)
# Only detections whose CENTER falls inside this box trigger the topic.
# Adjust these values to match the exact area you need.
ROI_X1 = 83
ROI_Y1 = 39
ROI_X2 = 247
ROI_Y2 = 167

# -----------------------------
# CLAHE (same preprocessing used during training)
# -----------------------------
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def apply_clahe(frame: np.ndarray) -> np.ndarray:
    """Convert frame to grayscale, apply CLAHE, return 3-channel result."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe_gray = _CLAHE.apply(gray)
    return cv2.merge([clahe_gray, clahe_gray, clahe_gray])

# -----------------------------
# COORDINATE GRID SETTINGS
# -----------------------------
GRID_SPACING = 80          # pixels between grid lines
GRID_COLOR = (80, 80, 80)  # dark gray grid lines
GRID_LABEL_COLOR = (200, 200, 200)  # light gray labels

# Track mouse position for live coordinate readout
mouse_x, mouse_y = 0, 0

def mouse_callback(event, x, y, flags, param):
    global mouse_x, mouse_y
    mouse_x, mouse_y = x, y
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"  [CLICK] x={x}, y={y}")

# -----------------------------
# ROS2 NODE
# -----------------------------
class SpearDetectionNode(Node):
    def __init__(self):
        super().__init__('spear_detection_node')
        self.pub = self.create_publisher(Bool, '/box_present', 10)  # ← changed
        self.get_logger().info(
            f"SpearDetectionNode ready — publishing on /box_present "
            f"(ROI: [{ROI_X1},{ROI_Y1}]-[{ROI_X2},{ROI_Y2}])"
        )

    def publish_detection(self, detected_in_roi: bool):
        msg = Bool()
        msg.data = detected_in_roi
        self.pub.publish(msg)

# -----------------------------
# HELPER: draw dashed rectangle
# -----------------------------
def draw_dashed_rect(img, pt1, pt2, color, thickness=2, dash_len=10):
    x1, y1 = pt1
    x2, y2 = pt2
    # Top edge
    for x in range(x1, x2, dash_len * 2):
        cv2.line(img, (x, y1), (min(x + dash_len, x2), y1), color, thickness)
    # Bottom edge
    for x in range(x1, x2, dash_len * 2):
        cv2.line(img, (x, y2), (min(x + dash_len, x2), y2), color, thickness)
    # Left edge
    for y in range(y1, y2, dash_len * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash_len, y2)), color, thickness)
    # Right edge
    for y in range(y1, y2, dash_len * 2):
        cv2.line(img, (x2, y), (x2, min(y + dash_len, y2)), color, thickness)

# -----------------------------
# HELPER: draw coordinate grid + labels
# -----------------------------
def draw_coord_grid(img, spacing, color, label_color):
    h, w = img.shape[:2]
    # Vertical lines
    for x in range(0, w, spacing):
        cv2.line(img, (x, 0), (x, h), color, 1)
        cv2.putText(img, str(x), (x + 2, 12),
                    cv2.FONT_HERSHEY_PLAIN, 0.8, label_color, 1)
    # Horizontal lines
    for y in range(0, h, spacing):
        cv2.line(img, (0, y), (w, y), color, 1)
        cv2.putText(img, str(y), (2, y - 3),
                    cv2.FONT_HERSHEY_PLAIN, 0.8, label_color, 1)

# -----------------------------
# OPEN EXTERNAL CAMERA
# -----------------------------
# 0 = default, try 1,2,... if not working
cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("Error: Cannot open camera")
    exit()

# Optional: set resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# -----------------------------
# INIT ROS2
# -----------------------------
rclpy.init()
node = SpearDetectionNode()

# Register mouse callback
WINDOW_NAME = "YOLO Grayscale Stream"
cv2.namedWindow(WINDOW_NAME)
cv2.setMouseCallback(WINDOW_NAME, mouse_callback)

print("\n  === DEBUG COORDINATE MODE ===")
print("  Grid lines every 80px with coordinate labels")
print("  Mouse coords shown live at bottom-left")
print("  LEFT-CLICK to print exact (x,y) to terminal")
print(f"  Current ROI: ({ROI_X1},{ROI_Y1}) → ({ROI_X2},{ROI_Y2})")
print("  Press 'q' to quit\n")

# -----------------------------
# MJPEG STREAM via built-in http.server (no Flask needed)
# -----------------------------
# Same approach as the 3-camera code. No external dependencies.
# Access from host browser: http://localhost:5000
_latest_frame = None
_frame_lock = threading.Lock()

class _ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True

class _StreamHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # suppress per-request logs

    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-type',
                         'multipart/x-mixed-replace; boundary=frame')
        self.end_headers()
        try:
            while True:
                with _frame_lock:
                    frame = _latest_frame
                if frame is None:
                    time.sleep(0.05)
                    continue
                ok, jpeg = cv2.imencode(
                    '.jpg', frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                if not ok:
                    time.sleep(0.033)
                    continue
                data = jpeg.tobytes()
                self.wfile.write(b'--frame\r\n')
                self.send_header('Content-type',   'image/jpeg')
                self.send_header('Content-length', len(data))
                self.end_headers()
                self.wfile.write(data)
                self.wfile.write(b'\r\n')
                time.sleep(0.033)  # ~30 FPS cap
        except Exception:
            pass

_http_server = _ThreadingHTTPServer(('0.0.0.0', 5000), _StreamHandler)
_server_thread = threading.Thread(target=_http_server.serve_forever, daemon=True)
_server_thread.start()
print("  🌐 Live stream at:  http://localhost:5000\n")

# -----------------------------
# LOOP
# -----------------------------
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Apply CLAHE preprocessing (matches training pipeline)
        gray_3ch = apply_clahe(frame)

        # Run YOLO
        results = model(gray_3ch, imgsz=640, conf=0.75,verbose=False)

        # Draw results
        annotated = results[0].plot()

        # --- Draw coordinate grid ---
        draw_coord_grid(annotated, GRID_SPACING, GRID_COLOR, GRID_LABEL_COLOR)

        # --- Check if ANY detection center is inside the ROI ---
        in_roi = False
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            # Draw detection center crosshair + coords
            cxi, cyi = int(cx), int(cy)
            cv2.drawMarker(annotated, (cxi, cyi), (0, 0, 255),
                           cv2.MARKER_CROSS, 14, 2)
            cv2.putText(annotated, f"({cxi},{cyi})", (cxi + 6, cyi - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

            if ROI_X1 <= cx <= ROI_X2 and ROI_Y1 <= cy <= ROI_Y2:
                in_roi = True

        # Publish only when object is in the ROI
        node.publish_detection(in_roi)

        # --- Draw ROI on annotated frame ---
        roi_color = (0, 255, 0) if in_roi else (0, 255, 255)  # green if active, yellow otherwise
        draw_dashed_rect(annotated, (ROI_X1, ROI_Y1), (ROI_X2, ROI_Y2), roi_color, 2)

        # ROI corner labels
        cv2.putText(annotated, f"({ROI_X1},{ROI_Y1})", (ROI_X1, ROI_Y1 - 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, roi_color, 1)
        cv2.putText(annotated, f"({ROI_X2},{ROI_Y2})", (ROI_X2 - 70, ROI_Y2 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, roi_color, 1)

        # ROI status label
        status_text = "ROI: DETECTED" if in_roi else "ROI: clear"
        cv2.putText(annotated, status_text, (ROI_X1, ROI_Y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, roi_color, 2)

        # --- Live mouse coordinate readout (bottom-left) ---
        cv2.putText(annotated, f"Mouse: ({mouse_x}, {mouse_y})", (8, 470),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        # Update the frame for the web stream
        with _frame_lock:
            _latest_frame = annotated.copy()

        # Show locally (wrapped in try/except for headless Docker environments)
        try:
            cv2.imshow(WINDOW_NAME, annotated)
        except cv2.error:
            pass  # No display available (running in Docker without X11)

        # Spin ROS2 once (non-blocking)
        rclpy.spin_once(node, timeout_sec=0)

        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("\nInterrupted.")

# -----------------------------
# CLEANUP
# -----------------------------
cap.release()
cv2.destroyAllWindows()
node.destroy_node()
rclpy.shutdown()