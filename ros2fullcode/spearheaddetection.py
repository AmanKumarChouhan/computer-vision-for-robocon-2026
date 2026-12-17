import cv2
import numpy as np
from ultralytics import YOLO
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool

# =========================================================
# CUDA + THREADING
# =========================================================
import torch
import threading
import time

# =========================================================
# LIGHTWEIGHT HTTP MJPEG SERVER
# =========================================================
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

# =========================================================
# LOAD MODEL
# =========================================================
model = YOLO("exp2.pt")

# =========================================================
# CUDA STATUS CHECK
# =========================================================
if torch.cuda.is_available():
    print(f"\n✅ CUDA AVAILABLE — GPU: {torch.cuda.get_device_name(0)}")
    model.to("cuda")
else:
    print("\n⚠️ CUDA NOT AVAILABLE — USING CPU")

print(f"Model device: {next(model.model.parameters()).device}\n")

# =========================================================
# ROI SETTINGS
# =========================================================
ROI_X1 = 160
ROI_Y1 = 80
ROI_X2 = 323
ROI_Y2 = 239

# =========================================================
# GRID SETTINGS
# =========================================================
GRID_SPACING = 80
GRID_COLOR = (80, 80, 80)
GRID_LABEL_COLOR = (200, 200, 200)

# =========================================================
# MOUSE TRACKING
# =========================================================
mouse_x, mouse_y = 0, 0

def mouse_callback(event, x, y, flags, param):

    global mouse_x, mouse_y

    mouse_x, mouse_y = x, y

    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"[CLICK] x={x}, y={y}")

# =========================================================
# ROS2 NODE
# =========================================================
class SpearDetectionNode(Node):

    def __init__(self):

        super().__init__("spear_detection_node")

        self.pub = self.create_publisher(
            Bool,
            "/spear_detection",
            10
        )

        self.get_logger().info(
            f"Publishing on /spear_detection "
            f"(ROI: [{ROI_X1},{ROI_Y1}] → [{ROI_X2},{ROI_Y2}])"
        )

    def publish_detection(self, detected_in_roi):

        msg = Bool()
        msg.data = detected_in_roi

        self.pub.publish(msg)

# =========================================================
# DRAW DASHED RECTANGLE
# =========================================================
def draw_dashed_rect(
    img,
    pt1,
    pt2,
    color,
    thickness=2,
    dash_len=10
):

    x1, y1 = pt1
    x2, y2 = pt2

    # TOP
    for x in range(x1, x2, dash_len * 2):

        cv2.line(
            img,
            (x, y1),
            (min(x + dash_len, x2), y1),
            color,
            thickness
        )

    # BOTTOM
    for x in range(x1, x2, dash_len * 2):

        cv2.line(
            img,
            (x, y2),
            (min(x + dash_len, x2), y2),
            color,
            thickness
        )

    # LEFT
    for y in range(y1, y2, dash_len * 2):

        cv2.line(
            img,
            (x1, y),
            (x1, min(y + dash_len, y2)),
            color,
            thickness
        )

    # RIGHT
    for y in range(y1, y2, dash_len * 2):

        cv2.line(
            img,
            (x2, y),
            (x2, min(y + dash_len, y2)),
            color,
            thickness
        )

# =========================================================
# DRAW GRID
# =========================================================
def draw_coord_grid(
    img,
    spacing,
    color,
    label_color
):

    h, w = img.shape[:2]

    # VERTICAL
    for x in range(0, w, spacing):

        cv2.line(
            img,
            (x, 0),
            (x, h),
            color,
            1
        )

        cv2.putText(
            img,
            str(x),
            (x + 2, 12),
            cv2.FONT_HERSHEY_PLAIN,
            0.8,
            label_color,
            1
        )

    # HORIZONTAL
    for y in range(0, h, spacing):

        cv2.line(
            img,
            (0, y),
            (w, y),
            color,
            1
        )

        cv2.putText(
            img,
            str(y),
            (2, y - 3),
            cv2.FONT_HERSHEY_PLAIN,
            0.8,
            label_color,
            1
        )

# =========================================================
# OPEN CAMERA
# =========================================================
cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("❌ Cannot open camera")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# =========================================================
# ROS2 INIT
# =========================================================
rclpy.init()

node = SpearDetectionNode()

print("\n======================================")
print("DEBUG COORDINATE MODE")
print("Grid every 80px")
print(f"ROI: ({ROI_X1},{ROI_Y1}) → ({ROI_X2},{ROI_Y2})")
print("======================================\n")

# =========================================================
# MJPEG SERVER
# =========================================================
_latest_frame = None
_frame_lock = threading.Lock()

class ThreadingHTTPServer(
    ThreadingMixIn,
    HTTPServer
):
    daemon_threads = True

class StreamHandler(BaseHTTPRequestHandler):

    def log_message(self, *args):
        pass

    def do_GET(self):

        # =================================================
        # HOME PAGE
        # =================================================
        if self.path == "/":

            self.send_response(200)

            self.send_header(
                "Content-type",
                "text/html"
            )

            self.end_headers()

            html = """
            <html>

            <head>
                <title>Spearhead YOLO Stream</title>
            </head>

            <body style="
                background:#111;
                color:#eee;
                text-align:center;
                font-family:sans-serif;
            ">

            <h2>Spearhead YOLO Live Stream</h2>

            <img src="/stream" width="90%">

            </body>
            </html>
            """

            self.wfile.write(html.encode())

            return

        # =================================================
        # MJPEG STREAM
        # =================================================
        if self.path == "/stream":

            self.send_response(200)

            self.send_header(
                "Content-type",
                "multipart/x-mixed-replace; boundary=frame"
            )

            self.end_headers()

            try:

                while True:

                    with _frame_lock:

                        frame = (
                            _latest_frame.copy()
                            if _latest_frame is not None
                            else None
                        )

                    if frame is None:

                        time.sleep(0.03)
                        continue

                    ok, jpeg = cv2.imencode(
                        ".jpg",
                        frame,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 70]
                    )

                    if not ok:
                        continue

                    data = jpeg.tobytes()

                    self.wfile.write(b"--frame\r\n")

                    self.send_header(
                        "Content-type",
                        "image/jpeg"
                    )

                    self.send_header(
                        "Content-length",
                        len(data)
                    )

                    self.end_headers()

                    self.wfile.write(data)

                    self.wfile.write(b"\r\n")

                    time.sleep(0.033)

            except Exception:
                pass

# =========================================================
# START SERVER
# =========================================================
server = ThreadingHTTPServer(
    ("0.0.0.0", 5000),
    StreamHandler
)

server_thread = threading.Thread(
    target=server.serve_forever,
    daemon=True
)

server_thread.start()

print("🌐 STREAM RUNNING")
print("http://localhost:5000")

print("\n🌐 MJPEG")
print("http://localhost:5000/stream\n")

# =========================================================
# MAIN LOOP
# =========================================================
try:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # =================================================
        # GRAYSCALE
        # =================================================
        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        gray_3ch = cv2.cvtColor(
            gray,
            cv2.COLOR_GRAY2BGR
        )

        # =================================================
        # YOLO
        # =================================================
        results = model(
            gray_3ch,
            imgsz=640,
            conf=0.8,
            verbose=False
        )

        annotated = results[0].plot()

        # =================================================
        # GRID
        # =================================================
        draw_coord_grid(
            annotated,
            GRID_SPACING,
            GRID_COLOR,
            GRID_LABEL_COLOR
        )

        # =================================================
        # ROI CHECK
        # =================================================
        in_roi = False

        for box in results[0].boxes:

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            cxi = int(cx)
            cyi = int(cy)

            # CROSSHAIR
            cv2.drawMarker(
                annotated,
                (cxi, cyi),
                (0, 0, 255),
                cv2.MARKER_CROSS,
                14,
                2
            )

            # COORD TEXT
            cv2.putText(
                annotated,
                f"({cxi},{cyi})",
                (cxi + 6, cyi - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255),
                1
            )

            # ROI DETECTION
            if (
                ROI_X1 <= cx <= ROI_X2
                and
                ROI_Y1 <= cy <= ROI_Y2
            ):
                in_roi = True

        # =================================================
        # ROS2 PUBLISH
        # =================================================
        node.publish_detection(in_roi)

        # =================================================
        # ROI DRAW
        # =================================================
        roi_color = (
            (0, 255, 0)
            if in_roi
            else (0, 255, 255)
        )

        draw_dashed_rect(
            annotated,
            (ROI_X1, ROI_Y1),
            (ROI_X2, ROI_Y2),
            roi_color,
            2
        )

        # ROI LABELS
        cv2.putText(
            annotated,
            f"({ROI_X1},{ROI_Y1})",
            (ROI_X1, ROI_Y1 - 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            roi_color,
            1
        )

        cv2.putText(
            annotated,
            f"({ROI_X2},{ROI_Y2})",
            (ROI_X2 - 70, ROI_Y2 + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            roi_color,
            1
        )

        # ROI STATUS
        status_text = (
            "ROI: DETECTED"
            if in_roi
            else "ROI: clear"
        )

        cv2.putText(
            annotated,
            status_text,
            (ROI_X1, ROI_Y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            roi_color,
            2
        )

        # =================================================
        # UPDATE WEB STREAM
        # =================================================
        with _frame_lock:

            _latest_frame = annotated.copy()

        # =================================================
        # ROS2 SPIN
        # =================================================
        rclpy.spin_once(
            node,
            timeout_sec=0
        )

        time.sleep(0.001)

except KeyboardInterrupt:

    print("\nInterrupted.")

# =========================================================
# CLEANUP
# =========================================================
cap.release()

server.shutdown()

node.destroy_node()

rclpy.shutdown()

print("\nDONE")