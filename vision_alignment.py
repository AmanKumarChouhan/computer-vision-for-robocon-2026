#!/usr/bin/env python3

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import rclpy
from rclpy.node import Node

from std_msgs.msg import Float32MultiArray


MODEL_PATH = "boxdetection200.pt"

CAMERA_ID = 1

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

CONFIDENCE = 0.7

TARGET_X = 320
TARGET_Y = 240

# Measure this experimentally
TARGET_AREA = 75000

# Tune these later
KP_X = 0.50
KP_AREA = 0.002

MAX_CMD = 100.0


# ===============================================================
# Preprocessing: CLAHE (Gray -> 3 Channel)
# ===============================================================
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def apply_clahe(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe_gray = _CLAHE.apply(gray)
    return cv2.merge([clahe_gray, clahe_gray, clahe_gray])


class VisionAlignment(Node):

    def __init__(self):

        super().__init__("vision_alignment")

        self.filtered_cx = None
        self.filtered_cy = None
        self.filtered_area = None
        self.frame_count=0
        self.alpha = 0.2

        self.publisher = self.create_publisher(
            Float32MultiArray,
            "/rpm_sp",
            10
        )

        # ---------------------------------------------------------
        # Setup CUDA (GPU)
        # ---------------------------------------------------------
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.get_logger().info(f"Loading model on {self.device}...")
        
        self.model = YOLO(MODEL_PATH)
        self.model.to(self.device)

        if self.device == "cuda:0":
            self.get_logger().info(f"✅ CUDA is AVAILABLE — GPU: {torch.cuda.get_device_name(0)}")
            # WARMUP THE MODEL (Important for fast inference on first loop)
            dummy = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
            self.model.predict(dummy, verbose=False, half=True)
        else:
            self.get_logger().warn("⚠️  CUDA is NOT available — running on CPU")

        self.cap = cv2.VideoCapture(CAMERA_ID)

        # FIX 1: Prevent Camera Buffer Lag
        # Forces OpenCV to always grab the newest frame instead of 
        # queuing up old frames and causing a delay.
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        self.timer = self.create_timer(
            0.05,
            self.process_frame
        )

        self.get_logger().info("Vision Alignment Started")

    def clamp(self, value, low, high):
        return max(low, min(high, value))

    def process_frame(self):

        ret, frame = self.cap.read()

        if not ret:
            return
        self.frame_count+=1
        if self.frame_count%5!=0:
            return
        
        
        msg = Float32MultiArray()

        # 1. Apply CLAHE Preprocessing
        preprocessed_frame = apply_clahe(frame)
        
        # Reassign 'frame' to the preprocessed grayscale image 
        # so that cv2.imshow displays the grayscale version!
        frame = preprocessed_frame.copy()

        # 2. Run YOLO (Using half=True for 2x speed if using GPU)
        use_half = (self.device == "cuda:0")
        
        # NOTE ON BATCHING: Since we only have 1 camera here, true "batching" 
        # (passing multiple frames at once) isn't possible because we only get 
        # 1 frame per moment in time. Instead, we use `half=True` (FP16 precision) 
        # to maximize single-frame inference speed!
        results = self.model.predict(
            preprocessed_frame,
            conf=CONFIDENCE,
            verbose=False,
            half=use_half,  # Speeds up inference massively on Jetson/RTX
            imgsz=320       # FIX 2: 4x faster inference by reducing resolution 
        )

        cmd_x = 0.0
        cmd_y = 0.0
        cmd_w = 0.0
        cmd_trx = 0.0

        if len(results[0].boxes) > 0:

            # Use first detection
            box = results[0].boxes[0]

            x1, y1, x2, y2 = (
                box.xyxy[0]
                .cpu()
                .numpy()
                .astype(int)
            )

            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            area = (x2 - x1) * (y2 - y1)

            if self.filtered_cx is None:

                self.filtered_cx = center_x
                self.filtered_cy = center_y
                self.filtered_area = area

            else:

                self.filtered_cx = (
                    self.alpha * center_x +
                    (1.0 - self.alpha) * self.filtered_cx
                )

                self.filtered_cy = (
                    self.alpha * center_y +
                    (1.0 - self.alpha) * self.filtered_cy
                )

                self.filtered_area = (
                    self.alpha * area +
                    (1.0 - self.alpha) * self.filtered_area
                )

            x_error = TARGET_X - center_x
            y_error = TARGET_Y - center_y
            area_error = TARGET_AREA - area

            # Distance control
            cmd_x = KP_AREA * area_error

            # Horizontal alignment
            cmd_y = KP_X * x_error

            cmd_x = self.clamp(cmd_x, -MAX_CMD, MAX_CMD)
            cmd_y = self.clamp(cmd_y, -MAX_CMD, MAX_CMD)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.circle(
                frame,
                (center_x, center_y),
                5,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                frame,
                f"CX:{center_x} CY:{center_y}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"AREA:{area}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"XERR:{x_error}",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"AERR:{area_error}",
                (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        else:

            # No target -> stop robot
            cmd_x = 0.0
            cmd_y = 0.0

        msg.data = [
            float(cmd_x),    # x
            float(cmd_y),    # y
            0.0,             # w
            0.0              # trx
        ]

        self.publisher.publish(msg)

        cv2.imshow("Vision Alignment", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            rclpy.shutdown()

    def destroy_node(self):

        self.cap.release()
        cv2.destroyAllWindows()

        super().destroy_node()


def main(args=None):

    rclpy.init(args=args)

    node = VisionAlignment()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    node.destroy_node()

    rclpy.shutdown()


if __name__ == "__main__":
    main()
