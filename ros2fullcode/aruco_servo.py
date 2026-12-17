"""
    Stage 0  →   0°  (marker upright / normal)
    Stage 1  →  60°
    Stage 2  → 120°
    Stage 3  → 180°  (marker upside-down)
"""

import cv2
import numpy as np
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

# ─────────────────────────────────────────────
#  CONFIGURATION  –  edit these as needed
# ─────────────────────────────────────────────

CAMERA_INDEX      = 1      # /dev/video0  (USB cam) — change to 1 if needed
FRAME_WIDTH       = 640
FRAME_HEIGHT      = 480
TARGET_MARKER_ID  = 5     # ArUco marker ID printed on the servo arm
ARUCO_DICT_TYPE   = cv2.aruco.DICT_APRILTAG_36h11   # must match your printed marker

# Stage angle boundaries (degrees).
# Angles within ±TOLERANCE of a target are accepted.
STAGE_ANGLES = {0: 0, 1: 60, 2: 120, 3: 180}
TOLERANCE    = 20              # ± degrees around each stage centre

# Stage → /climb_state string mapping
STAGE_STRINGS = {
    0: "waiting_to_dock",
    1: "done_docking",
    # 2 and 3 not decided yet — publishing "none" as placeholder
    2: "none",
    3: "none",
}

# How many consecutive frames must agree before we commit to a stage change
STABILITY_FRAMES = 5

# Optional: camera intrinsic calibration (improves angle accuracy on real HW).
# Set USE_CALIBRATION = False to use a rough estimate instead.
USE_CALIBRATION   = False
CAMERA_MATRIX     = np.array([[600, 0, 320],
                               [0, 600, 240],
                               [0,   0,   1]], dtype=np.float32)
DIST_COEFFS       = np.zeros((5, 1), dtype=np.float32)

# ─────────────────────────────────────────────
#  STAGE COLOURS for on-screen display
# ─────────────────────────────────────────────

STAGE_COLORS = {
    None: (128, 128, 128),   # unknown  → grey
    0:    (0,   255,   0),   # Stage 0  → green
    1:    (0,   200, 255),   # Stage 1  → cyan
    2:    (0,   128, 255),   # Stage 2  → orange-blue
    3:    (0,     0, 255),   # Stage 3  → red
}

# ─────────────────────────────────────────────
#  ROS2 NODE
# ─────────────────────────────────────────────

class ClimbStateNode(Node):
    def __init__(self):
        super().__init__('aruco_servo_node')
        self.pub = self.create_publisher(String, '/climb_state', 10)
        self.get_logger().info("Publishing climb state on /climb_state")

    def publish_state(self, stage):
        """Publish the string corresponding to the confirmed stage."""
        state_str = STAGE_STRINGS.get(stage, "none")
        msg = String()
        msg.data = state_str
        self.pub.publish(msg)

# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────

def build_aruco_detector(dict_type):
    """Create ArUco detector compatible with both old and new OpenCV APIs."""
    aruco_dict   = cv2.aruco.getPredefinedDictionary(dict_type)
    aruco_params = cv2.aruco.DetectorParameters()
    try:
        # OpenCV 4.7+ unified API
        detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)
        use_new_api = True
    except AttributeError:
        detector = None
        use_new_api = False
    return aruco_dict, aruco_params, detector, use_new_api


def detect_markers(frame, aruco_dict, aruco_params, detector, use_new_api):
    """Return (corners, ids) for all detected markers in the frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if use_new_api:
        corners, ids, _ = detector.detectMarkers(gray)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(
            gray, aruco_dict, parameters=aruco_params
        )
    return corners, ids


def rotation_matrix_to_euler_z(rvec):
    """
    Convert rotation vector → rotation matrix → extract Z-axis rotation (yaw).
    This is the in-plane rotation of the marker as seen by the camera.
    Returns angle in degrees, normalised to [0, 360).
    """
    R, _ = cv2.Rodrigues(rvec)
    # Z-rotation (in-plane): atan2 of the top-left 2x2 sub-matrix
    angle_rad = np.arctan2(R[1, 0], R[0, 0])
    angle_deg = np.degrees(angle_rad) % 360
    return angle_deg


def angle_from_corners(corners):
    """
    Fallback: estimate marker rotation from corner geometry alone (no pose).
    Uses the vector from corner-0 to corner-1 (top-left → top-right edge).
    Returns angle in degrees, normalised to [0, 360).
    """
    c = corners[0]          # shape (1, 4, 2)
    top_left  = c[0][0]
    top_right = c[0][1]
    dx = top_right[0] - top_left[0]
    dy = top_right[1] - top_left[1]
    angle_deg = np.degrees(np.arctan2(dy, dx)) % 360
    return angle_deg


def classify_stage(angle_deg):
    """
    Map a continuous angle to a stage (0-3) or None if ambiguous.
    Uses shortest angular distance to each target angle.
    """
    best_stage = None
    best_dist  = float("inf")
    for stage, target in STAGE_ANGLES.items():
        dist = abs((angle_deg - target + 180) % 360 - 180)  # angular distance
        if dist < best_dist:
            best_dist  = dist
            best_stage = stage
    if best_dist <= TOLERANCE:
        return best_stage
    return None   # angle is between stages


def draw_overlay(frame, corners, ids, stage, angle_deg, stable):
    """Draw detection results on the frame."""
    cv2.aruco.drawDetectedMarkers(frame, corners, ids)

    color = STAGE_COLORS.get(stage, (128, 128, 128))

    # Big stage label
    if stage is not None:
        label = f"STAGE {stage}  ({STAGE_ANGLES[stage]}\xb0)"
    else:
        label = f"BETWEEN STAGES"

    cv2.putText(frame, label, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 3)

    # Raw angle
    cv2.putText(frame, f"Detected angle: {angle_deg:.1f}°",
                (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Stability indicator
    stab_text = "STABLE" if stable else "..."
    cv2.putText(frame, stab_text, (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (0, 255, 0) if stable else (0, 165, 255), 2)

    # Stage reference bar (bottom strip)
    bar_y = frame.shape[0] - 30
    cv2.rectangle(frame, (0, bar_y - 10), (frame.shape[1], frame.shape[0]),
                  (30, 30, 30), -1)
    for s, ang in STAGE_ANGLES.items():
        x = int(20 + s * (frame.shape[1] - 40) / 3)
        sc = STAGE_COLORS[s] if s == stage else (80, 80, 80)
        cv2.circle(frame, (x, bar_y + 5), 12, sc, -1)
        cv2.putText(frame, f"S{s}", (x - 10, bar_y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return frame


# ─────────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────────

def main():
    # ── Init ROS2 ──
    rclpy.init()
    node = ClimbStateNode()

    print("[INFO] Initialising camera …")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {CAMERA_INDEX}")
        return

    aruco_dict, aruco_params, detector, use_new_api = build_aruco_detector(
        ARUCO_DICT_TYPE
    )
    print(f"[INFO] Using {'new' if use_new_api else 'legacy'} ArUco API")
    print(f"[INFO] Watching marker ID={TARGET_MARKER_ID}")
    print("[INFO] Press 'q' to quit, 's' to print current stage to terminal\n")

    # Stability filter
    stage_history = []
    confirmed_stage = None
    last_confirmed  = None
    last_print_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame grab failed — retrying …")
            time.sleep(0.05)
            continue

        corners, ids = detect_markers(
            frame, aruco_dict, aruco_params, detector, use_new_api
        )

        angle_deg    = None
        raw_stage    = None
        marker_found = False

        if ids is not None:
            for i, marker_id in enumerate(ids.flatten()):
                if marker_id != TARGET_MARKER_ID:
                    continue

                marker_found = True

                # ── Angle estimation ──────────────────────────────
                if USE_CALIBRATION:
                    marker_size = 0.05  # 5 cm — adjust to your printed size
                    rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                        [corners[i]], marker_size,
                        CAMERA_MATRIX, DIST_COEFFS
                    )
                    angle_deg = rotation_matrix_to_euler_z(rvecs[0][0])
                else:
                    angle_deg = angle_from_corners([corners[i]])

                raw_stage = classify_stage(angle_deg)
                break   # only care about the first matching marker

        # ── Stability filter ──────────────────────────────────────
        if marker_found and raw_stage is not None:
            stage_history.append(raw_stage)
        else:
            stage_history.clear()

        if len(stage_history) > STABILITY_FRAMES:
            stage_history = stage_history[-STABILITY_FRAMES:]

        is_stable = (
            len(stage_history) == STABILITY_FRAMES
            and len(set(stage_history)) == 1
        )

        if is_stable:
            confirmed_stage = stage_history[-1]
        # (keep last confirmed_stage if marker not visible)

        # ── Terminal output on stage change ──────────────────────
        now = time.time()
        if confirmed_stage != last_confirmed and is_stable:
            print(
                f"[STAGE CHANGE]  {last_confirmed} → {confirmed_stage}"
                f"   ({STAGE_ANGLES.get(confirmed_stage, '?')}°)"
                f"   angle={angle_deg:.1f}°"
            )
            last_confirmed  = confirmed_stage
            last_print_time = now

        # ── Publish climb state to ROS2 ──────────────────────────
        if confirmed_stage is not None:
            node.publish_state(confirmed_stage)

        # ── Spin ROS2 once (non-blocking) ────────────────────────
        rclpy.spin_once(node, timeout_sec=0)

        # ── Draw overlay ─────────────────────────────────────────
        if marker_found and angle_deg is not None:
            draw_overlay(frame, corners, ids, raw_stage, angle_deg, is_stable)
        else:
            cv2.putText(frame, "NO MARKER DETECTED", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            if confirmed_stage is not None:
                cv2.putText(
                    frame,
                    f"Last known: STAGE {confirmed_stage}",
                    (20, 95), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (180, 180, 180), 2
                )

        cv2.imshow("ArUco Servo Stage Detector", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            print(
                f"[STATUS]  confirmed_stage={confirmed_stage}"
                f"  angle={angle_deg}°"
                f"  history={stage_history}"
            )

    cap.release()
    cv2.destroyAllWindows()
    node.destroy_node()
    rclpy.shutdown()
    print("[INFO] Done.")


if __name__ == "__main__":
    main()