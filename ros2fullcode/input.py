#!/usr/bin/env python3
# search_input.py — Orchestrator node for spearhead search.

# Sends coordinates one-by-one to the drive code via /target_pose,
# monitors /robot_diagnostics to know when the bot has arrived,
# and subscribes to /spear_detection to check for spearhead.

# If detected  → prints "REACHED AND DETECTED", stops.
# If not        → moves to the next coordinate after a timeout.
# ***

import re
import time
import math

import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Bool, Int32MultiArray, Float32MultiArray
# ─── CONFIGURATION ───────────────────────────────────────────
# Coordinate list: (x, y) in cm — edit these for your arena
# SEARCH_POINTS = [
#     (41.4, 51.5),
#     (41.4, 73),
#     (41.4, 92),
#     (41.4, 113),
#     (41.4, 133),
#     (61.4, 154),
#     (100.0, 92.0),
#     (100.0,30.0),
# ]
#30 72

SEARCH_POINTS = [
    # (120, 50),
    # (50, 52),
    (35, 68), 
    (50, 92),
    (50, 114),
    (50, 135),
    (80.0, 68.0),
    (80.0,24.0),
]

TARGET_YAW = 0.0          # yaw to send with every coordinate
POSITION_TOL = 2.0       # cm — how close is "reached"
DWELL_TIMEOUT = 0.0       # seconds to wait for detection at each point
STABLE_FRAMES = 2         # consecutive TRUE frames needed before declaring detection
# ─────────────────────────────────────────────────────────────


class SearchOrchestrator(Node):
    def __init__(self):
        super().__init__('search_orchestrator')

        # ── Publishers ──
        self.pose_pub = self.create_publisher(String, '/target_pose', 10)

        # ── Subscribers ──
        self.create_subscription(String, '/robot_diagnostics', self._diag_cb, 10)
        self.create_subscription(Bool, '/spear_detection', self._spear_cb, 10)
        self.climber_pub = self.create_publisher(
            Float32MultiArray,
            '/climber_target',
            10
        )
        self.servo_pub = self.create_publisher(
            Int32MultiArray,
            '/servo_cmd',
            10
        )
        # ── State ──
        self.search_points = list(SEARCH_POINTS)
        self.current_idx = 0

        # Detection tracking
        self.spear_detect_count = 0
        self.spear_detected = False

        # Position tracking (parsed from diagnostics)
        self.error_dist = float('inf')   # magnitude of position error
        self.reached_count=0
        self.post_climb_mode = False


        # Dwell (waiting-at-point) state
        self.dwelling = False
        self.dwell_start = None

        # Completion flags
        self.found = False
        self.all_done = False

        # ── Timer — runs at 10 Hz to drive the state machine ──
        self.timer = self.create_timer(0.1, self._tick)

        # Send first target
        self._publish_target()

        self.get_logger().info(
            f"Search orchestrator started — {len(self.search_points)} points to visit"
        )

    # ─── CALLBACKS ────────────────────────────────────────────
    def _sequence_timer_cb(self):

        # ----------------------------
        # CLIMBER STAGE
        # ----------------------------
        if self.sequence_state == "climber":
            if time.time() - self.last_climber_time < 1.7:
                return

            self.last_climber_time = time.time()

            self.climber_idx += 1

            if self.climber_idx < len(self.climber_sequence):
                a, b = self.climber_sequence[self.climber_idx]
                self.publish_climber(a, b)
                return

            # reached (1.68,1.65)
            self.sequence_state = "wait_after_final"
            self.wait_start = time.time()
            return

        # ----------------------------
        # 4 SECOND WAIT
        # ----------------------------
        if self.sequence_state == "wait_after_final":

            if time.time() - self.wait_start >=0.5:

                self.sequence_state = "servo"

                a, b = self.servo_sequence[0]
                self.publish_servo(a, b)

                self.servo_idx = 0
                self.last_servo_time = time.time()

            return

        # ----------------------------
        # SERVO STAGE
        # ----------------------------
        if self.sequence_state == "servo":

            if time.time() - self.last_servo_time < 1.5:
                return

            self.servo_idx += 1

            if self.servo_idx < len(self.servo_sequence):

                a, b = self.servo_sequence[self.servo_idx]
                self.publish_servo(a, b)

                self.last_servo_time = time.time()
                return

            # finished everything
            self.publish_climber(-0.1, -0.1)
            self.sequence_running = False
            self.found=False

            self.current_idx = 4     # first post-climb point
            self.post_climb_mode = True
            self.dwelling = False
            self.dwell_start = None

            self.sequence_timer.cancel()

            self._publish_target()

            self.get_logger().info(
                "Climber + Servo sequence completed."
            )
    def _diag_cb(self, msg: String):
        """Parse Err:(ex,ey) from the drive code's diagnostics string."""
        m = re.search(r'Err:\(([-\d.]+),([-\d.]+)\)', msg.data)
        if m:
            ex = float(m.group(1))
            ey = float(m.group(2))
            self.error_dist = math.hypot(ex, ey)

    def _spear_cb(self, msg: Bool):
        """Track consecutive TRUE frames from YOLO spearhead detection."""
        if msg.data:
            self.spear_detect_count += 1
        else:
            self.spear_detect_count = 0

        self.spear_detected = self.spear_detect_count >= STABLE_FRAMES

    # ─── HELPERS ──────────────────────────────────────────────
    def publish_climber(self, a, b):
        msg = Float32MultiArray()
        msg.data = [float(a), float(b)]
        self.climber_pub.publish(msg)
        self.get_logger().info(f"Published climber target: [{a}, {b}]")
    def publish_servo(self, a, b):
        msg = Int32MultiArray()
        msg.data = [int(a), int(b)]
        self.servo_pub.publish(msg)
        self.get_logger().info(f"Published servo cmd: [{a}, {b}]")
    # def run_climber_sequence(self):
    #     sequence = [
    #         (0.6, 0.5),
    #         (1.1, 1.0),
    #         (1.6, 1.5),
    #         (1.68, 1.65)
    #     ]

    #     for a, b in sequence:
    #         self.publish_climber(a, b)
    #         time.sleep(3)

    #     # stay at final position for 8 seconds
    #     time.sleep(8)

    #     self.publish_climber(0.0, 0.0)
    def run_climber_sequence(self):
        if getattr(self, "sequence_running", False):
            return

        self.sequence_running = True
        # climber sequence
        self.climber_sequence = [
            # (0.6, 0.5),
            # (1.1, 1.0),
            # (1.6, 1.5),
            (0.0,0.0),
            (1.18, 1.2)
        ]

        # servo sequenceservo
        self.servo_sequence = [
            # (135,0),
            (20, 40),
            (100, 40),
            (100, 118)
        ]

        self.climber_idx = 0
        self.servo_idx = 0

        self.sequence_state = "climber"
        self.last_climber_time = time.time()

        # publish first climber point immediately
        a, b = self.climber_sequence[0]
        self.publish_climber(a, b)

        self.sequence_timer = self.create_timer(
            0.1,
            self._sequence_timer_cb
        )
        

    def _publish_target(self):
        """Publish the current search point to /target_pose."""
        self.reached_count=0
        x, y = self.search_points[self.current_idx]
        msg = String()
        yaw=TARGET_YAW
        if self.current_idx==5:
            yaw=180
        msg.data = f"{x} {y} {yaw}"
        self.pose_pub.publish(msg)
        self.get_logger().info(
            f"[{self.current_idx + 1}/{len(self.search_points)}] "
            f"Sent target → ({x}, {y}, yaw={yaw})"
        )
        self.spear_detected=True

    def _advance(self):
        """Move to the next search point, or declare search complete."""
        self.current_idx += 1
        self.dwelling = False
        self.dwell_start = None
        # Reset detection counter so stale TRUE frames don't carry over
        self.spear_detect_count = 0
        self.spear_detected = False

        if self.current_idx >= len(self.search_points):
            self.all_done = True
            self.get_logger().info("═══ SEARCH COMPLETE — NO DETECTION AT ANY POINT ═══")
            return

        self._publish_target()

    # ─── STATE MACHINE (10 Hz) ────────────────────────────────

    def _tick(self):
        # Already done — nothing to do
        if self.found or self.all_done:
            return
        
        #relaxed tolerance
        tol = 5.0 if self.current_idx in [4, 5] else POSITION_TOL

        if self.error_dist < tol:
            self.reached_count += 1
        else:
            self.reached_count = 0
        # if self.error_dist < POSITION_TOL:
        #     self.reached_count += 1
        # else:
        #     self.reached_count = 0

        reached = self.reached_count >= 10

        # reached = self.error_dist < POSITION_TOL

        # ── STILL NAVIGATING ──
        if not reached:
            # If we were dwelling but got bumped away, leave dwell state
            if self.dwelling:
                self.dwelling = False
                self.dwell_start = None
            return

        # ── REACHED TARGET ──

        # Enter dwell if first time reaching this point
        if not self.dwelling:
            self.dwelling = True
            self.dwell_start = time.time()
            x, y = self.search_points[self.current_idx]
            self.get_logger().info(
                f"Reached point {self.current_idx + 1}: ({x}, {y}) "
                f"— waiting for spear detection..."
            )

        # Check detection
        if self.spear_detected and not self.post_climb_mode:
            x, y = self.search_points[self.current_idx]
            self.found = True
            self.get_logger().info(
                f"══════════════════════════════════════════════"
            )
            self.get_logger().info(
                f"  REACHED AND DETECTED at point {self.current_idx + 1}: ({x}, {y})"
            )
            self.get_logger().info(
                f"══════════════════════════════════════════════"
            )
            print("\n*** REACHED AND DETECTED ***\n")

            self.get_logger().info("Starting climber sequence...")

            self.run_climber_sequence()


            return

        # Check dwell timeout
        elapsed = time.time() - self.dwell_start
        if elapsed >= DWELL_TIMEOUT:
            x, y = self.search_points[self.current_idx]
            self.get_logger().info(
                f"No detection at point {self.current_idx + 1}: ({x}, {y}) "
                f"after {DWELL_TIMEOUT}s — moving on"
            )
            self._advance()


def main(args=None):
    rclpy.init(args=args)
    node = SearchOrchestrator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Ctrl+C — shutting down search orchestrator")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()