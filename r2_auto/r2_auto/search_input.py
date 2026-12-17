#!/usr/bin/env python3
"""
search_input.py — Orchestrator node for spearhead search.

Sends coordinates one-by-one to the drive code via /target_pose,
monitors /robot_diagnostics to know when the bot has arrived,
and subscribes to /spear_detection to check for spearhead.

If detected  → prints "REACHED AND DETECTED", stops.
If not        → moves to the next coordinate after a timeout.
"""

import re
import time
import math

import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Bool

# ─── CONFIGURATION ───────────────────────────────────────────
# Coordinate list: (x, y) in cm — edit these for your arena
SEARCH_POINTS = [
    (40, 50),
    (40, 70),
    (40, 90),
    (40, 110),
    (40, 130),
    (40, 250),
]

TARGET_YAW = 0.0          # yaw to send with every coordinate
POSITION_TOL = 3.0        # cm — how close is "reached"
DWELL_TIMEOUT = 3.0       # seconds to wait for detection at each point
STABLE_FRAMES = 5         # consecutive TRUE frames needed before declaring detection
# ─────────────────────────────────────────────────────────────


class SearchOrchestrator(Node):
    def __init__(self):
        super().__init__('search_orchestrator')

        # ── Publishers ──
        self.pose_pub = self.create_publisher(String, '/target_pose', 10)

        # ── Subscribers ──
        self.create_subscription(String, '/robot_diagnostics', self._diag_cb, 10)
        self.create_subscription(Bool, '/spear_detection', self._spear_cb, 10)

        # ── State ──
        self.search_points = list(SEARCH_POINTS)
        self.current_idx = 0

        # Detection tracking
        self.spear_detect_count = 0
        self.spear_detected = False

        # Position tracking (parsed from diagnostics)
        self.error_dist = float('inf')   # magnitude of position error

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

    def _publish_target(self):
        """Publish the current search point to /target_pose."""
        x, y = self.search_points[self.current_idx]
        msg = String()
        msg.data = f"{x} {y} {TARGET_YAW}"
        self.pose_pub.publish(msg)
        self.get_logger().info(
            f"[{self.current_idx + 1}/{len(self.search_points)}] "
            f"Sent target → ({x}, {y}, yaw={TARGET_YAW})"
        )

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

        reached = self.error_dist < POSITION_TOL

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
        if self.spear_detected:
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
