#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

from std_msgs.msg import Float32, String
import time


class ClimbSequenceController(Node):

    def __init__(self):
        super().__init__('climb_sequence_controller')

        # ─────────────────────────────────────────────
        # Publishers
        # ─────────────────────────────────────────────
        self.target_yaw_pub = self.create_publisher(
            Float32,
            '/target_yaw',
            10
        )

        self.climb_state_pub = self.create_publisher(
            String,
            '/climb_state',
            10
        )

        # ─────────────────────────────────────────────
        # Subscribers
        # ─────────────────────────────────────────────
        self.create_subscription(
            Float32,
            '/yaw',
            self.yaw_callback,
            10
        )

        self.create_subscription(
            String,
            '/climb_state',
            self.climb_state_callback,
            10
        )

        # ─────────────────────────────────────────────
        # Variables
        # ─────────────────────────────────────────────
        self.current_yaw = 0.0
        self.current_climb_state = "idle"

        self.yaw_tolerance = 2.0

        # Sequence:
        # (target_yaw, climb_state_to_fdelpublish)
        self.sequence = [
            (0.0,"idle"),
            # (0.0, "up"),
            # (0.0, "up"),

            # (0.0, "align"),
            # (0.0, "up"),
            (0.0, "align"),
            (0.0, "align"),
            (0.0, "pick"),
            (0.0, "align"),
            # (0.0, "up"),
            # (0.0, "up"),
            # (90.0, "down"),
            # (180.0, "down"),
            # (180.0, "down"),

            
        ]

        self.current_step = 0

        self.waiting_for_alignment = False
        self.waiting_for_idle = False

        self.target_yaw = 0.0
        self.target_state = ""

        # Start first step
        self.start_next_step()

        # Main loop timer
        self.create_timer(0.05, self.tick)

        self.get_logger().info("Climb Sequence Controller Started")

    # ─────────────────────────────────────────────
    # Callbacks
    # ─────────────────────────────────────────────
    def yaw_callback(self, msg):
        self.current_yaw = msg.data

    def climb_state_callback(self, msg):
        self.current_climb_state = msg.data

    # ─────────────────────────────────────────────
    # Helper Functions
    # ─────────────────────────────────────────────
    def angle_error(self, target, current):

        error = target - current

        while error > 180:
            error -= 360

        while error < -180:
            error += 360

        return error

    def publish_target_yaw(self, yaw):

        msg = Float32()
        msg.data = float(yaw)

        self.target_yaw_pub.publish(msg)

        self.get_logger().info(f"Published target_yaw = {yaw}")

    def publish_climb_state(self, state):

        msg = String()
        msg.data = state

        self.climb_state_pub.publish(msg)

        self.get_logger().info(f"Published climb_state = {state}")

    # ─────────────────────────────────────────────
    # Sequence Control
    # ─────────────────────────────────────────────
    def start_next_step(self):

        if self.current_step >= len(self.sequence):

            self.get_logger().info("Sequence Complete")
            return

        self.target_yaw, self.target_state = self.sequence[self.current_step]

        # Step 1 → publish yaw
        self.publish_target_yaw(self.target_yaw)

        # Now wait for alignment
        self.waiting_for_alignment = True
        self.waiting_for_idle = False

    # ─────────────────────────────────────────────
    # Main Logic
    # ─────────────────────────────────────────────
    def tick(self):
        if hasattr(self, "repeat_until"):
            if time.time() < self.repeat_until:
                self.publish_climb_state(self.target_state)
            else:
                del self.repeat_until
        # No more steps
        if self.current_step >= len(self.sequence):
            return

        # ─────────────────────────────────────
        # Wait for yaw alignment
        # ─────────────────────────────────────
        if self.waiting_for_alignment:

            error = abs(
                self.angle_error(
                    self.target_yaw,
                    self.current_yaw
                )
            )

            if error < self.yaw_tolerance:

                self.get_logger().info(
                    f"Yaw aligned (error={error:.2f})"
                )

                # Step 2 → publish climb state
                self.publish_climb_state(self.target_state)
                self.repeat_until = time.time() + 3.5  # 300 ms

                self.waiting_for_alignment = False
                self.waiting_for_idle = True

        # ─────────────────────────────────────
        # Wait for climb completion
        # ─────────────────────────────────────
        elif self.waiting_for_idle:

            if self.current_climb_state == "idle":

                self.get_logger().info(
                    f"Step {self.current_step} complete"
                )

                self.current_step += 1

                time.sleep(1.0)

                self.start_next_step()


def main(args=None):

    rclpy.init(args=args)

    node = ClimbSequenceController()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()