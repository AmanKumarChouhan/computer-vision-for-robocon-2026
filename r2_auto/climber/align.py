#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

from std_msgs.msg import Float32MultiArray, String

import math


class AlignController(Node):

    def __init__(self):
        super().__init__('align_controller')

        # =========================
        # TARGETS
        # =========================
        # index 1 lidar target
        self.target_x = [2840.0,290.0,30.0,330.0]
        self.current=0
        self.prev_climb_state = ""
        self.align_allowed = True
        # index 2 lidar target
        self.target_y = [30.0,290.0,290.0,290.0]

        # desired yaw
        self.target_yaw = 0.0

        # =========================
        # PID / CONTROL GAINS
        # =========================
        self.kp_x = 0.26
        self.kp_y = 0.27
        self.kp_yaw = 5

        # =========================
        # THRESHOLDS
        # =========================
        self.xy_tolerance = [50.0,20.0,15.0,80.0]
        self.yaw_tolerance = 2.0
        # =========================
        # STABILITY TIMER
        # =========================
        self.align_start_time = None
        self.required_stable_time = 0.5   # seconds
        # =========================
        # STATE
        # =========================
        self.current_sensor = [0.0] * 5
        self.current_climb_state = ""

        self.alignment_done = False

        # =========================
        # SUBSCRIBERS
        # =========================
        self.sensor_sub = self.create_subscription(
            Float32MultiArray,
            '/sensor_values',
            self.sensor_callback,
            10
        )

        self.climb_sub = self.create_subscription(
            String,
            '/climb_state',
            self.climb_callback,
            10
        )

        # =========================
        # PUBLISHERS
        # =========================
        self.rpm_pub = self.create_publisher(
            Float32MultiArray,
            '/rpm_sp',
            10
        )

        self.state_pub = self.create_publisher(
            String,
            '/climb_state',
            10
        )

        # =========================
        # TIMER
        # =========================
        self.timer = self.create_timer(0.05, self.control_loop)

        self.get_logger().info("Align controller started")

    # ==========================================================
    # CALLBACKS
    # ==========================================================

    def sensor_callback(self, msg):
        self.current_sensor = msg.data

    def climb_callback(self, msg):

        self.current_climb_state = msg.data

        # reset permission only after idle
        if msg.data == "idle":
            self.align_allowed = True

        # only first align after idle is accepted
        elif msg.data == "align" and self.align_allowed:
            if self.alignment_done:
                self.current += 1
            self.alignment_done = False
            self.align_start_time = None

            self.align_allowed = False

    # ==========================================================
    # CONTROL LOOP
    # ==========================================================

    def control_loop(self):

        # only run during align state
        if self.current_climb_state != "align":
            return

        if len(self.current_sensor) < 5:
            return

        # sensor mapping
        current_x = self.current_sensor[0]
        current_y = self.current_sensor[1]
        current_yaw = self.current_sensor[4]

        # ======================================================
        # ERRORS
        # ======================================================
ros2 topic pub -r 10 /arm_angles std_msgs/msg/Int32MultiArray "{data: [-40,0,60,110]}"

        # +ve x should reduce distance
        # therefore error = current - target
        error_x = current_x - self.target_x[self.current]

        # +ve y should reduce distance
        error_y = current_y - self.target_y[self.current]

        # yaw correction
        yaw_error = self.angle_diff(
            self.target_yaw,
            current_yaw
        )

        # ======================================================
        # CONTROL OUTPUTS
        # ======================================================
        if(self.current==2):
            self.kp_x=0.15
        vx = self.kp_x * error_x
        vy = self.kp_y * error_y
        w = -self.kp_yaw * yaw_error
    
        # limit outputs
        if self.current==0:
            vx = self.clamp(vx, -30.0, 30.0)
            vy = self.clamp(vy, -50.0, 50.0)
            w = self.clamp(w, -30.0, 30.0)
        elif self.current ==1:
            vx = self.clamp(vx, -20.0, 20.0)
            vy = self.clamp(vy, -20.0, 20.0)
            w = self.clamp(w, -30.0, 30.0)
        else:
            vx = self.clamp(vx, -50.0, 50.0)
            vy = self.clamp(vy, -20.0, 20.0)
            w = self.clamp(w, -30.0, 30.0)

        # ======================================================
        # CHECK ALIGNMENT COMPLETE
        # ======================================================

        aligned_xy = (
            abs(error_x) < self.xy_tolerance[self.current] and
            abs(error_y) < self.xy_tolerance[self.current]
        )

        aligned_yaw = abs(yaw_error) < self.yaw_tolerance

        # if aligned_xy and aligned_yaw:

        #     stop_msg = Float32MultiArray()
        #     stop_msg.data = [0.0, 0.0, 0.0, 0.0]
        #     self.rpm_pub.publish(stop_msg)

        #     if not self.alignment_done:

        #         idle_msg = String()
        #         idle_msg.data = "idle"

        #         self.state_pub.publish(idle_msg)

        #         self.alignment_done = True

        #         self.get_logger().info("Alignment complete -> published idle")

        #     return
        # ======================================================
        # STABLE ALIGNMENT CHECK
        # ======================================================

        current_time = self.get_clock().now().nanoseconds / 1e9

        if aligned_xy and aligned_yaw:

            # start timer when first entering tolerance
            if self.align_start_time is None:
                self.align_start_time = current_time

            stable_duration = current_time - self.align_start_time

            # must remain stable continuously
            if stable_duration >= self.required_stable_time:

                stop_msg = Float32MultiArray()
                stop_msg.data = [0.0, 0.0, 0.0, 0.0]
                self.rpm_pub.publish(stop_msg)

                if not self.alignment_done:

                    idle_msg = String()
                    idle_msg.data = "idle"

                    self.state_pub.publish(idle_msg)

                    self.alignment_done = True
                    self.align_start_time = None
                    self.get_logger().info(
                        "Alignment stable -> published idle"
                    )

                return

        else:
            # left tolerance region
            self.align_start_time = None

        # ======================================================
        # PUBLISH RPM_SP
        # format: [x, y, w, another_value]
        # ======================================================

        rpm_msg = Float32MultiArray()
        rpm_msg.data = [
            float(vx),
            float(vy),
            float(w),
            0.0
        ]

        self.rpm_pub.publish(rpm_msg)

        self.get_logger().info(
            f"X:{current_x:.1f} "
            f"Y:{current_y:.1f} "
            f"Yaw:{current_yaw:.1f} | "
            f"vx:{vx:.1f} "
            f"vy:{vy:.1f} "
            f"w:{w:.1f}"
        )

    # ==========================================================
    # HELPERS
    # ==========================================================

    def clamp(self, value, min_val, max_val):
        return max(min(value, max_val), min_val)

    def angle_diff(self, target, current):
        diff = target - current

        while diff > 180:
            diff -= 360

        while diff < -180:
            diff += 360

        return diff


def main(args=None):

    rclpy.init(args=args)

    node = AlignController()

    rclpy.spin(node)

    node.destroy_node()

    rclpy.shutdown()


if __name__ == '__main__':
    main()