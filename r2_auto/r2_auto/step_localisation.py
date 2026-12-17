#!/usr/bin/env python3

# ---------------- IMPORTS ----------------
import math
import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray, String, Float32, Int32, Float32MultiArray


OFFSET = 292.5


class DiagnosticsPublisher:
    def __init__(self, node: Node):
        self._pub = node.create_publisher(String, '/robot_diagnostics', 10)

    def publish(self, bot_x, bot_y, ex, ey, tvx, tvy, w, rpm, yaw):
        msg = String()
        msg.data = (
            f"Pose:({bot_x:.1f},{bot_y:.1f}) "
            f"Err:({ex:.1f},{ey:.1f}) "
            f"V:({tvx:.1f},{tvy:.1f},{w:.1f}) "
            f"RPM:{rpm} Yaw:{yaw:.1f}"
        )
        self._pub.publish(msg)


class RobotNode(Node):

    def __init__(self):
        super().__init__('robot_node')

        # ---------- publishers ----------
        self.publisher_ = self.create_publisher(Int32MultiArray, '/rpm_sp', 10)
        self.direction_pub = self.create_publisher(Float32, '/direction', 10)

        self.diagnostics = DiagnosticsPublisher(self)

        # ---------- control ----------
        self.rotate_kp = 2.0
        self.speed_kpx = 1.0
        self.speed_kpy = 2.5

        self.max_speed = 128
        self.max_rpm = 150
        self.YAW_TOL = 1.0
        self.YAW_TOL_align = 5.0

        # ---------- targets ----------
        self.target_x = 29.2
        self.target_y = 29.2
        self.target_yaw = 0.0

        # ---------- ALIGN ----------
        self.align_mode = False
        self.align_target_angle = 0
        self.align_max_w = 25
        self.align_min_w = 8

        # ---------- sensor values (FROM TOPIC) ----------
        self.lock = threading.Lock()
        self.distances = [0.0, 0.0, 0.0, 0.0]
        self.yaw_phone = 0.0

        # ---------- subscriptions ----------
        self.create_subscription(String, '/target_pose', self.target_callback, 10)
        self.create_subscription(Int32, '/align_command', self.align_callback, 10)
        self.create_subscription(Float32MultiArray,'/sensor_values',self.sensor_callback,10)

        # ---------- timer ----------
        self.create_timer(0.02, self.main_loop)
        self.get_logger().info("RobotNode (SUBSCRIBER MODE) STARTED")

    # -------- SENSOR CALLBACK --------
    def sensor_callback(self, msg):
        try:
            with self.lock:
                self.distances = msg.data[:4]
                self.yaw_phone = msg.data[4]
        except:
            pass

    # -------- callbacks --------
    def target_callback(self, msg):
        parts = msg.data.split()
        if len(parts) == 3:
            with self.lock:
                self.target_x = float(parts[0])
                self.target_y = float(parts[1])
                self.target_yaw = float(parts[2])

            self.get_logger().info(
                f"NEW TARGET → X:{self.target_x} Y:{self.target_y} Yaw:{self.target_yaw}"
        )

    def align_callback(self, msg):
        with self.lock:
            self.align_target_angle = msg.data
            self.align_mode = True
            # print("enter align mode")

    # -------- helpers --------
    def constrain(self, v, mn, mx):
        return max(mn, min(mx, v))

    def compute_pose(self, d_front, d_back, d_left, d_right, yaw):
        d_front += OFFSET
        d_back += OFFSET
        d_left += OFFSET
        d_right += OFFSET

        if yaw < 45 or yaw >= 315:
            return d_right, d_back
        elif yaw < 135:
            return d_back, d_left
        elif yaw < 225:
            return d_left, d_front
        else:
            return d_front, d_right

    # -------- MAIN LOOP --------
    def main_loop(self):

        with self.lock:
            # in mm (from lidar)
            d_front = self.distances[0]
            d_right = self.distances[1]
            d_back  = self.distances[2]
            d_left  = self.distances[3]

            yaw     = self.yaw_phone

            target_x = self.target_x
            target_y = self.target_y
            target_yaw = self.target_yaw

            align_mode = self.align_mode
            align_target = self.align_target_angle

        # ================= ALIGN MODE =================
        if align_mode:
            yaw_error = (align_target - yaw + 180) % 360      # [-180 = -180,180]

            w = -self.constrain(self.rotate_kp * yaw_error, -self.align_max_w, self.align_max_w)

            # if abs(w) < self.align_min_w and abs(yaw_error) > self.YAW_TOL:
            #     w = self.align_min_w if w > 0 else -self.align_min_w

            if abs(yaw_error) <= self.YAW_TOL_align:
                self.align_mode = False
                self.get_logger().info("ALIGN DONE")
                return

            rpm = [int(w), int(w), int(w), int(w)]
            msg = Int32MultiArray()
            msg.data = rpm
            self.publisher_.publish(msg)

            return

        # ================= NORMAL CONTROL =================
        X, Y = self.compute_pose(d_front, d_back, d_left, d_right, yaw)
        # in cm
        bot_x = X / 10
        bot_y = Y / 10

        ex = target_x - bot_x
        ey = target_y - bot_y

        theta = math.radians(yaw)
        vx = -(math.cos(theta) * ex - math.sin(theta) * ey)
        vy = -(math.sin(theta) * ex + math.cos(theta) * ey)

        tvx = self.constrain(vx * self.speed_kpx, -self.max_speed, self.max_speed)
        tvy = self.constrain(vy * self.speed_kpy, -self.max_speed, self.max_speed)

        yaw_error = (target_yaw - yaw + 180) % 360 - 180
        w = self.constrain(self.rotate_kp * yaw_error, -60, 60)

        val = [
            -tvx + tvy + w,
            +tvx + tvy + w,
            +tvx - tvy + w,
            -tvx - tvy + w,
        ]

        peak = max(abs(v) for v in val)

        if peak > self.max_speed:
            val = [(v / peak) * self.max_speed for v in val]

        # rpm = [int(v) for v in val]
        rpm = [0,0,0,0]

        msg = Int32MultiArray()
        msg.data = rpm
        self.publisher_.publish(msg)

        # ros2 topic echo /direction
        direction_msg = Float32()
        direction_msg.data = yaw
        self.direction_pub.publish(direction_msg)

        # self.get_logger().info(f"Yaw:{yaw:.2f} RPM:{rpm}")
        self.get_logger().info(
            f"Pose:({bot_x:.1f},{bot_y:.1f}) "
            f"Err:({ex:.1f},{ey:.1f}) "
            f"V:({tvx:.1f},{tvy:.1f},{w:.1f}) "
            f"RPM:{rpm} Yaw:{yaw}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = RobotNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()