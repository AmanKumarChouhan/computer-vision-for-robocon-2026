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
        self.YAW_TOL_align = 3.0

        # ---------- targets ----------
        self.target_x = 29.2
        self.target_y = 29.2
        self.target_yaw = 0.0

        # ---------- ALIGN ----------
        # self.align_mode = False
        self.align_target_angle = 0
        self.align_max_w = 25
        self.align_min_w = 8

        self.arena_mode = "GRID"   # "FREE" or "GRID"
        self.sub_mode = "IDLE"     # only used in GRID

        TARGET_FRONT = 0        # mm (reach step boundary)
        TARGET_SIDE  = 320      # mm (center)

        # ---------- sensor values (FROM TOPIC) ----------
        self.lock = threading.Lock()
        self.distances = [0.0, 0.0, 0.0, 0.0]
        self.yaw_phone = 0.0

        # ---------- subscriptions ----------
        self.create_subscription(String, '/target_pose', self.target_callback, 10)
        self.create_subscription(Int32, '/align_command', self.align_callback, 10)
        self.create_subscription(Float32MultiArray,'/sensor_values',self.sensor_callback,10)

        self.lidar_binary = [0, 0, 0, 0]

        self.create_subscription(
            Int32MultiArray,
            '/lidar_binary',
            self.binary_callback,
            10
        )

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
        if self.arena_mode != "GRID":
            return

        with self.lock:
            # ONLY trigger when idle
            if self.sub_mode == "IDLE":
                self.align_target_angle = msg.data
                self.sub_mode = "CENTRE"

    def binary_callback(self, msg):
        if len(msg.data) == 4:
            with self.lock:
                self.lidar_binary = msg.data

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
    

    # def get_binary_lidar(self, dist_front, dist_left, dist_back, dist_right, threshold=600):
    #     def to_binary(d):
    #         if d is None:
    #             return 0
    #         return 1 if d < threshold else 0

    #     return [
    #         to_binary(dist_front),  # FRONT
    #         to_binary(dist_left),   # LEFT
    #         to_binary(dist_back),   # BACK
    #         to_binary(dist_right)   # RIGHT
    #     ]
        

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

            # align_mode = self.align_mode
            align_target = self.align_target_angle


        # ================= GRID MODE =================
        if self.arena_mode == "GRID":

            if self.sub_mode == "CENTRE":

                # binary = self.get_binary_lidar(d_front, d_left, d_back, d_right)
                binary = self.lidar_binary
                front, left, back, right = binary
                blocked = sum(binary)

                if blocked >= 2:

                    y = d_front if front == 1 else d_back
                    x = d_right if right == 1 else d_left

                    bot_x = x / 10
                    bot_y = y / 10

                    target_x = 30
                    target_y = 27

                    ex = target_x - bot_x
                    ey = 2.5*(target_y - bot_y)

                    self.get_logger().info(f"[CENTRE] ex:{ex:.2f} ey:{ey:.2f}")

                    if abs(ex) < 5 and abs(ey) < 5:
                        self.sub_mode = "ALIGN"
                        self.get_logger().info("[GRID] CENTRE DONE → ALIGN")
                        return

                    vx = -0.5 * ex
                    vy = -0.5 * ey

                    vx = self.constrain(vx, -80, 80)
                    vy = self.constrain(vy, -80, 80)
                    vy = -vy

                    rpm = [
                        -vx + vy,
                        +vx + vy,
                        +vx - vy,
                        -vx - vy,
                    ]

                    self.publisher_.publish(Int32MultiArray(data=[int(v) for v in rpm]))
                    return
                else:
                    self.get_logger().warn("[CENTRE] Not enough walls")
                    return

          
            elif self.sub_mode == "ALIGN":    # align to next step (yaw)

                yaw_error = (align_target - yaw + 180) % 360

                w = -self.constrain(self.rotate_kp * yaw_error,
                                    -self.align_max_w, self.align_max_w)

                self.get_logger().info(
                    f"[GRID][ALIGN] Target:{align_target} Yaw:{yaw:.2f} Error:{yaw_error:.2f}"
                )

                if abs(yaw_error) <= self.YAW_TOL_align:
                    self.sub_mode = "MOVE"
                    self.get_logger().info("[GRID] ALIGN DONE → MOVE")
                    return

                rpm = [int(w)] * 4
                msg = Int32MultiArray()
                msg.data = rpm
                self.publisher_.publish(msg)
                return

            elif self.sub_mode == "MOVE":

                # binary = self.get_binary_lidar(d_front, d_left, d_back, d_right)
                binary = self.lidar_binary
                front, left, back, right = binary

                blocked = sum(binary)

                if blocked >= 2:

                    vx = 0
                    vy = 0

                    # -------- CASE 1: FRONT BLOCKED --------
                    if front == 1:
                        error = d_front - 5   # target = 5 mm

                        self.get_logger().info(f"[MOVE] FRONT | d:{d_front:.1f} err:{error:.1f}")

                        # stop condition
                        if abs(error) < 5:
                            self.sub_mode = "IDLE"
                            self.get_logger().info("[GRID] EDGE REACHED (FRONT)")
                            return

                        vx = -0.6 * error   # move forward

                    # -------- CASE 2: FRONT NOT BLOCKED → USE BACK --------
                    else:
                        error = d_back - 40   # target = 40 mm

                        self.get_logger().info(f"[MOVE] BACK | d:{d_back:.1f} err:{error:.1f}")

                        # stop condition
                        if abs(error) < 5:
                            self.sub_mode = "IDLE"
                            self.get_logger().info("[GRID] EDGE REACHED (BACK)")
                            return

                        vx = +0.6 * error   # move backward

                    # limit speed
                    vx = self.constrain(vx, -80, 80)
                    vx = -vx

                    # -------- OMNI DRIVE (Y-axis only) --------
                    rpm = [
                        -vx,
                        -vx,
                        +vx,
                        +vx,
                    ]

                    msg = Int32MultiArray()
                    msg.data = [int(v) for v in rpm]
                    self.publisher_.publish(msg)
                    return

        # ================= NORMAL CONTROL =================
        if self.arena_mode == "FREE":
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

            rpm = [int(v) for v in val]
            # rpm = [0,0,0,0]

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