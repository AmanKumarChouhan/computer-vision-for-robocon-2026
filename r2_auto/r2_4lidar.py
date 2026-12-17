#!/usr/bin/env python3

# ---------------- IMPORTS ----------------
from YDLIDAR_SDM15_python.SDM15 import SDM15, BaudRate
import math
import time
import threading
import socket
import re

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray


# ---------------- ARENA DIMENSIONS (mm) ----------------
W = 6000
H = 12000
OFFSET = 292.5  # half of 585mm robot width



#  MAIN NODE
class RobotNode(Node):

    def __init__(self):
        super().__init__('robot_node')

        # ---------- publisher ----------
        self.publisher_ = self.create_publisher(Int32MultiArray, '/rpm_sp', 10)

        # ---------- control gains ----------
        self.rotate_kp = 1.5    # tune
        self.speed_kp  = 0.5

        self.Kp_vx = 1.5;  self.Ki_vx = 0.0;  self.Kd_vx = 0.0
        self.Kp_vy = 1.5;  self.Ki_vy = 0.0;  self.Kd_vy = 0.0
        self.Kp_z  = 1.5;  self.Ki_z  = 0.0;  self.Kd_z  = 0.0

        self.max_speed = 128
        self.max_rpm   = 150
        self.YAW_TOL   = 2.0

        # ---------- target pose (set via terminal thread) ----------
        self.target_x   = 0.0
        self.target_y   = 0.0
        self.target_yaw = 0.0

        # ---------- velocity setpoints (written by main loop, read by PID) ----------
        self.target_vx = 0.0
        self.target_vy = 0.0
        self.target_w  = 0.0

        # ---------- estimated velocity (integrated in PID thread) ----------
        self.vx = 0.0
        self.vy = 0.0

        # ---------- phone sensor values ----------
        self.phone_ax = 0.0
        self.phone_ay = 0.0
        self.gyro_z   = 0.0
        self.yaw_phone = 0.0

        # ---------- wheel outputs ----------
        self.rpm_sp = [0.0, 0.0, 0.0, 0.0]

        # ---------- PID state ----------
        self.lastError_vx = 0.0;  self.eInt_vx = 0.0
        self.lastError_vy = 0.0;  self.eInt_vy = 0.0
        self.lastError_z  = 0.0;  self.eInt_z  = 0.0

        # ---------- thread lock ----------
        self.lock = threading.Lock()

        # ---------- LiDARs (uncomment when hardware is ready) ----------
        self.lidars = [0, 0, 0, 0]
        # self.lidars = [
        #     SDM15("/dev/ttyUSB0", BaudRate.BAUD_460800),
        #     SDM15("/dev/ttyUSB1", BaudRate.BAUD_460800),
        #     SDM15("/dev/ttyUSB2", BaudRate.BAUD_460800),
        #     SDM15("/dev/ttyUSB3", BaudRate.BAUD_460800),
        # ]
        # for i, lidar in enumerate(self.lidars):
        #     try:
        #         lidar.obtain_version_info()
        #         lidar.lidar_self_test()
        #         lidar.start_scan()
        #         self.get_logger().info(f"LiDAR {i+1} started")
        #     except Exception as e:
        #         self.get_logger().warn(f"LiDAR {i+1} failed: {e}")

        # ---------- background threads ----------
        self._start_thread(self._phone_udp_loop,    "PhoneUDP")
        self._start_thread(self._velocity_pid_loop,  "VelocityPID")
        self._start_thread(self._terminal_input_loop,"TerminalInput")

        # ---------- main control timer (50 Hz) ----------
        self.main_timer = self.create_timer(0.02, self._main_loop_callback)

        self.get_logger().info("RobotNode started ✓")


    def _start_thread(self, target, name):
        t = threading.Thread(target=target, name=name, daemon=True)
        t.start()

    @staticmethod
    def _map_val(x, in_min, in_max, out_min, out_max):
        return (x - in_min) * (out_max - out_min) / (in_max - in_min) + out_min

    @staticmethod
    def _constrain(v, mn, mx):
        return max(mn, min(mx, v))

    @staticmethod
    def _snap_yaw(yaw):
        return round(yaw / 90) * 90 % 360

    #  POSE ESTIMATION
    def _compute_pose(self, d_front, d_back, d_left, d_right, yaw):
        d_front += OFFSET
        d_back  += OFFSET
        d_left  += OFFSET
        d_right += OFFSET

        if yaw < 45 or yaw >= 315:      # facing forward
            x = d_left
            y = d_back
        elif yaw < 135:                  # facing left
            x = d_front
            y = d_left
        elif yaw < 225:                  # facing back
            x = d_right
            y = d_front
        else:                            # facing right
            x = d_back
            y = d_right

        return x, y


    #  THREAD 1 — PHONE UDP SENSOR LISTENER
    def _phone_udp_loop(self):
        UDP_IP   = "0.0.0.0"
        UDP_PORT = 5005

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((UDP_IP, UDP_PORT))

        self.get_logger().info(f"Phone UDP listener started on port {UDP_PORT}")

        last_time = time.time()

        while True:
            try:
                data, _ = sock.recvfrom(1024)
                line = data.decode(errors="ignore").strip()

                if "LINACCEL" in line.upper():
                    x = re.search(r'[xX]=([-\d.]+)', line)
                    y = re.search(r'[yY]=([-\d.]+)', line)
                    if x and y:
                        with self.lock:
                            self.phone_ax = float(x.group(1))
                            self.phone_ay = float(y.group(1))

                elif "GYRO" in line.upper():
                    match = re.search(r'GYRO.*Z=([-\d.]+)', line)
                    if match:
                        gz = float(match.group(1))   # rad/s

                        now = time.time()
                        dt  = now - last_time
                        last_time = now

                        with self.lock:
                            self.gyro_z    = gz
                            self.yaw_phone = (self.yaw_phone + gz * dt * 57.2958) % 360

                        self.get_logger().debug(f"Yaw: {self.yaw_phone:.2f}")

            except Exception as e:
                self.get_logger().warn(f"Phone UDP error: {e}")


    #  THREAD 2 — VELOCITY PID
    def _velocity_pid_loop(self):
        last_time = time.time()

        while True:
            now = time.time()
            dt  = max(now - last_time, 1e-6)   # guard against zero dt
            last_time = now

            with self.lock:
                ax = self.phone_ax
                ay = self.phone_ay
                gz = self.gyro_z

                tvx = self.target_vx
                tvy = self.target_vy
                tw  = self.target_w

            # integrate acceleration → velocity (with decay to fight drift)
            vx = self.vx + ax * dt * 100
            vy = self.vy + ay * dt * 100
            vx *= 0.95
            vy *= 0.95

            with self.lock:
                self.vx = vx
                self.vy = vy

            # --- PID vx ---
            err_vx = tvx - vx
            self.eInt_vx += err_vx * dt
            der_vx = (err_vx - self.lastError_vx) / dt
            pid_vx = self.Kp_vx * err_vx + self.Ki_vx * self.eInt_vx + self.Kd_vx * der_vx
            self.lastError_vx = err_vx

            # --- PID vy ---
            err_vy = tvy - vy
            self.eInt_vy += err_vy * dt
            der_vy = (err_vy - self.lastError_vy) / dt
            pid_vy = self.Kp_vy * err_vy + self.Ki_vy * self.eInt_vy + self.Kd_vy * der_vy
            self.lastError_vy = err_vy

            # --- PID yaw rate ---
            err_z = tw - gz
            self.eInt_z += err_z * dt
            der_z = (err_z - self.lastError_z) / dt
            pid_z = self.Kp_z * err_z + self.Ki_z * self.eInt_z + self.Kd_z * der_z
            self.lastError_z = err_z

            val = [
                -pid_vx + pid_vy + pid_z,
                +pid_vx + pid_vy + pid_z,
                +pid_vx - pid_vy + pid_z,
                -pid_vx - pid_vy + pid_z,
            ]

            with self.lock:
                self.rpm_sp = [
                    self._map_val(v, -300, 300, -self.max_rpm, self.max_rpm)
                    for v in val
                ]

            time.sleep(0.01)   # ~100 Hz


    #  THREAD 3 — TERMINAL INPUT
    def _terminal_input_loop(self):
        while True:
            try:
                user_input = input("Enter target pose (x y yaw): ")
                parts = user_input.strip().split()

                if len(parts) == 3:
                    with self.lock:
                        self.target_x   = float(parts[0])
                        self.target_y   = float(parts[1])
                        self.target_yaw = float(parts[2])
                    print(f"New target → X:{self.target_x}  Y:{self.target_y}  Yaw:{self.target_yaw}")
                else:
                    print("Format: x y yaw  (example: 300 150 90)")

            except Exception as e:
                print(f"Input error: {e}")


    #  TIMER CALLBACK — MAIN CONTROL LOOP (50 Hz)

    def _main_loop_callback(self):

        # --- read LiDARs ---
        distances = []
        for lidar in self.lidars:
            try:
                d, _, _ = lidar.get_distance()
                distances.append(d)
            except Exception:
                distances.append(0)

        if len(distances) < 4:
            return

        d_front, d_back, d_left, d_right = distances

        # --- get yaw ---
        with self.lock:
            yaw_raw    = self.yaw_phone
            target_x   = self.target_x
            target_y   = self.target_y
            target_yaw = self.target_yaw

        yaw = yaw_raw if yaw_raw <= 180 else yaw_raw - 360

        # --- snap & align ---
        aligned_yaw      = self._snap_yaw(yaw)
        yaw_error_align  = (aligned_yaw - yaw + 180) % 360 - 180

        if abs(yaw_error_align) > 10:
            with self.lock:
                self.target_vx = 0.0
                self.target_vy = 0.0
                self.target_w  = self._constrain(self.rotate_kp * yaw_error_align, -80, 80)
            self.get_logger().info(f"Aligning to {aligned_yaw}°")
            return

        yaw = self._snap_yaw(yaw)

        # --- pose ---
        X, Y = self._compute_pose(d_front, d_back, d_left, d_right, yaw)
        bot_x = X / 10   # mm → cm
        bot_y = Y / 10

        if bot_x <= 0 or bot_y <= 0:
            with self.lock:
                self.rpm_sp = [0.0, 0.0, 0.0, 0.0]
            return

        # --- position → velocity command ---
        ex = target_x - bot_x
        ey = target_y - bot_y

        theta   = math.radians(yaw)
        vx_cmd  =  math.cos(theta) * ex + math.sin(theta) * ey
        vy_cmd  = -math.sin(theta) * ex + math.cos(theta) * ey

        tvx = self._constrain(vx_cmd * self.speed_kp, -self.max_speed, self.max_speed)
        tvy = self._constrain(vy_cmd * self.speed_kp, -self.max_speed, self.max_speed)

        # stop if close enough
        if math.hypot(ex, ey) < 10:
            tvx = 0.0
            tvy = 0.0

        # --- yaw control ---
        yaw_error = (target_yaw - yaw + 180) % 360 - 180
        w = self._constrain(self.rotate_kp * yaw_error, -80, 80) if abs(yaw_error) > self.YAW_TOL else 0.0

        if abs(yaw_error) > 20:
            tvx = 0.0
            tvy = 0.0

        with self.lock:
            self.target_vx = tvx
            self.target_vy = tvy
            self.target_w  = w

        # --- publish RPM ---
        with self.lock:
            rpm = list(self.rpm_sp)

        msg = Int32MultiArray()
        msg.data = [int(v) for v in rpm]
        self.publisher_.publish(msg)

        self.get_logger().info(
            f"Pose: ({bot_x:.1f}, {bot_y:.1f}) cm | "
            f"TargetV: ({tvx:.1f}, {tvy:.1f}, {w:.1f}) | "
            f"RPM: {[int(r) for r in rpm]} | "
            f"Yaw: {yaw}°"
        )


# ============================================================
#  ENTRY POINT
# ============================================================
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