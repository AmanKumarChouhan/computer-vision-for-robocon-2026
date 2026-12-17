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
from std_msgs.msg import Int32MultiArray, String


# ---------------- ARENA DIMENSIONS (mm) ----------------
W = 6000
H = 12000
OFFSET = 292.5  # half of 585mm robot width

class DiagnosticsPublisher:
    def __init__(self, node: Node):
        self._pub = node.create_publisher(String, '/robot_diagnostics', 10)

    def publish(self, bot_x, bot_y, ex, ey, tvx, tvy, w, rpm, yaw):
        try:
            msg = String()
            msg.data = (
                f"Pose:({bot_x:.1f},{bot_y:.1f}) "
                f"Err:({ex:.1f},{ey:.1f}) "
                f"V:({tvx:.1f},{tvy:.1f},{w:.1f}) "
                f"RPM:{rpm} Yaw:{yaw}"
            )
            self._pub.publish(msg)
        except:
            print("no")

#  MAIN NODE
class RobotNode(Node):
    def target_callback(self, msg):
        try:
            parts = msg.data.split()
            if len(parts) == 3:
                with self.lock:
                    self.target_x = float(parts[0])
                    self.target_y = float(parts[1])
                    self.target_yaw = float(parts[2])

                self.get_logger().info(f"New target: {self.target_x}, {self.target_y}, {self.target_yaw}")
        except Exception as e:
            self.get_logger().warn(f"Invalid input: {msg.data}")

    def __init__(self):
        super().__init__('robot_node')
        
        self._running = True
        self._threads = []
        self._socket = None

        # ---------- publisher ----------
        self.publisher_ = self.create_publisher(Int32MultiArray, '/rpm_sp', 10)
        self.diagnostics = DiagnosticsPublisher(self)

        # ---------- control gains ----------
        self.rotate_kp = 0.5   # tune
        self.speed_kpx  = 3.5   # tune
        self.speed_kpy  = 2.5   # tune

        self.max_speed = 128
        self.max_rpm   = 150
        self.YAW_TOL   = 1.0
        #for motion profiling
        self.curr_vx = 0.0
        self.curr_vy = 0.0

        self.max_acc = 10.0   # cm/s² (tune this)
        self.dt = 0.02        # 50 Hz loop

        # ---------- target pose (set via terminal thread) ----------
        self.target_x   = 29.2
        self.target_y   =29.2
        self.target_yaw = 0.0
        self.prev_target_yaw = 0.0
        self._rotate_first = False

        self.ramp_mode = False
        self.prev_d_right = 0.0
        self.RAMP_CENTER = 75   #150cm / 2
        self.TARGET_LEFT = 60   # cm

        # ---------- phone sensor values ----------
        self.gyro_z    = 0.0
        self.yaw_phone = 0.0

        # ---------- thread lock ----------
        self.lock = threading.Lock()

        # ---------- LiDARs (uncomment when hardware is ready) ----------
        # self.lidars = [0, 0, 0, 0]
        # self.lidars = [
        #     SDM15("/dev/ttyUSB0", BaudRate.BAUD_460800),
        #     SDM15("/dev/ttyUSB2", BaudRate.BAUD_460800),
        #     SDM15("/dev/ttyUSB3", BaudRate.BAUD_460800),
        #     SDM15("/dev/ttyUSB1", BaudRate.BAUD_460800),
        # ] f,b,l,r
        self.lidars = [
            SDM15("/dev/ttyUSB4", BaudRate.BAUD_460800),
            
            SDM15("/dev/ttyUSB1", BaudRate.BAUD_460800),
            SDM15("/dev/ttyUSB2", BaudRate.BAUD_460800),
    
            SDM15("/dev/ttyUSB0", BaudRate.BAUD_460800),
        ]
        for i, lidar in enumerate(self.lidars):
            try:
                lidar.obtain_version_info()
                lidar.lidar_self_test()
                lidar.start_scan()
                self.get_logger().info(f"LiDAR {i+1} started")
            except Exception as e:
                self.get_logger().warn(f"LiDAR {i+1} failed: {e}")

        self.distances = [0.0, 0.0, 0.0, 0.0]

        for i, lidar in enumerate(self.lidars):
            if lidar is not None:
                self._start_thread(lambda l=lidar, idx=i: self._lidar_read_loop(l, idx), f"LiDAR{i}")

        # ---------- background threads ----------
        self._start_thread(self._phone_udp_loop,      "PhoneUDP")
        # self._start_thread(self._terminal_input_loop,  "TerminalInput")

        

        self.create_subscription(String, '/target_pose', self.target_callback, 10)

        # ---------- main control timer (50 Hz) ----------
        self.main_timer = self.create_timer(0.02, self._main_loop_callback)

        self.get_logger().info("RobotNode started")

    def _lidar_read_loop(self, lidar, idx):
        while self._running:
            try:
                d, _, _ = lidar.get_distance()
                with self.lock:
                    self.distances[idx] = d
            except Exception as e:
                pass
            time.sleep(0.01)

    def _start_thread(self, target, name):
        t = threading.Thread(target=target, name=name, daemon=False)
        t.start()
        self._threads.append(t)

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
            x = d_right             # X from right wall
            y = d_back                  # Y from back wall

        elif yaw < 135:                  # facing left
            x = d_back              # back sensor now faces right wall
            y = d_left                  # left sensor now faces back wall

        elif yaw < 225:                  # facing back
            x = d_left             # left sensor now faces right wall
            y = d_front                 # front sensor now faces back wall

        else:                            # facing right
            x = d_front            # front sensor now faces right wall
            y = d_right                 # right sensor now faces back wall

        return x, y
    #  THREAD 1 — PHONE UDP SENSOR LISTENER (yaw only)
    def _phone_udp_loop(self):
        UDP_IP   = "0.0.0.0"
        UDP_PORT = 5005

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((UDP_IP, UDP_PORT))
        self._socket = sock
        sock.settimeout(0.5)
        self.get_logger().info(f"Phone UDP listener started on port {UDP_PORT}")

        last_time = time.time()

        while self._running:
            try:
                data, _ = sock.recvfrom(1024)
                line = data.decode(errors="ignore").strip()

                if "GYRO" in line.upper():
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

            except socket.timeout:
                continue
            except Exception as e:
                if self._running:
                    self.get_logger().warn(f"Phone UDP error: {e}")
            except OSError:
                break   # exit cleanly when socket closes

    def shutdown(self):
        self.get_logger().info("Shutting down RobotNode...")

        self._running = False

        # Stop ROS timer
        if self.main_timer:
            self.main_timer.cancel()

        # Close socket
        if self._socket:
            try:
                self._socket.close()
            except:
                pass

        # Stop LiDARs
        for lidar in self.lidars:
            try:
                lidar.stop_scan()
            except:
                pass

        # Wait for threads
        for t in self._threads:
            t.join(timeout=1.0)

        # Stop robot
        # self._publish_zeros()
        time.sleep(0.2)
    #  THREAD 2 — TERMINAL INPUT
    def _terminal_input_loop(self):
        while self._running:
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
        # for lidar in self.lidars:
        #     try:
        #         d, _, _ = lidar.get_distance()
        #         distances.append(d)
        #     except Exception:
        #         distances.append(0)

        # for lidar in self.lidars:
        #     try:
        #         if lidar is None:
        #             distances.append(0)
        #             continue
        #         d, _, _ = lidar.get_distance()
        #         distances.append(d)
        #     except Exception as e:
        #         print(f"read error: {e}")
        #         distances.append(0)

        # if len(distances) < 4:
        #     return
        with self.lock:
            distances = list(self.distances)

        # print(f"F:{distances[0]:.1f}  B:{distances[1]:.1f}  L:{distances[2]:.1f}  R:{distances[3]:.1f}")

        # if any(d == 0 for d in distances):
        #     return
        # print(f"F:{distances[0]:.1f}  B:{distances[1]:.1f}  L:{distances[2]:.1f}  R:{distances[3]:.1f}")

        d_front, d_back, d_left, d_right = distances

        # --- get yaw & targets ---
        with self.lock:
            yaw        = self.yaw_phone   # 0→360, no conversion needed
            target_x   = self.target_x
            target_y   = self.target_y
            target_yaw = self.target_yaw

        # snap target_yaw to valid 0/90/180/270
        target_yaw = self._snap_yaw(target_yaw)

        # -------- RAMP MODE --------
        if not self.ramp_mode and d_back >= 8500:      # not getting back val
            self.ramp_mode = True
            self.prev_d_right = d_right
            # self.get_logger().info("RAMP MODE ON")

        if self.ramp_mode:
            # reached top → d_right jumped > 50cm
            # if d_right - self.prev_d_right > 50:
            if d_right > 3000:
                self.ramp_mode = False
                # self.get_logger().info("RAMP TOP REACHED → stopping")
                self._publish_zeros()
                return

            self.prev_d_right = d_right

            # center correction using left/right lidars
            # center_error = d_left - self.RAMP_CENTER   # positive → too far right
            # center_kp    = 0.1                          # tune
            # tvx_ramp     = self._constrain(center_error * center_kp, -40, 40)

            # target left
            error = self.TARGET_LEFT - d_left
            kp = 0.1   # start small (0.5–1 range)
            tvx_ramp = self._constrain(error * kp, -10, 10)
            # tvy_ramp = self.max_speed

            # yaw correction
            yaw_error_ramp = (target_yaw - yaw + 180) % 360 - 180

            w_ramp = self._constrain(self.rotate_kp * yaw_error_ramp, -20, 20)

            # self.max_speed = -self.max_speed
            tvx_ramp = 0
            # forward at max_speed
            val = [
                -tvx_ramp - self.max_speed + w_ramp,
                +tvx_ramp - self.max_speed + w_ramp,
                -tvx_ramp + self.max_speed + w_ramp,
                +tvx_ramp + self.max_speed + w_ramp,
            ]
            raw_rpm = [(v / self.max_speed) * self.max_rpm for v in val]
            peak = max(abs(r) for r in raw_rpm)
            if peak > self.max_rpm:
                raw_rpm = [(r / peak) * self.max_rpm for r in raw_rpm]
            rpm = [int(r) for r in raw_rpm]

            msg = Int32MultiArray()
            msg.data = rpm
            self.publisher_.publish(msg)
            # self.get_logger().info(f"RAMP: d_right={d_right:.0f} center_err={center_error:.0f} tvx={tvx_ramp:.1f} w={w_ramp:.1f}")
            return
     

        # --- pose estimation ---
        X, Y  = self._compute_pose(d_front, d_back, d_left, d_right, yaw)
        bot_x = X / 10   # mm → cm
        bot_y = Y / 10

        # if bot_y <= 30+29.2:
        #     bot_x -= 17

        # if bot_x <= 0 or bot_y <= 0:
        #     self._publish_zeros()
        #     return

        # --- position error → robot-frame velocity command ---
        ex = target_x - bot_x
        ey = target_y - bot_y

        theta  = math.radians(yaw)
        vx_cmd =  math.cos(theta) * ex - math.sin(theta) * ey
        vy_cmd = math.sin(theta) * ex + math.cos(theta) * ey
 
        vx_cmd = -vx_cmd
        vy_cmd = -vy_cmd

        # --- compute target velocity ---
        tvx = self._constrain(vx_cmd * self.speed_kpx, -self.max_speed, self.max_speed)
        tvy = self._constrain(vy_cmd * self.speed_kpy, -self.max_speed, self.max_speed)

        print("tvx:", tvx, "        tvy:", tvy)

        # stop translating if close enough to target
        # if math.hypot(ex, ey) < 1:
        #     tvx = 0.0
        #     tvy = 0.0

        # --- slowdown near target (MOVE HERE) ---
        # dist = math.hypot(ex, ey)

        # if dist < 30:
        #     scale = dist / 30
        #     target_vx *= scale
        #     target_vy *= scale

        # --- motion profiling ---
        # max_delta = self.max_acc * self.dt

        # dvx = target_vx - self.curr_vx
        # dvy = target_vy - self.curr_vy

        # dvx = self._constrain(dvx, -max_delta, max_delta)
        # dvy = self._constrain(dvy, -max_delta, max_delta)

        # self.curr_vx += dvxw
        # self.curr_vy += dvy

        # tvx = self.curr_vx
        # tvy = self.curr_vy

        # stop translating if close enough to target
        # if math.hypot(ex, ey) < 5:
        #     tvx = 0.0
        #     tvy = 0.0

        # dist = math.hypot(ex, ey)

        # if dist < 2:   # 2 cm threshold
        #     self.curr_vx = 0.0
        #     self.curr_vy = 0.0
        #     tvx = 0.0
        #     tvy = 0.0

        # --- yaw correction ---
        # yaw_error = (target_yaw - yaw + 180) % 360 - 180
        # w = self._constrain(self.rotate_kp * yaw_error, -80, 80) if abs(yaw_error) > self.YAW_TOL else 0.0

        # # if yaw is badly off, stop translating and rotate first
        # if abs(yaw_error) > 20:
        #     tvx = 0.0
        #     tvy = 0.0
        # w=0.0

        # --- yaw correction (simultaneous with translation) ---
        yaw_error = (target_yaw - yaw + 180) % 360 - 180
        # w = self._constrain(self.rotate_kp * yaw_error, -60, 60) if abs(yaw_error) > self.YAW_TOL else 0.0

        # # -------- PRIORITY CONTROL --------
        # if abs(yaw_error) > 20:   # threshold (tune: 3–10 deg)
        #     # ROTATE FIRST → NO TRANSLATION
        #     tvx = 0.0
        #     tvy = 0.0

        if target_yaw != self.prev_target_yaw:
            self._rotate_first = True
        self.prev_target_yaw = target_yaw

        if self._rotate_first:
            w = self._constrain(self.rotate_kp * yaw_error, -80, 80) if abs(yaw_error) > self.YAW_TOL else 0.0
            tvx = 0.0
            tvy = 0.0
            if abs(yaw_error) <= self.YAW_TOL:
                self._rotate_first = False   
        else:
            w = self._constrain(self.rotate_kp * yaw_error, -60, 60) if abs(yaw_error) > self.YAW_TOL else 0.0


        # FL, FR, RL, RR
        val = [
            -tvx + tvy + w,
            +tvx + tvy + w,
            +tvx - tvy + w,
            -tvx - tvy + w,
        ]

        raw_rpm = [(v / self.max_speed) * self.max_rpm for v in val]

        peak = max(abs(r) for r in raw_rpm)
        if peak > self.max_rpm:
            raw_rpm = [(r / peak) * self.max_rpm for r in raw_rpm]

        rpm = [int(r) for r in raw_rpm]

        # scale = self.max_speed + abs(w)   # dynamic scale accounts for rotation component
        # # rpm   = [int(self._map_val(v, -scale, scale, -self.max_rpm, self.max_rpm)) for v in val]
        # # rpm   = [int(self._map_val(v, -100, 100, -self.max_rpm, self.max_rpm)) for v in val]

        # scale = max(abs(v) for v in val) or 1
        # rpm = [int((v / scale) * self.max_rpm) for v in val]

        # --- publish to Teensy ---
        msg = Int32MultiArray()
        msg.data = rpm
        self.publisher_.publish(msg)
     


        self.get_logger().info(
            f"Pose:({bot_x:.1f},{bot_y:.1f}) "
            f"Err:({ex:.1f},{ey:.1f}) "
            f"V:({tvx:.1f},{tvy:.1f},{w:.1f}) "
            f"RPM:{rpm} Yaw:{yaw}"
        )

        self.diagnostics.publish(bot_x, bot_y, ex, ey, tvx, tvy, w, rpm, yaw)

    def _publish_zeros(self):
        msg = Int32MultiArray()
        msg.data = [0, 0, 0, 0]
        self.publisher_.publish(msg)

    def _publish(self, rpm, w_only=False, w=0):
        if w_only:
            # only rotation, no translation
            val = [int(w), int(w), int(w), int(w)]
            msg = Int32MultiArray()
            msg.data = val
            self.publisher_.publish(msg)
        else:
            msg = Int32MultiArray()
            msg.data = rpm
            self.publisher_.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = RobotNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Ctrl+C pressed")
        node._publish_zeros()
    finally:
        node.shutdown()        # 🔥 KEY LINE
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()