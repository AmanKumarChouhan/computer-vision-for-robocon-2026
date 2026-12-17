#!/usr/bin/env python3

# ---------------- IMPORTS ----------------
# from YDLIDAR_SDM15_python.SDM15 import SDM15, BaudRate
import math
import time
import threading
# import socket
# import re

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray, String
from std_msgs.msg import Float32MultiArray

# STEP 1 — Import Bool for /spear_detection subscription
from std_msgs.msg import Bool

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
    def sensor_callback(self, msg):
        try:
            with self.lock:
                self.distances = msg.data[:4]   # [front, right, back, left]
                self.yaw_phone = msg.data[4]
        except:
            pass

    def gain_callback(self, msg):
        try:
            if len(msg.data) == 3:
                with self.lock:
                    kp = msg.data[0]
                    ki = msg.data[1]
                    kd = msg.data[2]

                    # Apply SAME gains to X and Y
                    # self.kpx = kp
                    # self.kix = ki
                    # self.kdx = kd

                    self.kpy = kp
                    self.kiy = ki
                    self.kdy = kd

                self.get_logger().info(
                    f"Updated PID gains → Kp:{kp}, Ki:{ki}, Kd:{kd}"
                )

        except Exception as e:
            self.get_logger().warn("Invalid gain message")

    def __init__(self):
        super().__init__('robot_node')
        
        self._running = True
        self._threads = []
        self._socket = None

        # ---------- publisher ----------
        self.publisher_ = self.create_publisher(Float32MultiArray, '/rpm_sp', 10)
        self.diagnostics = DiagnosticsPublisher(self)
        self.pub_climber = self.create_publisher(Float32MultiArray, '/climber_target', 10)
        self.climb_sent = False

        # STEP 2 — Spear detection state variables
        # These track whether the YOLO spear detection is stable (TRUE for >5 consecutive frames).
        # spear_detected is only used as a pre-trigger permission check before climbing.
        self.spear_detected = False
        self.spear_detect_count = 0

        # ---------- control gains ----------
        self.rotate_kp = 5  # tune
        # self.speed_kpx  = 1.8   # tune
        # self.speed_kpy  = 1.8  # tune

        # --- PID gains ---
        self.kpx = 1.9
        self.kix = 0.0
        self.kdx = 0.0

        self.kpy = 0.3
        self.kiy = 0.28
        self.kdy = 0.0

        self.vx_int = 0.0
        self.vy_int = 0.0
        self.vx_prev = 0.0
        self.vy_prev = 0.0

        self.max_rpm   = 150
        self.YAW_TOL   = 1
        #for motion profiling
        self.curr_vx = 0.0
        self.curr_vy = 0.0

        self.max_acc = 10.0   # cm/s² (tune this)
        self.dt = 0.02        # 50 Hz loop

        # ---------- target pose (set via terminal thread) ----------
        self.target_x   = 40
        self.target_y   = 88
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
        self.distances = [0.0, 0.0, 0.0, 0.0]
        self.yaw_phone = 0.0

    
        # ---------- background threads ----------
        # self._start_thread(self._phone_udp_loop,      "PhoneUDP")
        # self._start_thread(self._terminal_input_loop,  "TerminalInput")

        

        self.create_subscription(String, '/target_pose', self.target_callback, 10)
        self.create_subscription(Float32MultiArray, '/sensor_values', self.sensor_callback, 10)
        self.create_subscription(Float32MultiArray,'/control_gains',self.gain_callback,10)

        # STEP 3 — Subscribe to /spear_detection topic from YOLO node (spearhead.py).
        # This topic publishes Bool: True when detection center is inside ROI, False otherwise.
        self.create_subscription(
            Bool,
            '/spear_detection',
            self.spear_callback,
            10
        )

        # ---------- main control timer (50 Hz) ----------
        self.main_timer = self.create_timer(0.02, self._main_loop_callback)

        self.get_logger().info("RobotNode started (with spear detection gating)")

    # STEP 4 — Spear detection callback
    # Requires stable TRUE detection for >5 consecutive frames before allowing climb.
    # This filters out YOLO flickering / transient false positives.
    # Thread-safe: updates are guarded by self.lock.
    def spear_callback(self, msg):
        with self.lock:
            if msg.data:
                self.spear_detect_count += 1
            else:
                # Reset counter on any FALSE — requires consecutive TRUE frames
                self.spear_detect_count = 0

            # Require stable detection for multiple frames
            self.spear_detected = self.spear_detect_count > 5

    # def _lidar_read_loop(self, lidar, idx):
    #     while self._running:
    #         try:
    #             d, _, _ = lidar.get_distance()
    #             with self.lock:
    #                 self.distances[idx] = d
    #         except Exception as e:
    #             pass
    #         time.sleep(0.01)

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

    # def _compute_pose(self, d_front, d_back, d_left, d_right, yaw):
    #     d_front += OFFSET
    #     d_back  += OFFSET
    #     d_left  += OFFSET
    #     d_right += OFFSET

    #     if yaw < 45 or yaw >= 315:      # facing forward
    #         x = d_left                  # X from left wall
    #         y = d_back                  # Y from back wall

    #     elif yaw < 135:                 # facing left
    #         x = d_front                 # front sensor now faces left wall
    #         y = d_left                  # left sensor still faces back wall

    #     elif yaw < 225:                 # facing back
    #         x = d_right                 # right sensor now faces left wall
    #         y = d_front                 # front sensor now faces back wall

    #     else:                           # facing right
    #         x = d_back                  # back sensor now faces left wall
    #         y = d_right                 # right sensor now faces back wall

    #     return x, y
   
    def shutdown(self):
        self.get_logger().info("Shutting down RobotNode...")

        self._running = False

        # Stop ROS timer
        if self.main_timer:
            self.main_timer.cancel()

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

    def apply_deadband(self, v):
        if abs(v) < 1.2:
            return 0
        # return math.copysign(max(abs(v), 0), v)
        return v

    
    #  TIMER CALLBACK — MAIN CONTROL LOOP (50 Hz)
    def _main_loop_callback(self):
        with self.lock:
            distances = list(self.distances)

    
        # d_front, d_back, d_left, d_right = distances
        d_front = distances[0]
        d_right = distances[1]
        d_back  = distances[2]
        d_left  = distances[3]

        # --- get yaw & targets ---
        with self.lock:
            yaw        = self.yaw_phone   # 0→360, no conversion needed
            target_x   = self.target_x
            target_y   = self.target_y
            target_yaw = self.target_yaw

        # snap target_yaw to valid 0/90/180/270
        target_yaw = self._snap_yaw(target_yaw)

        # -------- RAMP MODE --------
        # if not self.ramp_mode and d_back >= 8500:      # not getting back val
        #     self.ramp_mode = True
        #     self.prev_d_right = d_right
        #     # self.get_logger().info("RAMP MODE ON")

        # if self.ramp_mode:
        #     # reached top → d_right jumped > 50cm
        #     # if d_right - self.prev_d_right > 50:
        #     if d_right > 3000:
        #         self.ramp_mode = False
        #         # self.get_logger().info("RAMP TOP REACHED → stopping")
        #         self._publish_zeros()
        #         return

        #     self.prev_d_right = d_right

        #     # center correction using left/right lidars
        #     # center_error = d_left - self.RAMP_CENTER   # positive → too far right
        #     # center_kp    = 0.1                          # tune
        #     # tvx_ramp     = self._constrain(center_error * center_kp, -40, 40)

        #     # target left
        #     error = self.TARGET_LEFT - d_left
        #     kp = 0.1   # start small (0.5–1 range)
        #     tvx_ramp = self._constrain(error * kp, -10, 10)
        #     # tvy_ramp = self.max_rpm

        #     # yaw correction
        #     yaw_error_ramp = (target_yaw - yaw + 180) % 360 - 180

        #     w_ramp = self._constrain(self.rotate_kp * yaw_error_ramp, -20, 20)

        #     # self.max_rpm = -self.max_rpm
        #     tvx_ramp = 0
        #     # forward at max_rpm
        #     val = [
        #         -tvx_ramp - self.max_rpm + w_ramp,
        #         +tvx_ramp - self.max_rpm + w_ramp,
        #         -tvx_ramp + self.max_rpm + w_ramp,
        #         +tvx_ramp + self.max_rpm + w_ramp,
        #     ]
        #     raw_rpm = [(v / self.max_rpm) * self.max_rpm for v in val]
        #     peak = max(abs(r) for r in raw_rpm)
        #     if peak > self.max_rpm:
        #         raw_rpm = [(r / peak) * self.max_rpm for r in raw_rpm]
        #     rpm = [int(r) for r in raw_rpm]

        #     msg = Int32MultiArray()
        #     msg.data = rpm
        #     self.publisher_.publish(msg)
        #     # self.get_logger().info(f"RAMP: d_right={d_right:.0f} center_err={center_error:.0f} tvx={tvx_ramp:.1f} w={w_ramp:.1f}")
        #     return
     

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
        dt = self.dt

        # --- Integral (robot frame) ---
        self.vx_int += vx_cmd * dt
        self.vy_int += vy_cmd * dt

        self.vx_int = self._constrain(self.vx_int, -30, 30)
        self.vy_int = self._constrain(self.vy_int, -30, 30)

        # --- Derivative (robot frame) ---
        dvx = (vx_cmd - self.vx_prev) / dt
        dvy = (vy_cmd - self.vy_prev) / dt

        # --- PID ---
        tvx = self.kpx * vx_cmd + self.kix * self.vx_int + self.kdx * dvx
        tvy = self.kpy * vy_cmd + self.kiy * self.vy_int + self.kdy * dvy

        # --- store ---
        self.vx_prev = vx_cmd
        self.vy_prev = vy_cmd

        # --- constrain ---
        tvx = self._constrain(tvx, -self.max_rpm, self.max_rpm)
        tvy = self._constrain(tvy, -self.max_rpm, self.max_rpm)

        tvx = self.apply_deadband(tvx)
        tvy = self.apply_deadband(tvy)

        # tvx = self._constrain(vx_cmd * self.speed_kpx, -self.max_rpm, self.max_rpm)
        # tvy = self._constrain(vy_cmd * self.speed_kpy, -self.max_rpm, self.max_rpm)

        # print("tvx:", tvx, "        tvy:", tvy)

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
            w = self._constrain(self.rotate_kp * yaw_error, -40, 40) if abs(yaw_error) > self.YAW_TOL else 0.0
            tvx = 0.0
            tvy = 0.0
            if abs(yaw_error) <= self.YAW_TOL:
                self._rotate_first = False   
        else:
            w = self._constrain(self.rotate_kp * yaw_error, -50, 50) if abs(yaw_error) > self.YAW_TOL else 0.0


        # FL, FR, RL, RR
        val = [
            -tvx + tvy + w,
            +tvx + tvy + w,
            +tvx - tvy + w,
            -tvx - tvy + w,
        ]
        w = -w

        # raw_rpm = [(v / self.max_rpm) * self.max_rpm for v in val]
        
        raw_rpm = [v for v in val]
        peak = max(abs(v) for v in val)
        if peak > self.max_rpm:
            raw_rpm = [(v / peak) * self.max_rpm for v in val]

        # rpm = [int(r) for r in raw_rpm]
        rpm = [float(tvx), float(tvy), float(w), 0.0]
        # rpm = [float(0), float(0), float(0), 0.0]

        # scale = self.max_rpm + abs(w)   # dynamic scale accounts for rotation component
        # # rpm   = [int(self._map_val(v, -scale, scale, -self.max_rpm, self.max_rpm)) for v in val]
        # # rpm   = [int(self._map_val(v, -100, 100, -self.max_rpm, self.max_rpm)) for v in val]

        # scale = max(abs(v) for v in val) or 1
        # rpm = [int((v / scale) * self.max_rpm) for v in val]

        # ── TARGET REACHED CHECK ─────────────────────────────
        dist = math.hypot(ex, ey)
        TARGET_TOL = 2  # cm

        # STEP 5 — Thread-safe read of spear_detected BEFORE the climb condition.
        # This snapshot is used only as a pre-trigger permission check.
        # Once climb_sent is True, this value is irrelevant (climb continues regardless).
        with self.lock:
            spear_detected = self.spear_detected

        # STEP 6 — Modified climb condition: ALL four must be true:
        #   1. Robot reached target position  (dist < TARGET_TOL)
        #   2. Robot yaw is aligned           (abs(yaw_error) < YAW_TOL)
        #   3. Robot speed is low / stopped   (abs(peak) < 20)
        #   4. Spear detected in ROI          (spear_detected is True)
        # NOTE: spear_detected is ONLY checked here, before triggering climb.
        #       Once climb_sent is set to True, future /spear_detection values
        #       are completely ignored — the climbing sequence continues even if
        #       detection becomes FALSE (e.g., object disappears from camera after grip).
        if (
            dist < TARGET_TOL
            and abs(yaw_error) < self.YAW_TOL
            and abs(peak) < 20
            and spear_detected
        ):

            # Stop robot motion
            self._publish_zeros()

            # Send climber command ONLY ONCE
            if not self.climb_sent:
                climber_msg = Float32MultiArray()
                # climber_msg.data = [-1.7, 1.7]
                climber_msg.data = [1.59,1.66]

                self.pub_climber.publish(climber_msg)

                self.get_logger().info("Sent climber target: (1.7, 1.7)")

                # Mark climb as sent — future /spear_detection values are ignored from here on
                self.climb_sent = True

            return
        
        if (self.climb_sent):
            self._publish_zeros()
            return         

        # --- publish to Teensy ---
        msg = Float32MultiArray()
        msg.data = rpm
        if self.target_yaw==180:
            msg.data[1]=0.0
        self.publisher_.publish(msg)
     


        self.get_logger().info(
            f"Pose:({bot_x:.1f},{bot_y:.1f}) "
            f"Err:({ex:.1f},{ey:.1f}) "
            f"V:({tvx:.1f},{tvy:.1f},{w:.1f}) "
            f"RPM:{rpm} Yaw:{yaw}"
        )

        self.diagnostics.publish(bot_x, bot_y, ex, ey, tvx, tvy, w, rpm, yaw)

    def _publish_zeros(self):
        msg = Float32MultiArray()
        msg.data = [0.0, 0.0, 0.0, 0.0]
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
        node.shutdown()       
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
