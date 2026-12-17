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

# Import Bool for /spear_detection subscription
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

        # ---------- Spear detection state variables ----------
        # These track whether the YOLO spear detection is stable (TRUE for >5 consecutive frames).
        # spear_detected is only used as a pre-trigger permission check before climbing.
        self.spear_detected = False
        self.spear_detect_count = 0

        # ---------- Search/dwell state ----------
        # DWELL_TIMEOUT: how long (seconds) to wait at each coordinate checking for detection
        # before giving up and moving to the next point.
        self.DWELL_TIMEOUT = 3.0  # seconds — tune this
        self.dwell_start_time = None   # timestamp when robot first reached a search point
        self.dwelling = False          # True while robot is stopped at a point, checking detection
        self.search_done = False       # True when all points exhausted with no detection

        # ---------- control gains ----------
        self.rotate_kp = 5  # tune
        # self.speed_kpx  = 1.8   # tune
        # self.speed_kpy  = 1.8  # tune

        # --- PID gains ---
        self.kpx = 1.5  #1.2
        self.kix = 0.025  #0
        self.kdx = 0.3  #0.3

        self.kpy = 1.2 #1.2
        self.kiy = 0.0 #0
        self.kdy = 0.5 #0.5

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
        # Search points — the bot visits each one in order
        self.search_points = [
            (40, 50),
            (40, 70),
            (40, 90),
            (40, 110),
            (40, 130),
            (40, 250)
        ]

        self.current_point_idx = 0

        # Start with first point
        self.target_x = self.search_points[0][0]
        self.target_y = self.search_points[0][1]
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

        # Subscribe to /spear_detection topic from YOLO node (spearhead.py).
        # This topic publishes Bool: True when detection center is inside ROI, False otherwise.
        self.create_subscription(
            Bool,
            '/spear_detection',
            self.spear_callback,
            10
        )

        # ---------- main control timer (50 Hz) ----------
        self.main_timer = self.create_timer(0.02, self._main_loop_callback)

        self.get_logger().info("RobotNode started (with search + spear detection)")

    # ---------- Spear detection callback ----------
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
            x = d_front             # front sensor now faces right wall
            y = d_right                  #  sensor now faces back wall

        elif yaw < 225:                  # facing back
            x = d_left            # left sensor now faces right wall
            y = d_front              # front sensor now faces back wall

        else:                            # facing right
            x = d_back          # front sensor now faces right wall
            y = d_left              # right sensor now faces back wall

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

    def _reset_pid(self):
        """Reset PID integrators and derivative state for clean waypoint transitions."""
        self.vx_int = 0.0
        self.vy_int = 0.0
        self.vx_prev = 0.0
        self.vy_prev = 0.0

    def goto_next_search_point(self):
        """Advance to the next search coordinate. Returns True if there is a next point, False if all exhausted."""
        self.current_point_idx += 1

        if self.current_point_idx >= len(self.search_points):
            self.get_logger().info("Search complete. No spear detected at any point.")
            self.search_done = True
            return False

        with self.lock:
            self.target_x, self.target_y = self.search_points[self.current_point_idx]

        # Reset dwell state for new point
        self.dwelling = False
        self.dwell_start_time = None

        # Reset spear detection counter so stale detections from the previous point
        # don't immediately trigger at the new one
        with self.lock:
            self.spear_detect_count = 0
            self.spear_detected = False

        # Reset PID for clean transition
        self._reset_pid()

        self.get_logger().info(
            f"Moving to search point {self.current_point_idx + 1}/{len(self.search_points)}: "
            f"({self.target_x}, {self.target_y})"
        )

        return True

    
    #  TIMER CALLBACK — MAIN CONTROL LOOP (50 Hz)
    def _main_loop_callback(self):

        # ── If climb already sent, stay stopped ──
        if self.climb_sent:
            self._publish_zeros()
            return

        # ── If all search points exhausted with no detection, stop ──
        if self.search_done:
            self._publish_zeros()
            return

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

        # --- pose estimation ---
        X, Y  = self._compute_pose(d_front, d_back, d_left, d_right, yaw)
        bot_x = X / 10   # mm → cm
        bot_y = Y / 10

        # --- position error → robot-frame velocity command ---
        ey = target_x - bot_x
        ex = target_y - bot_y

        theta  = math.radians(yaw)
        vy_cmd = math.sin(theta) * ex + math.cos(theta) * ey
        vx_cmd = math.cos(theta) * ex - math.sin(theta) * ey
 
        vx_cmd = vx_cmd
        vy_cmd = vy_cmd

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

        # --- yaw correction (simultaneous with translation) ---
        yaw_error = (target_yaw - yaw + 180) % 360 - 180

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
            -tvx - tvy + w
        ]
        w = -w

        raw_rpm = [v for v in val]
        peak = max(abs(v) for v in val)
        if peak > self.max_rpm:
            raw_rpm = [(v / peak) * self.max_rpm for v in val]

        rpm = [float(tvx), float(tvy), float(w), 0.0]

        # ── TARGET REACHED CHECK ─────────────────────────────
        dist = math.hypot(ex, ey)
        TARGET_TOL = 2  # cm

        if dist < TARGET_TOL and abs(yaw_error) < self.YAW_TOL:
            # Robot has reached the current search point — stop and check detection

            # Stop robot motion while dwelling
            self._publish_zeros()

            # Start dwell timer if not already dwelling
            if not self.dwelling:
                self.dwelling = True
                self.dwell_start_time = time.time()
                self.get_logger().info(
                    f"Reached search point {self.current_point_idx + 1}: "
                    f"({target_x}, {target_y}) — checking for spear detection..."
                )

            # Thread-safe read of spear_detected
            with self.lock:
                spear_detected = self.spear_detected

            if spear_detected:
                # ── SPEAR DETECTED → TRIGGER CLIMBER ──
                if not self.climb_sent:
                    climber_msg = Float32MultiArray()
                    climber_msg.data = [1.59, 1.66]
                    self.pub_climber.publish(climber_msg)
                    self.get_logger().info(
                        f"SPEAR DETECTED at point {self.current_point_idx + 1}! "
                        f"Sent climber target: (1.59, 1.66)"
                    )
                    # Mark climb as sent — future /spear_detection values are ignored
                    self.climb_sent = True
                return

            # ── NO DETECTION YET — check dwell timeout ──
            elapsed = time.time() - self.dwell_start_time
            if elapsed >= self.DWELL_TIMEOUT:
                self.get_logger().info(
                    f"No spear detected at point {self.current_point_idx + 1} "
                    f"after {self.DWELL_TIMEOUT}s — moving to next point"
                )
                self.goto_next_search_point()

            return

        # ── STILL NAVIGATING TO TARGET — publish motor commands ──
        # If we were dwelling but got bumped off target, exit dwell state
        if self.dwelling:
            self.dwelling = False
            self.dwell_start_time = None

        msg = Float32MultiArray()
        msg.data = rpm
        if self.target_yaw==180:
            msg.data[1]=0.0
        self.publisher_.publish(msg)
     


        self.get_logger().info(
            f"[Pt {self.current_point_idx+1}/{len(self.search_points)}] "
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