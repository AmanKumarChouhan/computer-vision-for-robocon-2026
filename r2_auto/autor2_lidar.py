#!/usr/bin/env python3

from YDLIDAR_SDM15_python.SDM15 import SDM15, BaudRate
import math
import time
import threading
import socket
import re

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray

# ---------------- ARENA DIMENSIONS(mm) ----------------
W = 6000
H = 12000
offset = 292.5  #(585)

# ---------------- CONTROL GAINS ----------------
rotate_kp = 1.5     #tune
speed_kp = 0.5      #tune
yaw_phone = 0.0

Kp_vx = 1.5
Ki_vx = 0.0
Kd_vx = 0.0

Kp_vy = 1.5
Ki_vy = 0.0
Kd_vy = 0.0

Kp_z = 1.5
Ki_z = 0.0
Kd_z = 0.0

max_speed = 128
max_rpm = 150
YAW_TOL = 2.0

# ---------------- TARGET POSITION ----------------
target_x = 0
target_y = 0
target_yaw = 0

# ---------------- GLOBAL STATE ----------------
target_vx = 0
target_vy = 0
target_w = 0

vx = 0
vy = 0

phone_ax = 0
phone_ay = 0
gyro_z = 0

rpm_sp = [1.0,2.30,3.40,5.60]
val = [0,0,0,0]

lastError_vx = 0
lastError_vy = 0
lastError_z = 0

eInt_vx = 0
eInt_vy = 0
eInt_z = 0

# ---------------- HELPERS ----------------
def map_val(x, in_min, in_max, out_min, out_max):
    return (x-in_min)*(out_max-out_min)/(in_max-in_min) + out_min

def constrain(v, mn, mx):
    return max(mn, min(mx, v))

# ---------------- POSE ESTIMATION ----------------

def compute_pose(d_front, d_back, d_left, d_right, yaw):

    # RCV RAW YAW VAL FROM BNO HERE (RANGE: 0-360)
    d_front += offset
    d_back  += offset
    d_left  += offset
    d_right += offset

    # assuming bno angle increment in anti clockwise dir - CHECK!!!!
    if yaw < 45 or yaw >= 315:          # facing fwd (with 90deg offset)
        x = d_left
        y = d_back

    elif yaw < 135:                     # facing left 
        x = d_front
        y = d_left

    elif yaw < 225:                     # facing back
        x = d_right
        y = d_front

    else:                               # facing right
        x = d_back
        y = d_right

    return x, y
# def compute_pose(d_front, d_back, d_left, d_right, yaw_deg):

#     yaw = yaw_deg % 360

#     # theta = math.radians(yaw_deg)

#     d_front += offset
#     d_back  += offset
#     d_left  += offset
#     d_right += offset

#     x_left  = d_left
#     x_right = W - d_right

#     y_back  = d_back
#     y_front = H - d_front

#     wx_left  = abs(math.cos(theta - 3*math.pi/2))
#     wx_right = abs(math.cos(theta - math.pi/2))

#     wy_front = abs(math.cos(theta))
#     wy_back  = abs(math.cos(theta - math.pi))

#     if wx_left + wx_right > 1e-3:
#         x = (wx_left*x_left + wx_right*x_right) / (wx_left + wx_right)
#     else:
#         x = x_left

#     if wy_front + wy_back > 1e-3:
#         y = (wy_front*y_front + wy_back*y_back) / (wy_front + wy_back)
#     else:
#         y = y_back

#     return x, y

# ---------------- PHONE SENSOR THREAD ----------------
def phone_udp_loop():
    last_time = time.time()

    global phone_ax, phone_ay, gyro_z, yaw_phone

    UDP_IP = "0.0.0.0"
    UDP_PORT = 5005

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((UDP_IP, UDP_PORT))

    print(f"Phone sensor listener started on port {UDP_PORT}")

    while True:

        try:
            data, addr = sock.recvfrom(1024)
            line = data.decode(errors="ignore").strip()

            # Parse acceleration
            if "LINACCEL" in line.upper():

                x = re.search(r'[xX]=([-\d.]+)', line)
                y = re.search(r'[yY]=([-\d.]+)', line)

                if x and y:
                    phone_ax = float(x.group(1))
                    phone_ay = float(y.group(1))

            # Parse gyro
            elif "GYRO" in line.upper():

                match = re.search(r'GYRO.*Z=([-\d.]+)', line)

                if match:
                    gyro_z = float(match.group(1))   # rad/s

                    now = time.time()
                    dt = now - last_time
                    last_time = now

                    # integrate (rad/s → deg)
                    yaw_phone += gyro_z * dt * 57.2958

                    # wrap 0–360
                    yaw_phone = yaw_phone % 360

                    print(f"Yaw: {yaw_phone:.2f}")

        except Exception as e:
            print("Phone UDP error:", e)

# ---------------- PID THREAD ----------------
def velocity_pid_loop():

    global vx,vy
    global eInt_vx,eInt_vy,eInt_z
    global lastError_vx,lastError_vy,lastError_z
    global rpm_sp
    global target_vx,target_vy,target_w
    global phone_ax,phone_ay,gyro_z
    global val, yaw_phone

    # dt = 0.001  #1ms
    last_time = time.time()

    while True:
        global target_vx, target_vy, target_w

        now = time.time()
        dt = now - last_time
        last_time = now

        ax = phone_ax
        ay = phone_ay
        z  = gyro_z

        vx += ax * dt * 100
        vy += ay * dt * 100

        vx *= 0.95
        vy *= 0.95

        # yaw_phone += z * dt   # integrate gyro

        # # wrap to 0–360
        # yaw_phone = yaw_phone % 360

        # PID VX
        error_vx = target_vx - vx
        eDer_vx = (error_vx-lastError_vx)/dt
        eInt_vx += error_vx*dt
        pid_vx = Kp_vx*error_vx + Ki_vx*eInt_vx + Kd_vx*eDer_vx
        lastError_vx = error_vx

        # PID VY
        error_vy = target_vy - vy
        eDer_vy = (error_vy-lastError_vy)/dt
        eInt_vy += error_vy*dt
        pid_vy = Kp_vy*error_vy + Ki_vy*eInt_vy + Kd_vy*eDer_vy
        lastError_vy = error_vy

        # PID Z
        error_z = target_w - z
        eDer_z = (error_z-lastError_z)/dt
        eInt_z += error_z*dt
        pid_z = Kp_z*error_z + Ki_z*eInt_z + Kd_z*eDer_z
        lastError_z = error_z

        # Inverse kinematics
        val[0] = -pid_vx + pid_vy + pid_z
        val[1] = +pid_vx + pid_vy + pid_z
        val[2] =  pid_vx - pid_vy + pid_z
        val[3] = -pid_vx - pid_vy + pid_z

        for i in range(4):
            rpm_sp[i] = map_val(val[i], -300,300,-max_rpm,max_rpm)

        time.sleep(0.01)

def terminal_input_loop(): #in cm
    global target_x, target_y, target_yaw

    while True:
        try:
            user_input = input("Enter target pose (x y yaw): ")

            parts = user_input.strip().split()

            if len(parts) == 3:
                target_x = float(parts[0])
                target_y = float(parts[1])
                target_yaw = float(parts[2])

                print(f"New target set → X:{target_x}  Y:{target_y}  Yaw:{target_yaw}")

            else:
                print("Format: x y yaw  (example: 300 150 90)")

        except Exception as e:
            print("Input error:", e)


# ---------------- START LIDARS ----------------
lidars = [0,0,0,0]
# lidars = [
#     SDM15("/dev/ttyUSB0", BaudRate.BAUD_460800),
#     SDM15("/dev/ttyUSB1", BaudRate.BAUD_460800),
#     SDM15("/dev/ttyUSB2", BaudRate.BAUD_460800),
#     SDM15("/dev/ttyUSB3", BaudRate.BAUD_460800)
# ]

# for i,lidar in enumerate(lidars):
#     try:
#         lidar.obtain_version_info()
#         lidar.lidar_self_test()
#         lidar.start_scan()
#         print(f"LiDAR {i+1} started")
#     except:
#         print(f"LiDAR {i+1} failed")

# ---------------- START PID THREAD ----------------
pid_thread = threading.Thread(target=velocity_pid_loop)
pid_thread.daemon = True
pid_thread.start()

# ---------------- START PHONE UDP THREAD ----------------
phone_thread = threading.Thread(target=phone_udp_loop)
phone_thread.daemon = True
phone_thread.start()

# ---------------- START TERMINAL INPUT THREAD ----------------
input_thread = threading.Thread(target=terminal_input_loop)
input_thread.daemon = True
input_thread.start()


def snap_yaw(yaw):
    return round(yaw / 90) * 90 % 360

# ---------------- ROS2 PUBLISHER ----------------
class RPMPublisher(Node):

    def __init__(self):
        super().__init__('rpm_publisher')

        self.publisher_ = self.create_publisher(
            Int32MultiArray,
            '/rpm_sp',
            10
        )

    def publish_rpm(self, rpm_values):
        msg = Int32MultiArray()
        msg.data = [int(v) for v in rpm_values]
        self.publisher_.publish(msg)


def ros_loop():
    global rpm_sp

    rclpy.init()
    node = RPMPublisher()

    print("ROS publisher started")

    while rclpy.ok():
        node.publish_rpm(rpm_sp)
        time.sleep(0.05)   # 20 Hz

    node.destroy_node()
    rclpy.shutdown()

# ---------------- START ROS THREAD ----------------
ros_thread = threading.Thread(target=ros_loop)
ros_thread.daemon = True
ros_thread.start()

# ---------------- MAIN LOOP ----------------
while True:

    distances = []

    for lidar in lidars:
        try:
            d,_,_ = lidar.get_distance()
            distances.append(d)
        except:
            distances.append(0)

    if len(distances)<4:
        continue

    d_front,d_back,d_left,d_right = distances

# get yaw from bno/ phone
    yaw = yaw_phone

    if yaw>180:
        yaw-=360

    aligned_yaw = snap_yaw(yaw)
    yaw_error_align = (aligned_yaw - yaw + 180) % 360 - 180

    if abs(yaw_error_align) > 10:
        target_vx = 0
        target_vy = 0
        target_w = constrain(rotate_kp * yaw_error_align, -80, 80)

        print("Aligning to", aligned_yaw)
        time.sleep(0.02)
        continue

    yaw = snap_yaw(yaw)
    X,Y = compute_pose(d_front,d_back,d_left,d_right,yaw)

    # bot_x = X*math.cos(theta) - Y*math.sin(theta)
    # bot_y = X*math.sin(theta) + Y*math.cos(theta)
 
    # in cm
    bot_x = X/10
    bot_y = Y/10

    if bot_x<=0 or bot_y<=0:
        rpm_sp[:] = [0,0,0,0]
    else:

        # if abs(yaw)<0.5:
        #     yaw=0
        # theta = math.radians(yaw)
        
        # if abs(yaw)>YAW_TOL:
        #     w = constrain(rotate_kp*yaw,-80,80)
        # else:
        #     w = 0

        ex = target_x - bot_x
        ey = target_y - bot_y

        theta = math.radians(yaw)

        vx_cmd = math.cos(theta)*ex + math.sin(theta)*ey
        vy_cmd = -math.sin(theta)*ex + math.cos(theta)*ey

        target_vx = constrain(vx_cmd*speed_kp,-max_speed,max_speed)
        target_vy = constrain(vy_cmd*speed_kp,-max_speed,max_speed)

        # stop near target
        if math.sqrt(ex*ex + ey*ey) < 10:
            target_vx = 0
            target_vy = 0
        
        yaw_error = target_yaw - yaw
        yaw_error = (yaw_error + 180) % 360 - 180

        if abs(yaw_error) > YAW_TOL:
            w = constrain(rotate_kp * yaw_error, -80, 80)
        else:
            w = 0

        target_w = w
        if abs(yaw_error) > 20:
            target_vx = 0
            target_vy = 0

    print("Pose:",bot_x,bot_y)
    print("Target V:",target_vx,target_vy,target_w)
    print("RPM:",rpm_sp)
    print("yaw: ", yaw)
    print("---------------------")

    time.sleep(0.02)