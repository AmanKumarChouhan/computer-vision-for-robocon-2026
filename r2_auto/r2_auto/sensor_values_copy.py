#!/usr/bin/env python3

from YDLIDAR_SDM15_python.SDM15 import SDM15, BaudRate
import time
import threading
import socket
import re

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray


class SensorPublisher(Node):
    def __init__(self):
        self.running = True
        self.threads = []
        super().__init__('sensor_publisher')

        self.sensor_pub = self.create_publisher(
            Float32MultiArray, '/sensor_values', 10
        )

        self.lock = threading.Lock()
        self.distances = [0.0, 0.0, 0.0, 0.0]  # front, right, back, left
        self.yaw = 0.0

        self.lidars = [
            SDM15("/dev/ttyUSB3", BaudRate.BAUD_460800),  # front
            SDM15("/dev/ttyUSB0", BaudRate.BAUD_460800),  # right
            SDM15("/dev/ttyUSB2", BaudRate.BAUD_460800),  # back
            SDM15("/dev/ttyUSB1", BaudRate.BAUD_460800),  # left
        ]

        for i, lidar in enumerate(self.lidars):
            try:
                lidar.obtain_version_info()
                lidar.lidar_self_test()
                lidar.start_scan()
                self.get_logger().info(f"LiDAR {i} started")
            except Exception as e:
                self.get_logger().warn(f"LiDAR {i} failed: {e}")

        for i, lidar in enumerate(self.lidars):
            self._start_thread(lambda l=lidar, idx=i: self._lidar_loop(l, idx))

        self._start_thread(self._phone_udp_loop)

        self.create_timer(0.1, self.publish_data)

        self.get_logger().info("Sensor Publisher Started")

    def _start_thread(self, target):
        t = threading.Thread(target=target)
        t.start()
        self.threads.append(t)

    def _lidar_loop(self, lidar, idx):
        while self.running:
            try:
                if not self.running:
                    break
                d, _, _ = lidar.get_distance()
                if d is not None:
                    with self.lock:
                        self.distances[idx] = float(d)
            except Exception as e:
                self.get_logger().warn(f"LiDAR {idx} error: {e}")
            time.sleep(0.01)

    def _phone_udp_loop(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("0.0.0.0", 5005))
        sock.settimeout(0.1)
        self.get_logger().info("Listening for phone yaw...")

        last_time = time.time()

        while self.running:
            try:
                data, _ = sock.recvfrom(1024)
                line = data.decode(errors="ignore").strip()

                if "GYRO" in line.upper():
                    match = re.search(r'Z=([-\d.]+)', line)
                    if match:
                        gz = float(match.group(1))

                        now = time.time()
                        dt = now - last_time
                        last_time = now

                        with self.lock:
                            self.yaw = (self.yaw + gz * dt * 57.2958) % 360
            except socket.timeout:
                continue
            except Exception as e:
                self.get_logger().warn(f"UDP error: {e}")

            time.sleep(0.001)

    def publish_data(self):
        msg = Float32MultiArray()

        with self.lock:
            front  = self.distances[0]
            right  = self.distances[1]
            back   = self.distances[2]
            left   = self.distances[3]
            yaw    = self.yaw

        msg.data = [front, right, back, left, yaw]
        print(msg)

        self.sensor_pub.publish(msg)

    def shutdown_lidars(self):
        self.get_logger().info("Shutting down LiDARs...")

        self.running = False

        # wait for threads to stop
        for i, t in enumerate(self.threads):
            t.join(timeout=1)
            if t.is_alive():
                self.get_logger().warn(f"Thread {i} did not exit cleanly")
        time.sleep(0.2)  # give extra buffer before closing serial
            
        for i, lidar in enumerate(self.lidars):
            try:
                self.get_logger().info(f"Stopping LiDAR {i}...")
                lidar.stop_scan()
                lidar.ser.close()
                time.sleep(0.1)
                
            except Exception as e:
                self.get_logger().warn(f"Error shutting LiDAR {i}: {e}")

        self.get_logger().info("All LiDARs shut down cleanly")

def main(args=None):
    rclpy.init(args=args)
    node = SensorPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown_lidars()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()