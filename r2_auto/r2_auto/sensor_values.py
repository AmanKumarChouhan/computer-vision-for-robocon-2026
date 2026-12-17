#!/usr/bin/env python3

from YDLIDAR_SDM15_python.SDM15 import SDM15, BaudRate
import time
import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
from std_msgs.msg import Float32


class SensorPublisher(Node):
    def __init__(self):
        super().__init__('sensor_publisher')

        self.sensor_pub = self.create_publisher(
            Float32MultiArray, '/sensor_values', 10
        )

        self.create_subscription(
            Float32,
            '/yaw',
            self.bno_callback,
            10
        )

        self.lock = threading.Lock()
        self.distances = [0.0, 0.0, 0.0, 0.0]  # front, right, back, left
        self.yaw = 0.0

        self.lidars = [   
            
            SDM15("/dev/ttyUSB0", BaudRate.BAUD_460800),  # left - back                 # front  left
            SDM15("/dev/ttyUSB1" , BaudRate.BAUD_460800),  # right 
            None,
            # SDM15("/dev/ttyUSB3", BaudRate.BAUD_460800),  # back 
            None
            # SDM15("/dev/ttyUSB3", BaudRate.BAUD_460800),     
            # SDM15("/dev/port_A", BaudRate.BAUD_460800),
            # SDM15("/dev/port_B", BaudRate.BAUD_460800),
            # SDM15("/dev/port_C", BaudRate.BAUD_460800),
            # 0
            #SDM15("/dev/port_D", BaudRate.BAUD_460800),
        ]
        for i, lidar in enumerate(self.lidars):
            if lidar is None:
                continue
            try:
                lidar.obtain_version_info()
                lidar.lidar_self_test()
                lidar.start_scan()
                self.get_logger().info(f"LiDAR {i} started")
            except Exception as e:
                self.get_logger().warn(f"LiDAR {i} failed: {e}")

        for i, lidar in enumerate(self.lidars):
            if lidar is None:
                continue
            self._start_thread(lambda l=lidar, idx=i: self._lidar_loop(l, idx))

        # self._start_thread(self._phone_udp_loop)

        self.create_timer(0.1, self.publish_data)

        self.get_logger().info("Sensor Publisher Started")

    def _start_thread(self, target):
        t = threading.Thread(target=target, daemon=True)
        t.start()

    def _lidar_loop(self, lidar, idx):
        while True:
            try:
                d, _, _ = lidar.get_distance()
                if d is not None:
                    with self.lock:
                        self.distances[idx] = float(d)
            # except Exception as e:
                # self.get_logger().warn(f"LiDAR {idx} error: {e}")
            except Exception:
                pass
            time.sleep(0.01)

    # def _phone_udp_loop(self):
    #     sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    #     sock.bind(("0.0.0.0", 5005))

    #     self.get_logger().info("Listening for phone yaw...")

    #     last_time = time.time()

    #     while True:
    #         try:
    #             data, _ = sock.recvfrom(1024)
    #             line = data.decode(errors="ignore").strip()

    #             if "GYRO" in line.upper():
    #                 match = re.search(r'Z=([-\d.]+)', line)
    #                 if match:
    #                     gz = float(match.group(1))

    #                     now = time.time()
    #                     dt = now - last_time
    #                     last_time = now

    #                     with self.lock:
    #                         self.yaw = (self.yaw + gz * dt * 57.2958) % 360

    #         except Exception as e:
    #             self.get_logger().warn(f"UDP error: {e}")

    #         time.sleep(0.001)

    def bno_callback(self, msg):
        with self.lock:
            self.yaw = msg.data   # direct from Teensy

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


def main(args=None):
    rclpy.init(args=args)
    node = SensorPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

#sudo docker exec-it ros2_full_access bash