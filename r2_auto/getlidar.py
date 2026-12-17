#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32

from YDLIDAR_SDM15_python.SDM15 import SDM15, BaudRate


class SDM15DualDistanceNode(Node):
    def __init__(self):
        super().__init__('sdm15_dual_distance_node')

        # ---------- Publishers ----------
        self.pub_left = self.create_publisher(
            Float32, 'sdm_16right', 10
        )

        self.pub_back = self.create_publisher(
            Float32, 'sdm_16back', 10
        )

        # ---------- LiDARs ----------
        self.lidar_left = SDM15("/dev/ttyUSB0", BaudRate.BAUD_460800)
        self.lidar_back = SDM15("/dev/ttyUSB1", BaudRate.BAUD_460800)
        
        self.init_lidar(self.lidar_left, "LEFT")
        self.init_lidar(self.lidar_back, "BACK")

        # ---------- Timer ----------
        self.timer = self.create_timer(0.1, self.publish_distances)

        self.get_logger().info("✅ Dual SDM15 LiDAR node started")

    def init_lidar(self, lidar, name):
        try:
            lidar.obtain_version_info()
            lidar.lidar_self_test()
            lidar.start_scan()
            self.get_logger().info(f"{name} LiDAR started")
        except Exception as e:
            self.get_logger().error(f"{name} LiDAR init failed: {e}")

    def publish_distances(self):
        # ----- LEFT -----
        try:
            dist_left, _, _ = self.lidar_left.get_distance()
            msg = Float32()
            msg.data = float(dist_left)
            self.pub_left.publish(msg)
        except Exception as e:
            self.get_logger().warn(f"LEFT LiDAR read failed: {e}")

        # ----- BACK -----
        try:
            dist_back, _, _ = self.lidar_back.get_distance()
            msg = Float32()
            msg.data = float(dist_back)
            self.pub_back.publish(msg)
        except Exception as e:
            self.get_logger().warn(f"BACK LiDAR read failed: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = SDM15DualDistanceNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()