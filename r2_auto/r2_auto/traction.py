#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
import time
import threading

class RPMTester(Node):
    def __init__(self):
        super().__init__('rpm_tester')

        self.pub = self.create_publisher(Float32MultiArray, '/rpm_sp', 10)

        # run terminal input in separate thread
        threading.Thread(target=self.input_loop, daemon=True).start()

        self.get_logger().info("RPM Tester Ready (type 1 + Enter)")

    def publish_rpm(self, data):
        msg = Float32MultiArray()
        msg.data = data
        self.pub.publish(msg)
        self.get_logger().info(f"Published: {data}")

    # def input_loop(self):
    #     while True:
    #         cmd = input()

    #         if cmd.strip() == "1":
    #             self.get_logger().info("Trigger received")

    #             # 🔥 first command
    #             self.publish_rpm([0.0, 0.0, 0.0, 30.0])

    #             time.sleep(100)  # 250 ms

    #             # 🔥 second command
    #             self.publish_rpm([0.0, 0.0, 0.0, 0.0])

    def input_loop(self):
        while True:
            cmd = input()

            if cmd.strip() == "1":
                self.get_logger().info("Trigger received")

                start_time = time.time()

                # 🔥 publish continuously for 250 ms
                while time.time() - start_time < 0.2:
                    self.publish_rpm([0.0, 0.0, 0.0, -50.0])
                    time.sleep(0.02)   # 50 Hz (~same as your main loop)

                # 🔥 after 250 ms
                self.publish_rpm([0.0, 0.0, 0.0, 0.0])

def main(args=None):
    rclpy.init(args=args)
    node = RPMTester()
    rclpy.spin(node)

if __name__ == '__main__':
    main()