#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32, Int32MultiArray


class Simulator(Node):
    def __init__(self):
        super().__init__('simulator')
        self.step_pub = self.create_publisher(Int32, '/current_step', 10)
        self.heading_pub = self.create_publisher(Int32, '/heading', 10)
        self.detect_pub = self.create_publisher(Int32MultiArray, '/box_detections', 10)

        # -------- FIXED SCENARIO --------
        self.step_sequence = [
            2,   # start
            2,   # detect r1 at step 3
            5,   # move forward
            5,   # fake at step 8
            5,   # diagonal scan result
            4,   # detour
            7,   # forward
            10   # end row
        ]

        self.detect_sequence = [
            [0, 0, 0],   # step 2
            [0, 0, 1],   # r1 -> step 3 (RIGHT)
            [0, 0, 0],   # step 5 normal
            [0, 3, 0],   # fake -> step 8
            [1, 2, 0],   # diagonal: left=r1 -> step 9, front=r2 -> step 7
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0]
        ]

        self.heading = 0  # NORTH
        self.index = 0
        self.timer = self.create_timer(1.5, self.publish_data)

    def publish_data(self):
        if self.index >= len(self.step_sequence):
            return

        step = self.step_sequence[self.index]
        det = self.detect_sequence[self.index]

        # ---- STEP ----
        step_msg = Int32()
        step_msg.data = step
        self.step_pub.publish(step_msg)

        # ---- HEADING ----
        heading_msg = Int32()
        heading_msg.data = self.heading
        self.heading_pub.publish(heading_msg)

        # ---- DETECTION ----
        det_msg = Int32MultiArray()
        det_msg.data = det
        self.detect_pub.publish(det_msg)

        self.get_logger().info(f"STEP={step} DET={det}")
        self.index += 1


def main():
    rclpy.init()
    node = Simulator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()