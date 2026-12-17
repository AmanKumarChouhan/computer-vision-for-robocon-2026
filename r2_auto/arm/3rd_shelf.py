import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray
import time


class ArmSequencePublisher(Node):

    def __init__(self):
        super().__init__('arm_sequence_publisher')

        self.publisher_ = self.create_publisher(
            Int32MultiArray,
            '/arm_angles',
            10
        )

        # =========================
        # SEQUENCE FORMAT:
        # ([values], delay_in_seconds)
        # =========================
        self.sequence = [
            ([0, 0, 80, 80], 0.5),
            ([-30, 0, 80, 80], 4),
            ([-30, 0, 80, 130], 1),
            ([0, 0, 60, 130], 3),
            # ([30, 40, 80, 110], 1.5),
            # ([0, 0, 60, 130], 5),
        ]

        self.run_sequence()

    def publish_angles(self, angles):
        msg = Int32MultiArray()
        msg.data = angles

        self.publisher_.publish(msg)
        self.get_logger().info(f'Published: {angles}')

    def run_sequence(self):

        while rclpy.ok():

            for angles, delay_time in self.sequence:

                self.publish_angles(angles)

                time.sleep(delay_time)


def main(args=None):

    rclpy.init(args=args)

    node = ArmSequencePublisher()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()