import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray


class RPMPublisher(Node):

    def __init__(self):
        super().__init__('rpm_publisher')

        # Publisher
        self.publisher_ = self.create_publisher(
            Int32MultiArray,
            '/rpm_sp',   # MUST match Teensy
            10
        )

        # Timer (10 Hz)
        self.timer = self.create_timer(0.1, self.publish_rpm)

        self.get_logger().info("RPM Publisher Started")

    def publish_rpm(self):
        msg = Int32MultiArray()

        # -------- YOUR RPM VALUES --------
        rpm1 = 100
        rpm2 = 200
        rpm3 = 300
        rpm4 = 400

        msg.data = [rpm1, rpm2, rpm3, rpm4]

        self.publisher_.publish(msg)

        self.get_logger().info(f'Publishing: {msg.data}')


def main(args=None):
    rclpy.init(args=args)

    node = RPMPublisher()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()