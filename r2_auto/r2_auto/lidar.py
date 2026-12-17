# lidar_node.py
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
from YDLIDAR_SDM15_python.SDM15 import SDM15, BaudRate

class LidarNode(Node):
    def __init__(self):
        super().__init__('lidar_node')
        self.pub = self.create_publisher(Float32MultiArray, '/distances', 10)

        self.lidars = [
            SDM15("/dev/ttyUSB0", BaudRate.BAUD_460800),
            SDM15("/dev/ttyUSB1", BaudRate.BAUD_460800),
            SDM15("/dev/ttyUSB2", BaudRate.BAUD_460800),
            SDM15("/dev/ttyUSB3", BaudRate.BAUD_460800),
        ]

        for l in self.lidars:
            try:
                l.start_scan()
            except:
                pass

        self.timer = self.create_timer(0.02, self.loop)

    def loop(self):
        distances = []

        for l in self.lidars:
            try:
                d, _, _ = l.get_distance()
            except:
                d = 0.0
            distances.append(d)

        msg = Float32MultiArray()
        msg.data = distances
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = LidarNode()
    rclpy.spin(node)