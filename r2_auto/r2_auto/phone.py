# yaw_node.py
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32
import socket, time, re

class YawNode(Node):
    def __init__(self):
        super().__init__('yaw_node')
        self.pub = self.create_publisher(Float32, '/yaw', 10)

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", 5005))
        self.sock.settimeout(0.05)

        self.yaw = 0.0
        self.last_time = time.time()

        self.timer = self.create_timer(0.02, self.loop)

    def loop(self):
        try:
            data, _ = self.sock.recvfrom(1024)
            line = data.decode(errors="ignore")

            match = re.search(r'Z=([-\d.]+)', line)
            if match:
                gz = float(match.group(1))

                now = time.time()
                dt = now - self.last_time
                self.last_time = now

                dt = min(dt, 0.1)  # safety

                self.yaw = (self.yaw + gz * dt * 57.2958) % 360

        except:
            pass

        msg = Float32()
        msg.data = self.yaw
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = YawNode()
    rclpy.spin(node)