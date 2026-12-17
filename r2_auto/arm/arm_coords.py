import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray

# ================= ROS NODE =================
class AnglePublisher(Node):
    def __init__(self):
        super().__init__('arm_angle_publisher')
        self.publisher_ = self.create_publisher(Int32MultiArray, 'arm_angles', 10)

    def publish_angles(self, t1, t2, s1, s2):
        msg = Int32MultiArray()
        msg.data = [
            -int(round(t1)),
            -int(round(t2)),
            int(round(s1)),
            int(round(s2))
        ]
        self.publisher_.publish(msg)
        self.get_logger().info(
            f"Published: t1={t1:.2f}, t2={t2:.2f}, s1={s1}, s2={s2}"
        )

# ================= INIT =================
rclpy.init()
ros_node = AnglePublisher()

# ================= PARAMETERS =================
L1 = 40.0
L2 = 25.0

# ================= HELPERS =================
def clamp(val, min_val, max_val):
    return max(min_val, min(max_val, val))

def is_valid_workspace(x, y):
    if not(-70 <= x <= 70 and -70 <= y <= 70):
        return False
    if (-70 <= x <= 0 and -70 <= y <= 0):
        return False
    if (0 <= x <= 70 and -70 <= y <= -30):
        return False
    return True

# ================= IK =================
def computeIK(x, y):
    r = np.sqrt(x*x + y*y)

    if r > (L1 + L2) or r < abs(L1 - L2):
        return None

    cos_t2 = (x*x + y*y - L1*L1 - L2*L2) / (2 * L1 * L2)
    cos_t2 = clamp(cos_t2, -1.0, 1.0)

    if x < 25:
        t2 = np.arccos(cos_t2)
    else:
        t2 = -np.arccos(cos_t2)

    k1 = L1 + L2 * np.cos(t2)
    k2 = L2 * np.sin(t2)

    t1 = np.arctan2(y, x) - np.arctan2(k2, k1)

    return t1, -t2
#0 65 60 95
#60 20 10 95
#48 290
#1 2
# ================= MAIN LOOP =================
try:
    while rclpy.ok():
        user_input = input("\nEnter x y s1 s2 (or 'q' to quit): ")

        if user_input.lower() == 'q':
            break

        try:
            x, y, s1, s2 = map(float, user_input.split())
        except:
            print("Invalid input format. Example: 30 20 90 90")
            continue

        if not is_valid_workspace(x, y):
            print("Invalid Workspace")
            continue

        result = computeIK(x, y)

        if result is None:
            print("Unreachable point")
            continue

        t1, t2 = result
        t1_deg = np.degrees(t1)
        t2_deg = np.degrees(t2)
        ros_node.publish_angles(t1_deg, -t2_deg, s1, s2)

        rclpy.spin_once(ros_node, timeout_sec=0.0)

except KeyboardInterrupt:
    pass

# ================= CLEANUP =================
ros_node.destroy_node()
rclpy.shutdown()