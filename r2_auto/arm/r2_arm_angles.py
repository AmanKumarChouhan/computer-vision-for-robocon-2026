import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray
from matplotlib.widgets import Slider
# ================= ROS NODE =================
class AnglePublisher(Node):
    def __init__(self):
        super().__init__('arm_angle_publisher')
        self.publisher_ = self.create_publisher(Int32MultiArray, 'arm_angles', 10)

    def publish_angles(self, t1, t2, s1, s2):
        msg = Int32MultiArray()
        msg.data = [
            int(round(t1)),
            int(round(t2)),
            int(round(s1)),
            int(round(s2))
        ]
        self.publisher_.publish(msg)
        self.get_logger().info(f"Published: t1={t1:.2f}, t2={t2:.2f}, {s1},{s2}")


# ================= INIT ROS =================
rclpy.init()
ros_node = AnglePublisher()

# ================= PARAMETERS =================
L1 = 40.0
L2 = 25.0

theta1 = 0
theta2 = 0

target_theta1 = 0
target_theta2 = 0

moving = False

# ================= WORKSPACE =================
def is_valid_workspace(x,y):
    if not(-70 <= x <= 70 and -70 <= y <=70):
        return False
    if (-70<=x<=0 and -70<=y<=0):
        return False
    if(0<=x<=70 and -70<=y<=-30):
        return False
    return True

# ================= COLLISION =================
def line_hits_invalid(xa, ya, xb, yb):
    steps = 20
    for i in range(steps + 1):
        t = i / steps
        x = xa + t * (xb - xa)
        y = ya + t * (yb - ya)

        if not is_valid_workspace(x, y):
            return True
    return False

def arm_hits_invalid(t1, t2):
    x1, y1, x2, y2 = forward_kinematics(t1, t2)

    if line_hits_invalid(0, 0, x1, y1):
        return True

    if line_hits_invalid(x1, y1, x2, y2):
        return True

    return False

# ================= CLAMP =================
def clamp(val, min_val, max_val):
    return max(min_val, min(max_val, val))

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

    return t1, t2

# ================= FK =================
def forward_kinematics(t1, t2):
    x1 = L1 * np.cos(t1)
    y1 = L1 * np.sin(t1)
    x2 = x1 + L2 * np.cos(t1 + t2)
    y2 = y1 + L2 * np.sin(t1 + t2)
    return x1, y1, x2, y2

# ================= PLOT =================
fig, ax = plt.subplots()
# Adjust layout to fit sliders
plt.subplots_adjust(bottom=0.25)

# Slider axes
ax_s1 = plt.axes([0.2, 0.1, 0.6, 0.03])
ax_s2 = plt.axes([0.2, 0.05, 0.6, 0.03])

# Sliders
slider_s1 = Slider(ax_s1, 'S1', 0, 180, valinit=90)
slider_s2 = Slider(ax_s2, 'S2', 0, 180, valinit=90)
ax.set_xlim(-70, 70)
ax.set_ylim(-70, 70)
ax.set_aspect('equal')
ax.grid()

line, = ax.plot([], [], marker='o', linewidth=3)
target_point, = ax.plot([], [], 'rx')
angle_text = ax.text(-65, 60, "", fontsize=12)

# ================= UPDATE ARM =================
def update_arm(t1, t2):
    x1, y1, x2, y2 = forward_kinematics(t1, t2)
    line.set_data([0, x1, x2], [0, y1, y2])
    angle_text.set_text(
        f"Joint1: {np.degrees(t1):.2f}°\nJoint2: {np.degrees(t2):.2f}°"
    )

# ================= ANIMATION =================
def update(frame):
    global theta1, theta2, moving

    if moving:
        alpha = 0.1
        theta1 += alpha * (target_theta1 - theta1)
        theta2 += alpha * (target_theta2 - theta2)

        if abs(theta1 - target_theta1) < 0.001 and abs(theta2 - target_theta2) < 0.001:
            theta1 = target_theta1
            theta2 = target_theta2
            moving = False

    update_arm(theta1, theta2)
    rclpy.spin_once(ros_node, timeout_sec=0.0)
    return line, target_point

# ================= CLICK =================
def onclick(event):
    global target_theta1, target_theta2, moving

    if event.xdata is None or event.ydata is None:
        return
    
    x = event.xdata
    y = event.ydata

    if not(is_valid_workspace(x,y)):
        print("Invalid Workspace")
        return

    result = computeIK(x, y)

    if result is None:
        print("Unreachable")
        return

    target_theta1, target_theta2 = result

    t1_deg = np.degrees(target_theta1)
    t2_deg = np.degrees(target_theta2)

    s1 = slider_s1.val
    s2 = slider_s2.val

    ros_node.publish_angles(t1_deg, -t2_deg, s1, s2)

    print(f"Published: {t1_deg:.2f}, {-t2_deg:.2f}")
    print("------------------------")

    moving = True
    target_point.set_data([event.xdata], [event.ydata])

# ================= INIT =================
fig.canvas.mpl_connect('button_press_event', onclick)
ani = FuncAnimation(fig, update, interval=30)

plt.title("ROS2 Arm Control (Topic Publishing)")
plt.show()