import numpy as np
import rclpy
from rclpy.node import Node

from std_msgs.msg import Int32MultiArray, String

import time
import threading


# ================= ROS NODE =================
class ArmController(Node):

    def __init__(self):
        super().__init__('arm_controller')

        # ================= PUBLISHERS =================
        self.arm_pub = self.create_publisher(
            Int32MultiArray,
            'arm_angles',
            10
        )

        self.state_pub = self.create_publisher(
            String,
            '/climb_state',
            10
        )

        # ================= SUBSCRIBERS =================
        self.climb_sub = self.create_subscription(
            String,
            '/climb_state',
            self.climb_callback,
            10
        )

        # ================= FLAGS =================
        self.sequence_running = False
        self.pick_armed = False
        # ================= PICK SEQUENCE =================
        # format:
        # [x, y, s1, s2, delay_after_step]

        self.pick_sequence = [

            [0, 65, 60, 140, 2.5],
            [0, 65, 60, 70, 1.5],
            [61,20, 10, 70,3.0],
            [51,20, 10, 70,2.0],

            # [64,11, 20, 110, 1.5]
        ]

        # delay before publishing idle
        self.final_idle_delay = 1.0

    # ==========================================================
    # CLIMB CALLBACK
    # ==========================================================

    # def climb_callback(self, msg):

    #     if msg.data == "pick" and not self.sequence_running:

    #         self.sequence_running = True

    #         self.get_logger().info("Starting PICK sequence")

    #         # self.run_pick_sequence()
    #         threading.Thread(
    #             target=self.run_pick_sequence,
    #             daemon=True
    #         ).start()

    #         self.sequence_running = False
    def climb_callback(self, msg):

        # ================= ARM PICK AFTER IDLE =================

        if msg.data == "idle":
            self.pick_armed = True
            return

        # ================= RUN ONLY FIRST PICK AFTER IDLE =================

        if (
            msg.data == "pick"
            and self.pick_armed
            and not self.sequence_running
        ):

            self.pick_armed = False
            self.sequence_running = True

            self.get_logger().info("Starting PICK sequence")

            threading.Thread(
                target=self.run_pick_sequence,
                daemon=True
            ).start()

    # ==========================================================
    # ARM PUBLISH
    # ==========================================================

    def publish_angles(self, t1, t2, s1, s2):

        msg = Int32MultiArray()

        msg.data = [
            -int(round(t1)),
            -int(round(t2)),
            int(round(s1)),
            int(round(s2))
        ]

        self.arm_pub.publish(msg)

        self.get_logger().info(
            f"Published: t1={t1:.2f}, "
            f"t2={t2:.2f}, "
            f"s1={s1}, s2={s2}"
        )

    # ==========================================================
    # PICK SEQUENCE
    # ==========================================================

    def run_pick_sequence(self):

        for step in self.pick_sequence:

            x, y, s1, s2, delay_time = step

            # ================= VALIDATE =================

            if not is_valid_workspace(x, y):

                self.get_logger().error(
                    f"Invalid workspace point: {x}, {y}"
                )
                continue

            result = computeIK(x, y)

            if result is None:

                self.get_logger().error(
                    f"Unreachable point: {x}, {y}"
                )
                continue

            # ================= IK =================

            t1, t2 = result

            t1_deg = np.degrees(t1)
            t2_deg = np.degrees(t2)

            # ================= PUBLISH =================

            self.publish_angles(
                t1_deg,
                -t2_deg,
                s1,
                s2
            )

            # ================= WAIT =================

            self.get_logger().info(
                f"Waiting {delay_time} sec"
            )

            time.sleep(delay_time)

        # ======================================================
        # FINAL DELAY
        # ======================================================

        time.sleep(self.final_idle_delay)

        # ======================================================
        # PUBLISH IDLE
        # ======================================================

        idle_msg = String()
        idle_msg.data = "idle"

        self.state_pub.publish(idle_msg)

        self.get_logger().info(
            "Pick sequence complete -> published idle"
        )
        self.sequence_running = False


# ================= PARAMETERS =================
L1 = 40.0
L2 = 25.0


# ================= HELPERS =================
def clamp(val, min_val, max_val):
    return max(min_val, min(max_val, val))


def is_valid_workspace(x, y):

    if not (-70 <= x <= 70 and -70 <= y <= 70):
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

    cos_t2 = (
        (x*x + y*y - L1*L1 - L2*L2)
        / (2 * L1 * L2)
    )

    cos_t2 = clamp(cos_t2, -1.0, 1.0)

    if x < 25:
        t2 = np.arccos(cos_t2)
    else:
        t2 = -np.arccos(cos_t2)

    k1 = L1 + L2 * np.cos(t2)
    k2 = L2 * np.sin(t2)

    t1 = (
        np.arctan2(y, x)
        - np.arctan2(k2, k1)
    )

    return t1, -t2


# ================= MAIN =================
def main(args=None):

    rclpy.init(args=args)

    node = ArmController()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    node.destroy_node()

    rclpy.shutdown()


if __name__ == '__main__':
    main()