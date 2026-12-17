import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Int32, Float32MultiArray
import re

rclpy.init()
node = Node('input_node')

pose_pub = node.create_publisher(String, '/target_pose', 10)
step_pub = node.create_publisher(Int32, '/target_step', 10)
gain_pub = node.create_publisher(Float32MultiArray, '/control_gains', 10)

try:
    while rclpy.ok():
        user_input = input(
            "Enter (x y yaw) OR step (s5) OR gains (g kpx kpy kr): "
        ).strip()

        # Clean input (handles commas + weird chars)
        user_input = user_input.replace(',', ' ').replace('\r', '')
        parts = user_input.split()

        # ---------------- POSE ----------------
        if len(parts) == 3:
            msg = String()
            msg.data = user_input
            pose_pub.publish(msg)
            print(f"Published pose → {user_input}")

        # ---------------- GAINS ----------------
        elif parts and parts[0] == "g":
            if len(parts) != 4:
                print("Format: g kp ki kd")
                continue

            try:
                kp = float(parts[1])
                ki = float(parts[2])
                kd = float(parts[3])

                msg = Float32MultiArray()
                msg.data = [kp, ki, kd]

                gain_pub.publish(msg)

                print(f"Published PID gains → Kp:{kp}, Ki:{ki}, Kd:{kd}")

            except ValueError as e:
                print("Invalid gain values:", e)

        # ---------------- STEP ----------------
        elif user_input.startswith("s") or user_input.isdigit():
            match = re.search(r'\d+', user_input)
            if match:
                step = int(match.group())
                msg = Int32()
                msg.data = step
                step_pub.publish(msg)
                print(f"Published step → {step}")
            else:
                print("Invalid step")

        else:
            print("Invalid input")

        # IMPORTANT: allow ROS to process
        rclpy.spin_once(node, timeout_sec=0)

except KeyboardInterrupt:
    print("\nShutting down...")

finally:
    node.destroy_node()
    rclpy.shutdown()