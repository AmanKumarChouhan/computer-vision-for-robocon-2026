#!/usr/bin/env python3
"""
sim.py — Manual simulator for integrated_manual_maze.py

Publishes:
  /current_step      (Int32)
  /heading           (Int32)
  /box_detections    (Int32MultiArray)
  /move_cmd          (Bool)
  /pickup            (Bool)

Run alongside the maze node:
  Terminal 1:  ros2 run <pkg> integrated_manual_maze
  Terminal 2:  python3 sim.py
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32, Int32MultiArray, Bool

MENU = """
Commands:
  s <id>          — publish /current_step  (e.g. s 2)
  h <0-3>         — publish /heading       (0=N 1=E 2=S 3=W)
  d <l> <f> <r>   — publish /box_detections [left, front, right]
                      0=none  1=R1  2=R2  3=fake
  m               — publish /move_cmd True  (fire pending command)
  p               — publish /pickup True    (pick up box at target)
  q               — quit
"""

class Sim(Node):
    def __init__(self):
        super().__init__('maze_sim')
        self.step_pub  = self.create_publisher(Int32,         '/current_step',   10)
        self.head_pub  = self.create_publisher(Int32,         '/heading',        10)
        self.det_pub   = self.create_publisher(Int32MultiArray, '/box_detections', 10)
        self.move_pub  = self.create_publisher(Bool,          '/move_cmd',       10)
        self.pick_pub  = self.create_publisher(Bool,          '/pickup',         10)

    def pub_step(self, val):
        m = Int32(); m.data = val; self.step_pub.publish(m)
        print(f"  → /current_step = {val}")

    def pub_heading(self, val):
        m = Int32(); m.data = val; self.head_pub.publish(m)
        print(f"  → /heading = {val}  ({'NESW'[val]})")

    def pub_detections(self, l, f, r):
        m = Int32MultiArray(); m.data = [l, f, r]; self.det_pub.publish(m)
        print(f"  → /box_detections = [{l}, {f}, {r}]")

    def pub_move(self):
        m = Bool(); m.data = True; self.move_pub.publish(m)
        print("  → /move_cmd = True")

    def pub_pickup(self):
        m = Bool(); m.data = True; self.pick_pub.publish(m)
        print("  → /pickup = True")


def main():
    rclpy.init()
    node = Sim()
    print(MENU)

    try:
        while rclpy.ok():
            try:
                line = input("sim> ").strip()
            except EOFError:
                break
            if not line:
                continue

            parts = line.split()
            cmd = parts[0].lower()

            if cmd == 'q':
                break
            elif cmd == 's' and len(parts) == 2:
                node.pub_step(int(parts[1]))
            elif cmd == 'h' and len(parts) == 2:
                node.pub_heading(int(parts[1]))
            elif cmd == 'd' and len(parts) == 4:
                node.pub_detections(int(parts[1]), int(parts[2]), int(parts[3]))
            elif cmd == 'm':
                node.pub_move()
            elif cmd == 'p':
                node.pub_pickup()
            else:
                print(MENU)

    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()