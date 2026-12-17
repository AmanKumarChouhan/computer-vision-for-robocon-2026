#LATEST CODE

#!/usr/bin/env python3

import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32, Int32MultiArray, Bool, String, Float32


class Command:
    NONE = "NONE"
    CLIMB = "up"
    DESCEND = "down"
    TURN_LEFT = "LEFT TURN"
    TURN_RIGHT = "RIGHT TURN"
    PICK_BOX_UP = "pickupplace"
    PICK_BOX_UP2 = "pickup"
    PICK_BOX_DOWN2 = "pickdownplace"
    PICK_BOX_DOWN = "pickdown"

    EXIT = "EXIT"
    ALIGNUP = "armalignup"
    ALIGNDOWN = "armaligndown"


steps = [
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9],
    [10, 11, 12]
]

HEIGHTS = [
    [400, 200, 400],
    [200, 400, 600],
    [400, 600, 400],
    [200, 400, 200]
]

BOX_NONE = 0
BOX_R1 = 1
BOX_R2 = 2
BOX_FAKE = 3

orientation_map = {
    0: ["N", "E", "S", "W"],
    1: ["E", "S", "W", "N"],
    2: ["S", "W", "N", "E"],
    3: ["W", "N", "E", "S"],
}


def find_position(step_id):
    for r in range(4):
        for c in range(3):
            if steps[r][c] == step_id:
                return r, c
    return None


def in_bounds(r, c):
    return 0 <= r < 4 and 0 <= c < 3


def get_neighbor(r, c, direction):
    if direction == "N":
        return r + 1, c
    if direction == "S":
        return r - 1, c
    if direction == "E":
        return r, c + 1
    if direction == "W":
        return r, c - 1


class Brain(Node):

    def __init__(self):
        super().__init__("brain")

        self.current_step = int(input("Enter 1/2/3: "))
        self.current_heading = 0
        self.yaw_ack_sent = True

        self.state = "ARRIVED_AT_STEP"
        self.step_processed = False

        self.waiting_for_ack = False
        self.last_climb_state = ""

        self.last_command = Command.NONE
        self.command_queue = []

        self.camera = [0, 0, 0]

        self.camera_samples = []
        self.required_samples = 200
        
        self.boxes_collected = 0

        self.step_map = [[0] * 3 for _ in range(4)]

        self.current_yaw = 0.0
        self.target_yaw = None
        self.yaw_tolerance = 2.0

        # __init__
        self.settle_delay = 7   # wait after arrival before trusting camera
        self.collect_window = 1.0   # then collect for this long
        self.collecting = False
        self.collect_start = None
        self.arrival_time = 0.0

        self.create_subscription(
            Float32,
            "/yaw",
            self.yaw_cb,
            10
        )
        self.target_yaw_pub = self.create_publisher(
            Float32,
            "/target_yaw",
            10
        )
        self.create_subscription(
            Int32MultiArray,
            "/box_detections",
            self.camera_cb,
            10
        )

        # self.create_subscription(
        #     Bool,
        #     "/command_result",
        #     self.command_result_cb,
        #     10
        # )
        self.create_subscription(
            String,
            "/climb_state",
            self.climb_state_cb,
            10
        )

        self.command_pub = self.create_publisher(
            String,
            "/climb_state",
            10
        )
        self.get_logger().info(
            f"START STEP={self.current_step}"
        )

        self.get_logger().info(
            f"START HEADING={self.current_heading}"
        )

    def get_majority_detection(self):

        left_counts = {}
        center_counts = {}
        right_counts = {}

        for l, c, r in self.camera_samples:

            left_counts[l] = left_counts.get(l, 0) + 1
            center_counts[c] = center_counts.get(c, 0) + 1
            right_counts[r] = right_counts.get(r, 0) + 1

        left = max(left_counts, key=left_counts.get)
        center = max(center_counts, key=center_counts.get)
        right = max(right_counts, key=right_counts.get)

        return [left, center, right]
    def get_pick_command(self, going_up: bool):
        """
        Choose pickup command based on whether one box is already collected.
        going_up = True  -> use pickup / pickupplace
        going_up = False -> use pickdown / pickdownplace
        """
        if going_up:
            return (
                Command.PICK_BOX_UP2      # "pickup"
                if self.boxes_collected == 1
                else Command.PICK_BOX_UP  # "pickupplace"
            )
        else:
            return (
                Command.PICK_BOX_DOWN     # "pickdown"
                if self.boxes_collected == 1
                else Command.PICK_BOX_DOWN2  # "pickdownplace"
            )
    def publish_target_yaw(self, delta_deg):

        self.target_yaw = (
            self.current_yaw + delta_deg
        ) % 360
        self.yaw_ack_sent = False

        msg = Float32()
        msg.data = self.target_yaw

        self.target_yaw_pub.publish(msg)

        self.get_logger().info(
            f"TARGET YAW = {self.target_yaw}"
        )

    def yaw_cb(self, msg):
        # print(self.yaw_ack_sent)
        self.current_yaw = msg.data

        if self.target_yaw is None:
            return

        error = abs(
            ((self.current_yaw - self.target_yaw + 180) % 360) - 180
        )

        if (
            error <= self.yaw_tolerance
            and not self.yaw_ack_sent
        ):

            self.get_logger().info(
                f"TARGET YAW REACHED: {self.current_yaw:.2f}"
            )

            self.yaw_ack_sent = True
            self.target_yaw = None

            if self.waiting_for_ack and self.last_command in (
                Command.TURN_LEFT, Command.TURN_RIGHT
            ):
                self.handle_ack()
            else:
                idle_msg = String()
                idle_msg.data = "idle"
                self.command_pub.publish(idle_msg)
    def camera_cb(self, msg):
        if self.current_heading != 0:
            return

        if len(msg.data) != 3:
            return

        if self.state != "ARRIVED_AT_STEP":
            return

        if self.step_processed:
            return

        now = time.time()

        # Still in settle period — ignore
        if not self.collecting:
            if now - self.arrival_time < self.settle_delay:
                return
            # settle period over, start collecting
            self.collecting = True
            self.collect_start = now
            self.camera_samples.clear()

        self.camera_samples.append(list(msg.data))

        if now - self.collect_start < self.collect_window:
            return

        # Collection window done — compute majority and proceed
        if not self.camera_samples:
            return  # nothing collected, bail (shouldn't normally happen)

        self.camera = self.get_majority_detection()
        self.camera_samples.clear()
        self.collecting = False

        self.update_map()

        self.step_processed = True
        self.state = "HANDLE_R2"

        self.process_state()

    def process_state(self):

        if self.waiting_for_ack:
            return

        if self.state == "HANDLE_R2":
            self.handle_r2()
            return

        if self.state == "CHOOSE_MOVE":
            self.choose_move()
            return

    def build_visible(self):

        pos = find_position(self.current_step)
        if pos is None:
            return {}

        r, c = pos
        dirs = orientation_map[self.current_heading]

        visible = {}

        for name, direction in {
            "front": dirs[0],
            "right": dirs[1],
            "left": dirs[3]
        }.items():

            nr, nc = get_neighbor(r, c, direction)

            if in_bounds(nr, nc):
                visible[name] = {
                    "box": self.step_map[nr][nc],
                    "step": steps[nr][nc],
                    "row": nr,
                    "col": nc
                }
            else:
                visible[name] = None

        return visible

    def handle_r2(self):

        visible = self.build_visible()

        for side in ["right", "front", "left"]:

            if visible.get(side) is None:
                continue

            if visible[side]["box"] != BOX_R2:
                continue

            target_row = visible[side]["row"]
            target_col = visible[side]["col"]

            current_pos = find_position(self.current_step)
            r1, c1 = current_pos

            current_h = HEIGHTS[r1][c1]
            target_h = HEIGHTS[target_row][target_col]

            # pickup_cmd = (
            #     Command.PICK_BOX_UP
            #     if target_h >= current_h
            #     else Command.PICK_BOX_DOWN
            # )

            if target_h >= current_h:
                align_cmd = Command.ALIGNUP
                pickup_cmd = self.get_pick_command(going_up=True)
            else:
                align_cmd = Command.ALIGNDOWN
                pickup_cmd = self.get_pick_command(going_up=False)

            if side == "left":
                sequence = [align_cmd, pickup_cmd]

            elif side == "front":
                sequence = [
                    Command.TURN_RIGHT,
                    align_cmd,
                    pickup_cmd,
                    Command.TURN_LEFT
                ]

            else:
                sequence = [
                    Command.TURN_RIGHT,
                    Command.TURN_RIGHT,
                    align_cmd,
                    pickup_cmd,
                    Command.TURN_LEFT,
                    Command.TURN_LEFT
                ]

            self.step_map[target_row][target_col] = BOX_NONE

            self.get_logger().info(
                f"PICKING R2 ON {side.upper()}"
            )

            self.get_logger().info(
                f"SEQUENCE = {sequence}"
            )

            self.command_queue = sequence
            self.send_command(self.command_queue.pop(0))
            return

        self.state = "CHOOSE_MOVE"
        self.process_state()

    def choose_move(self):
        
        #EXIT LOGIC
        if self.current_step == 10:
            self.get_logger().info("Exit Step 10")
            self.command_queue = [
                Command.TURN_LEFT,
                Command.TURN_LEFT,
                Command.DESCEND,
                Command.EXIT
            ]
            self.send_command(self.command_queue.pop(0))
            return

        if self.current_step == 12:
            self.get_logger().info("Exit Step 12")
            self.command_queue = [
                Command.TURN_LEFT,
                Command.TURN_LEFT,
                Command.DESCEND,
                Command.EXIT
            ]
            self.send_command(self.command_queue.pop(0))
            return
        if self.current_step == 11:
            left_exit= self.step_map[3][0]
            right_exit= self.step_map[3][2]
            if left_exit == BOX_NONE:
                self.get_logger().info(
                "MOVING TO EXIT STEP 10"
            )

                self.command_queue = [
                    Command.TURN_LEFT,
                    Command.DESCEND,
                    Command.TURN_RIGHT
                ]

                self.send_command(
                    self.command_queue.pop(0)
                )

                return
            if right_exit == BOX_NONE:
                self.get_logger().info("Moving to Exit Step 12")
                self.command_queue = [
                    Command.TURN_RIGHT,
                    Command.DESCEND,
                    Command.TURN_LEFT
                ]
                self.send_command(self.command_queue.pop(0))
                
                return
            else:
                self.get_logger().info("Stuck at exit")
                


        pos = find_position(self.current_step)
        r, c = pos

        visible = self.build_visible()

        valid_dirs = []

        for side in ["front", "left", "right"]:

            if visible.get(side) is None:
                continue

            if visible[side]["box"] != BOX_NONE:
                continue

            valid_dirs.append(side)

        chosen = None

        if "front" in valid_dirs:
            chosen = "front"

        elif c == 0 and "right" in valid_dirs:
            chosen = "right"

        elif c == 2 and "left" in valid_dirs:
            chosen = "left"

        elif "left" in valid_dirs:
            chosen = "left"

        elif "right" in valid_dirs:
            chosen = "right"

        if chosen is None:

            if self.current_step in [10, 11, 12]:
                self.send_command(Command.EXIT)
            else:
                self.get_logger().info("STUCK")

            return

        if chosen == "front":
            move_dir = orientation_map[self.current_heading][0]

        elif chosen == "left":
            move_dir = orientation_map[self.current_heading][3]

        else:
            move_dir = orientation_map[self.current_heading][1]

        self.get_logger().info(
            f"VALID DIRS = {valid_dirs}"
        )

        self.get_logger().info(
            f"CHOSEN DIR = {chosen}"
        )

        nr, nc = get_neighbor(r, c, move_dir)

        current_h = HEIGHTS[r][c]
        target_h = HEIGHTS[nr][nc]

        # move_cmd = (
        #     Command.CLIMB
        #     if target_h >= current_h
        #     else Command.DESCEND
        # )

        # if chosen == "front":
        #     sequence = [move_cmd]

        # elif chosen == "left":
        #     sequence = [
        #         Command.TURN_LEFT,
        #         move_cmd,
        #         Command.TURN_RIGHT
        #     ]

        # else:
        #     sequence = [
        #         Command.TURN_RIGHT,
        #         move_cmd,
        #         Command.TURN_LEFT
        #     ]

        if target_h >= current_h:

            move_cmd = Command.CLIMB

            if chosen == "front":

                sequence = [move_cmd]

            elif chosen == "left":

                sequence = [
                    Command.TURN_LEFT,
                    move_cmd,
                    Command.TURN_RIGHT
                ]

            else:

                sequence = [
                    Command.TURN_RIGHT,
                    move_cmd,
                    Command.TURN_LEFT
                ]

        else:

            move_cmd = Command.DESCEND

            if chosen == "front":

                sequence = [
                    Command.TURN_LEFT,
                    Command.TURN_LEFT,
                    move_cmd,
                    Command.TURN_LEFT,
                    Command.TURN_LEFT
                ]

            elif chosen == "left":

                sequence = [
                    Command.TURN_LEFT,
                    Command.TURN_LEFT,
                    Command.TURN_LEFT,
                    move_cmd,
                    Command.TURN_RIGHT
                ]

            else:

                sequence = [
                    Command.TURN_RIGHT,
                    Command.TURN_RIGHT,
                    Command.TURN_RIGHT,
                    move_cmd,
                    Command.TURN_LEFT
                ]

        self.command_queue = sequence
        self.send_command(self.command_queue.pop(0))

    def face_north(self):

        if self.current_heading == 0:
            return True

        if self.current_heading == 1:
            self.send_command(Command.TURN_LEFT)
            return False

        if self.current_heading == 2:
            self.send_command(Command.TURN_LEFT)
            return False

        if self.current_heading == 3:
            self.send_command(Command.TURN_RIGHT)
            return False

    # def send_command(self, cmd):

    #     msg = String()
    #     msg.data = cmd

    #     self.get_logger().info(
    #         f"SEND CMD = {cmd}"
    #     )

    #     self.command_pub.publish(msg)

    #     self.last_command = cmd
    #     self.waiting_for_ack = True
    def yaw_ok(self):
        if self.target_yaw is None:
            return True

        error = abs(
            ((self.current_yaw - self.target_yaw + 180) % 360) - 180
        )

        return error <= self.yaw_tolerance
    
    def send_command(self, cmd):
        self.get_logger().info(
            f"ATTEMPTING CMD {cmd}"
        )
        if not self.yaw_ok():
            self.get_logger().warn(
                "Waiting for yaw alignment"
            )
            return
        self.last_command = cmd
        self.waiting_for_ack = True

        if cmd == Command.TURN_LEFT:
            self.last_climb_state = "turning"
            self.publish_target_yaw(-90)

            return

        if cmd == Command.TURN_RIGHT:
            self.last_climb_state = "turning"
            self.publish_target_yaw(90)

            return

        msg = String()
        msg.data = cmd

        self.command_pub.publish(msg)

        self.get_logger().info(
            f"SEND CMD = {cmd}"
        )
        
    def climb_state_cb(self, msg):

        new_state = msg.data

        if (
            self.waiting_for_ack and
            new_state == "idle" and
            self.last_climb_state != "idle"
        ):

            self.handle_ack()

        self.last_climb_state = new_state

    def handle_ack(self):

        self.get_logger().info(
            f"ACK CMD = {self.last_command}"
        )

        self.update_position()

        self.waiting_for_ack = False

        if self.command_queue:

            self.send_command(
                self.command_queue.pop(0)
            )

            return

        if not self.face_north():
            return

        self.process_state()


    def update_position(self):

        if self.last_command == Command.TURN_LEFT:
            self.current_heading = (self.current_heading - 1) % 4
            return

        if self.last_command == Command.TURN_RIGHT:
            self.current_heading = (self.current_heading + 1) % 4
            return

        if self.last_command in (
            Command.PICK_BOX_UP,     # pickupplace
            Command.PICK_BOX_UP2,    # pickup
            Command.PICK_BOX_DOWN,   # pickdown
            Command.PICK_BOX_DOWN2 
        ):
            self.boxes_collected += 1
            self.get_logger().info(
                f"BOX PICKED. TOTAL={self.boxes_collected}"
            )
            return

        if self.last_command in (
            Command.CLIMB,
            Command.DESCEND
        ):
            self.get_logger().info(
                f"MOVED TO STEP {self.current_step}"
            )

            self.get_logger().info(
                f"HEADING {self.current_heading}"
            )

            r, c = find_position(self.current_step)

            if self.last_command == Command.DESCEND:
                back_heading = (self.current_heading + 2) % 4
                front_dir = orientation_map[back_heading][0]
            else:
                front_dir = orientation_map[self.current_heading][0]

            nr, nc = get_neighbor(r, c, front_dir)

            if in_bounds(nr, nc):
                self.current_step = steps[nr][nc]

            self.state = "ARRIVED_AT_STEP"
            self.step_processed = False
            self.camera_samples.clear()
            self.arrival_time = time.time()
            self.collecting = False
            self.collect_start = None

    def print_map(self):

        self.get_logger().info("=== STEP MAP ===")

        for r in range(3, -1, -1):
            self.get_logger().info(
                str(self.step_map[r])
            )

    def update_map(self):

        pos = find_position(self.current_step)
        if pos is None:
            return

        r, c = pos

        dirs = orientation_map[self.current_heading]

        left, center, right = self.camera

        mapping = [
            (center, dirs[0]),
            (right, dirs[1]),
            (left, dirs[3])
        ]

        for value, direction in mapping:

            if value == 0:
                continue

            nr, nc = get_neighbor(r, c, direction)

            if not in_bounds(nr, nc):
                continue

            if self.step_map[nr][nc] == BOX_NONE:
                self.step_map[nr][nc] = value
        self.get_logger().info(
            f"MAP UPDATED @ Step={self.current_step}"
        )
        self.print_map()


def main(args=None):

    rclpy.init(args=args)

    node = Brain()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()