#!/usr/bin/env python3
"""
Jetson Commander Node
─────────────────────
Subscribes to:
    /joy        (sensor_msgs/Joy)        — PS4 controller via joy_node
    /moving     (std_msgs/Bool)          — encoder-based moving flag from Teensy
    /distances  (std_msgs/Int32MultiArray) — 6 ultrasonic distances from sensor Teensy

Publishes:
    /joy_cmd        (std_msgs/Float32MultiArray) — [x, y, w, right_y] for omni+TRX mixing
    /climber_target (std_msgs/Float32MultiArray) — [target_f, target_b] PID setpoints
    /servo_cmd      (std_msgs/Int32MultiArray)   — [shaft_angle, grip_angle]
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, Int32MultiArray, Bool,Float32, String
import time
class JetsonCommander(Node):
    def __init__(self):
        super().__init__('jetson_commander')

        # ── Publishers ──────────────────────────────────────────────
        self.pub_joy_cmd = self.create_publisher(Float32MultiArray, '/rpm_sp', 10)
        self.pub_climber = self.create_publisher(Float32MultiArray, '/climber_target', 10)
        self.pub_servo = self.create_publisher(Int32MultiArray, '/servo_cmd', 10)
        self.create_subscription(Float32, '/target_yaw', self.target_yaw_cb, 10)
        self.create_subscription(String, '/climb_state', self.climb_state_cb, 10)

        self.pub_climb_state = self.create_publisher(String, '/climb_state', 10)

        # ── Subscribers ─────────────────────────────────────────────
        self.create_subscription(Bool, '/moving', self.moving_cb, 10)
        self.create_subscription(Int32MultiArray, '/distances', self.distances_cb, 10)
        self.create_subscription(Float32, '/yaw', self.yaw_cb, 10)
        # ── Timer for state machine (50 Hz) ─────────────────────────
        self.create_timer(0.02, self.tick)

        # ── Joy state ───────────────────────────────────────────────
        self.x = 0.0
        self.y = 0.0
        self.w = 0.0
        self.right_y = 0.0
        self.ba_timer_start = None
        self.ba_delay = 0.3
        # ── Yaw control ───────────────────────────────────────────
        self.current_yaw = 0.0
        self.target_yaw = 0.0
        self.climb_state = "idle"
        self.yaw_tolerance = 2.0   # degrees
        self.yaw_lock = False
        self.KP_YAW = 4  # tune later
        self.climb_active = False   
        self.climb_start_time = 0.0
        self.prev_target_f_high = False
        self.motion_locked = False
        self.initial_alignment_done = False
        # ── PS4 D-pad / button mapping ──────────────────────────────
        # Adjust these indices to match your joy_node output.
        # Run `ros2 topic echo /joy` and press buttons to find yours.
        self.AXIS_LEFT_X = 0    # left stick X  → strafe (x)
        self.AXIS_LEFT_Y = 1    # left stick Y  → forward (y)
        self.AXIS_RIGHT_X = 2   # right stick X → rotation (w)
        self.AXIS_RIGHT_Y = 5   # right stick Y → TRX drive (right_y)
        self.AXIS_L2 = 3   # confirm with /joy echo
        self.AXIS_R2 = 4
        # D-pad axes (hat)
        self.AXIS_DPAD_Y = 7    # D-pad up/down (1.0 = up, -1.0 = down)
        self.AXIS_DPAD_X = 6    # D-pad left/right

        # Buttons — adjust indices to your controller
        self.BTN_TRIANGLE = 3   # used for f/b/bo selection
        self.BTN_CROSS = 1
        self.BTN_CIRCLE = 2
        self.BTN_SQUARE = 0
        self.BTN_L1 = 4
        self.BTN_R1 = 5

        # ── Climber targets ─────────────────────────────────────────
        self.target_f = -0.1
        self.target_b = -0.1

        # ── f/b/bo selection (front, back, both climbers) ───────────
        self.f = False
        self.b = False
        self.bo = False

        # ── Servo angles ────────────────────────────────────────────
        self.shaft_angle = 90
        self.grip_angle = 90

        # ── State machine ───────────────────────────────────────────
        self.goup = False
        self.godown = False
        self.fr = False
        self.m = False
        self.ba = False
        self.uu = False
        self.moving = False
        self.c = 0

        # ── Distances from sensor Teensy ────────────────────────────
        self.NUM_SENSORS = 6
        self.distances = [0] * self.NUM_SENSORS

        # ── Previous button states for edge detection ───────────────
        self.prev_buttons = []

        self.get_logger().info('Jetson Commander started')

    # ─────────────────────────────────────────────────────────────────
    # Callbacks
    # ─────────────────────────────────────────────────────────────────
    def target_yaw_cb(self, msg):
        self.target_yaw = msg.data

    def climb_state_cb(self, msg):
        self.climb_state = msg.data
    def moving_cb(self, msg: Bool):
        self.moving = msg.data
    def yaw_cb(self, msg):
        self.current_yaw = msg.data

    def distances_cb(self, msg: Int32MultiArray):
        for i in range(min(len(msg.data), self.NUM_SENSORS)):
            self.distances[i] = msg.data[i]

    def _reset_state_flags(self):
        self.fr = False
        self.m = False
        self.ba = False
        self.uu = False
        self.moving = False
        self.c = 0

    def states(self):
        """
        Auto climb state machine.
        When active, overrides y / joy_cmd and sets climber targets
        based on distance sensor readings.
        """
        d = self.distances

        if not (self.goup or self.godown):
            return

        # During auto-climb, joystick still controls x and w,
        # but y is overridden by the state machine.

        # ── GO DOWN ─────────────────────────────────────────────────
        if self.godown and not self.goup:
            if d[0] < 15 and d[2] < 15 and d[3] < 15 and d[5] < 15:
                self.fr = True
                self.c = 0
                if not self.uu:
                    self.y = -20.0
                    self.right_y =-30.0
                else:
                    self.y = 0.0
                    self.right_y = 0.0
                    self.godown = False

            elif d[0] < 15 and d[2] < 15 and d[3] > 15 and d[5] > 15:
                self.uu = True
                if self.moving:
                    self.c += 1
                if not self.moving and self.c > 0:
                    self.y = -20.0
                    self.right_y = -30.0
                else:
                    self.y = 0.0
                    self.right_y = 0.0

            elif (d[0] < 15 and d[1] > 15 and d[2] > 15
                  and d[3] > 15 and d[5] > 15):
                self.m = True
                if not self.moving and self.target_f == 1.0:
                    self.y = -20.0
                    self.right_y = -60.0
                else:
                    self.y = 0.0
                    self.right_y = -50.0

            elif d[0] > 15 and d[2] > 15 and d[3] > 15 and d[5] > 15:

                if self.ba_timer_start is None:
                    self.ba_timer_start = time.time()

                elif time.time() - self.ba_timer_start >= self.ba_delay:
                    self.ba = True
            else:
                self.ba_timer_start = None

            # Climber target logic for godown
            if self.fr and not self.uu and not self.m and not self.ba:
                self.target_f = -0.1
                self.target_b = -0.1
            if self.fr and self.uu and not self.m and not self.ba:
                self.target_b = 1.0
                self.target_f = -0.1
            elif self.fr and self.uu and self.m and not self.ba:
                self.target_f = 1.0
                self.target_b = 1.0
            elif self.fr and self.m and self.uu and self.ba:
                self.target_f = -0.1
                self.target_b = -0.1

        # ── GO UP ───────────────────────────────────────────────────
        elif self.goup and not self.godown:
            if d[0] < 15 and d[2] < 15 and d[3] < 15 and d[5] < 15:
                self.fr = True
                if self.uu:
                    self.y = 0.0
                    self.right_y = 0.0
                    self.target_f = -0.1
                    self.target_b = -0.1
                    self.goup = False

            if d[0] > 15 and d[2] > 15 and d[3] > 15 and d[5] > 15:
                self.uu = True
                self.y = 40.0
                if not self.moving:
                    self.right_y = 40.0

            elif (d[0] < 15 and d[2] > 15 and d[3] > 15
                  and d[5] > 15 and self.uu):
                self.m = True
                self.right_y = 25.0

            elif d[0] < 15 and d[2] < 15 and d[3] < 13 and d[5] > 15:
                self.ba = True
                self.y=60
                self.right_y = 50.0
            

            # Climber target logic for goup
            if self.fr and not self.m and not self.ba:
                self.target_f = 1.0
                self.target_b = 1.0
                # print(1)
            elif self.fr and self.m and not self.ba:
                self.target_f = -0.2
                self.target_b = 0.9
                # print(2)

            elif self.fr and self.m and self.ba:
                self.target_f = -0.2
                self.target_b = -0.2
                # print(3)


#     def tick(self):
#         # Run state machine if in auto mode
#         self.states()

#         # ── Publish joy_cmd [x, y, w, right_y] ─────────────────────
#         # ── Yaw correction (assist mode) ─────────────────────
#         w_out = self.w

#         if self.yaw_lock:
#             error = self.target_yaw - self.current_yaw

#             # Wrap to [-180, 180]
#             if error > 180:
#                 error -= 360
#             elif error < -180:
#                 error += 360

#             correction = self.KP_YAW * error

#             # Blend with joystick input
#             # If user is actively rotating → reduce correction
#             if abs(self.w) > 20:
#                 correction *= 0.3   # user override
#             else:
#                 correction *= 1.0   # full correction

#             w_out = self.w + correction

#             # Clamp to limits
#             w_out = max(min(w_out, 128), -128)

#         # ── Publish joy_cmd ─────────────────────────────
#         joy_msg = Float32MultiArray()
#         if self.motion_locked:
#             # Freeze movement
#             joy_msg.data = [0.0, 0.0, 0.0, 0.0]
#         else:
#             joy_msg.data = [
#                 float(self.x),
#                 float(self.y),
#                 float(w_out),
#                 float(self.right_y),
#             ]
#         joy_msg.data = [0.0, -30.0, 0.0, 0.0]
        
#         self.pub_joy_cmd.publish(joy_msg)

#         # ── Publish climber targets ─────────────────────────────────
#         climber_msg = Float32MultiArray()

#         # Trigger climb
#         current_high = self.target_f > 1.2

# # Trigger ONLY on rising edge
#         if current_high and not self.prev_target_f_high and not self.climb_active:
#             self.climb_active = True
#             self.climb_start_time = time.time()
#             self.motion_locked = True

#         self.prev_target_f_high = current_high

#         # While climbing (for 2 seconds)
#         if self.climb_active:
#             if time.time() - self.climb_start_time < 2.0:
#                 climber_msg.data = [1.0, 1.0]
#             else:
#                 self.climb_active = False
#                 self.motion_locked = False 
#                 climber_msg.data = [float(self.target_f), float(self.target_b)]
#         else:
#             climber_msg.data = [float(self.target_f), float(self.target_b)]

#         # self.pub_climber.publish(climber_msg)

#         # ── Publish servo commands ──────────────────────────────────
#         servo_msg = Int32MultiArray()
#         servo_msg.data = [self.shaft_angle, self.grip_angle]
#         # self.pub_servo.publish(servo_msg) ###uncomment
    def tick(self):

        # ── Step 1: Yaw Alignment ─────────────────────────────
        error = self.target_yaw - self.current_yaw

        # Wrap to [-180, 180]
        if error > 180:
            error -= 360
        elif error < -180:
            error += 360

        aligned = abs(error) < self.yaw_tolerance

        # Default outputs
        x = 0.0
        y = 0.0
        w = 0.0
        right_y = 0.0

        # ALWAYS compute yaw correction (move this outside if needed)
        if(abs(error)>1.0):
            w = self.KP_YAW * error
            # print(w," error ",error)
            self.w = max(min(w, 70), -70)
        # print(w)
        
        # print("wfhewliufewfu:  ",self.initial_alignment_done)
        # ONE-TIME blocking
        # if not self.initial_alignment_done:
        #     if not aligned:
        #         self.goup = False
        #         self.godown = False
                
        #         return   # ⬅️ IMPORTANT: stops climb only before first alignment
        #     else:
        #         self.initial_alignment_done = True
        #         self.get_logger().info("Initial yaw alignment DONE")
        if 1==2:
            print("wuef")
        else:
            # ── Step 2: Execute climb ─────────────────────────
            
            if self.climb_state == "up":
                if not self.goup:
                    self._reset_state_flags()
                    self.goup = True
                    self.godown = False

            elif self.climb_state == "down":
                if not self.godown:
                    self._reset_state_flags()
                    self.godown = True
                    self.goup = False

            else:
                # only reset if explicitly idle
                self.goup = False
                self.godown = False

            # Run your existing state machine
            self.states()

            # Take outputs from state machine
            x = self.x
            y = self.y
            w = self.w
            right_y = self.right_y

            # ── Step 3: Detect completion ─────────────────────
            if not self.goup and not self.godown and self.climb_state not in ["idle", "align", "pick"]:
                msg = String()
                msg.data = "idle"
                self.pub_climb_state.publish(msg)
                self.climb_state = "idle"
                self.initial_alignment_done=False
                self.get_logger().info("Climb complete → IDLE")

        # ── Publish joy_cmd ─────────────────────────────
        if self.climb_state not in ["pick", "align"]:
            joy_msg = Float32MultiArray()
            joy_msg.data = [
                float(x),
                float(y),
                float(-w),
                float(right_y)
            ]
            self.pub_joy_cmd.publish(joy_msg)

        # ── Publish climber targets ─────────────────────
        climber_msg = Float32MultiArray()
        climber_msg.data = [float(self.target_f), float(self.target_b)]
        self.pub_climber.publish(climber_msg)

def main(args=None):
    rclpy.init(args=args)
    node = JetsonCommander()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()