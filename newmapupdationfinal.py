#!/usr/bin/env python3
"""
Replay + Map — 3 Cameras + Map Window, Enter-key stepping
==========================================================
4 windows: FRONT, LEFT, RIGHT cameras + Map grid
Press Enter to advance bot through predefined step sequence.

Sequence: 2 → 1(pickup Real) → 5 → 8 → 11(Fake) → 7(left turn) → 10 → DONE

CAMERA LABEL CORRECTION:
  front.avi → RIGHT,  left.avi → FRONT,  right.avi → LEFT
"""

import cv2
import torch
import numpy as np
import time
import os
import sys
import threading
from collections import Counter
from ultralytics import YOLO

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32, Int32MultiArray

# ===============================================================
# CONFIG
# ===============================================================
BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(BASE, "withr1sym.pt")
DEFAULT_SESSION = os.path.join(BASE, "session_20260510_082130")

FILE_TO_CAM = {"left.avi": "FRONT", "right.avi": "LEFT", "front.avi": "RIGHT"}
CAM_ORDER = ["FRONT", "LEFT", "RIGHT"]
CAM_NAMES = ["FRONT", "LEFT", "RIGHT"]

CONF_LEVEL = 0.70
FRAME_W, FRAME_H = 640, 480
YOLO_EVERY_N = 10  # Reduced inference frequency to speed up playback
SMOOTH_WINDOW = 3
MIN_AREA = 10000
PUBLISH_CONF_THRESHOLD = 0.75

# ===============================================================
# STEP SEQUENCE (user-provided)
# Bot visits: 2 → 5 → 8 → 7 → 10
# Bot never steps on 1 or 11 — sees KFS from neighboring cells
# ===============================================================
STEP_SEQUENCE = [2, 5, 8, 7, 10]
# Heading: 0=N, 1=E, 2=S, 3=W
HEADING_SEQUENCE = [0, 0, 0, 3, 0]
# Events at each step (terminal only, not shown on map)
STEP_EVENTS = [
    "Start at step 2 — sees Real at 1, R1 at 3",
    "Move to step 5 — step 1 picked up, Real at 4 & 6",
    "Move to step 8 — Real at 9, Fake at 11",
    "Took left, landed on step 7",
    "Move forward to step 10 — DONE",
]

# ===============================================================
# TYPE ENCODING
# ===============================================================
TYPE_NONE, TYPE_R1, TYPE_REAL, TYPE_FAKE = 0, 1, 2, 3

# Delayed KFS markers: when bot reaches a step, these markers
# appear on neighboring cells after MARKER_DELAY_FRAMES frames.
# Format: { bot_step: [(target_step, kfs_type), ...] }
MARKER_DELAY_FRAMES = 30  # ~1 second at 30fps
MARKER_EVENTS = {
    2:  [(1, TYPE_REAL), (3, TYPE_R1)],            # Real at 1, R1 at 3
    5:  [(1, TYPE_NONE), (4, TYPE_REAL), (6, TYPE_REAL)],  # pickup step 1, Real at 4 & 6
    8:  [(9, TYPE_REAL), (11, TYPE_FAKE)],          # Real at 9, Fake at 11
}

YOLO_CLASS_MAP = {0: "Fake", 1: "Real", 2: "R1"}
LABEL_COLOR = {"Real": (0, 255, 0), "Fake": (0, 0, 255), "R1": (255, 165, 0)}
LABEL_TYPE = {"Real": TYPE_REAL, "Fake": TYPE_FAKE, "R1": TYPE_R1}

def class_index_to_label(c): return YOLO_CLASS_MAP.get(int(c), "Unknown")
def encode_type(l): return LABEL_TYPE.get(l, TYPE_NONE)
def type_name(t): return {0:"None",1:"R1",2:"Real",3:"Fake"}.get(t,"?")

# ===============================================================
# GRID / MAP
# ===============================================================
STEPS_GRID = [[1,2,3],[4,5,6],[7,8,9],[10,11,12]]
HEIGHTS = [[400,200,400],[200,400,600],[400,600,400],[200,400,200]]
HEIGHT_COLORS = {200:(27,94,32), 400:(76,175,80), 600:(165,214,167)}
BOX_COLORS_MAP = {1:(255,0,0), 2:(0,128,0), 3:(0,0,0)}  # R1=blue(BGR), Real=green, Fake=black

def find_pos(step_id):
    for r in range(4):
        for c in range(3):
            if STEPS_GRID[r][c] == step_id:
                return r, c
    return None

def draw_map(map_w, map_h, current_step, heading, path, step_map):
    """Render the 4x3 grid map using OpenCV."""
    img = np.zeros((map_h, map_w, 3), dtype=np.uint8)
    cell_w = map_w // 3
    cell_h = map_h // 4  # use full height, no title

    oy = 0  # no y offset

    # Draw cells (r=0 bottom, r=3 top → flip for display)
    for r in range(4):
        for c in range(3):
            dr = 3 - r  # display row (0=top=row3)
            x1 = c * cell_w
            y1 = oy + dr * cell_h
            x2 = x1 + cell_w
            y2 = y1 + cell_h

            h = HEIGHTS[r][c]
            color = HEIGHT_COLORS.get(h, (128,128,128))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0,0,0), 2)

            # Step number
            cv2.putText(img, str(STEPS_GRID[r][c]),
                        (x1+8, y1+22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            # Height
            cv2.putText(img, f"h={h}",
                        (x2-55, y2-8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255,255,255), 1)

            # Box marker
            btype = step_map[r][c]
            if btype and btype in BOX_COLORS_MAP:
                label = {1:"R1 KFS", 2:"REAL KFS", 3:"FAKE"}.get(btype, "")
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                bw, bh = tw + 16, th + 16
                bx = x1 + (cell_w - bw) // 2
                by = y1 + (cell_h - bh) // 2
                cv2.rectangle(img, (bx, by), (bx+bw, by+bh), BOX_COLORS_MAP[btype], -1)
                cv2.rectangle(img, (bx, by), (bx+bw, by+bh), (255,255,255), 1)
                cv2.putText(img, label, (bx+8, by+bh-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    # Draw path arrows — L-shaped for diagonal moves (no diagonal lines)
    for i in range(len(path)-1):
        r1, c1 = path[i]
        r2, c2 = path[i+1]
        dr1, dr2 = 3 - r1, 3 - r2
        cx1 = c1 * cell_w + cell_w // 2
        cy1 = oy + dr1 * cell_h + cell_h // 2
        cx2 = c2 * cell_w + cell_w // 2
        cy2 = oy + dr2 * cell_h + cell_h // 2

        if r1 != r2 and c1 != c2:
            # L-shaped: go vertical first, then horizontal
            mid_x = cx1  # same column as start
            mid_y = cy2  # same row as end
            cv2.line(img, (cx1, cy1), (mid_x, mid_y), (0, 255, 255), 3)
            cv2.arrowedLine(img, (mid_x, mid_y), (cx2, cy2), (0, 255, 255), 3, tipLength=0.15)
        else:
            # Straight move
            cv2.arrowedLine(img, (cx1, cy1), (cx2, cy2), (0, 255, 255), 3, tipLength=0.15)

    # Draw bot using bot.png
    if current_step is not None:
        pos = find_pos(current_step)
        if pos:
            r, c = pos
            dr = 3 - r
            cx = c * cell_w + cell_w // 2
            cy = oy + dr * cell_h + cell_h // 2
            sz = 32
            # Load and overlay bot.png
            bot_path = os.path.join(BASE, "static", "bot.png")
            if os.path.exists(bot_path):
                bot_img = cv2.imread(bot_path, cv2.IMREAD_UNCHANGED)
                if bot_img is not None:
                    bot_resized = cv2.resize(bot_img, (sz*2, sz*2))
                    bx, by = cx - sz, cy - sz
                    # Clamp to image bounds
                    bx1, by1 = max(bx, 0), max(by, 0)
                    bx2, by2 = min(bx + sz*2, map_w), min(by + sz*2, map_h)
                    sx1, sy1 = bx1 - bx, by1 - by
                    sx2, sy2 = sx1 + (bx2 - bx1), sy1 + (by2 - by1)
                    if bot_resized.shape[2] == 4:  # has alpha
                        alpha = bot_resized[sy1:sy2, sx1:sx2, 3:4] / 255.0
                        rgb = bot_resized[sy1:sy2, sx1:sx2, :3]
                        roi = img[by1:by2, bx1:bx2]
                        img[by1:by2, bx1:bx2] = (alpha * rgb + (1 - alpha) * roi).astype(np.uint8)
                    else:
                        img[by1:by2, bx1:bx2] = bot_resized[sy1:sy2, sx1:sx2]
            else:
                # Fallback red box
                cv2.rectangle(img, (cx-sz, cy-sz), (cx+sz, cy+sz), (0, 0, 255), -1)
                cv2.rectangle(img, (cx-sz, cy-sz), (cx+sz, cy+sz), (0, 0, 0), 2)
                cv2.putText(img, "BOT", (cx-18, cy+6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)

            # Heading arrow
            if heading is not None:
                dx_map = {0:(0,-1), 1:(1,0), 2:(0,1), 3:(-1,0)}
                dx, dy = dx_map.get(heading, (0,0))
                cv2.arrowedLine(img, (cx, cy), (cx + dx*35, cy + dy*35),
                                (255,255,255), 3, tipLength=0.3)

    return img

# ===============================================================
# CLAHE + SMOOTHER + PROCESSOR (same as replay_save.py)
# ===============================================================
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
def apply_clahe(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.merge([_CLAHE.apply(g)] * 3)

class LabelSmoother:
    def __init__(self, w=SMOOTH_WINDOW):
        self.window, self.history, self.current, self.conf = w, [], "", 0.0
    def update(self, label, conf):
        if label:
            self.history.append(label)
            if len(self.history) > self.window: self.history.pop(0)
        if not self.history: return self.current
        top, cnt = Counter(self.history).most_common(1)[0]
        if cnt >= 2: self.current, self.conf = top, conf
        return self.current
    def get(self): return self.current, self.conf
    def clear(self): self.history.clear(); self.current = ""; self.conf = 0.0

class CamProcessor:
    def __init__(self, name, path, model):
        self.name, self.model, self.smoother = name, model, LabelSmoother()
        self.idx, self.yolo_runs, self.last_boxes = 0, 0, None
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened(): raise FileNotFoundError(f"Cannot open: {path}")
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 20.0

    def next_frame(self):
        ret, frame = self.cap.read()
        if not ret: return None, "", 0.0, True
        self.idx += 1
        inp = apply_clahe(frame)
        if self.idx % YOLO_EVERY_N == 0:
            self.yolo_runs += 1
            res = self.model.predict(inp, conf=CONF_LEVEL, verbose=False)
            ba, bc, bf = 0, -1, 0.0
            for box in res[0].boxes:
                x1,y1,x2,y2 = box.xyxy[0]
                a = float((x2-x1)*(y2-y1))
                if a > ba: ba, bc, bf = a, int(box.cls[0]), float(box.conf[0])
            if ba > MIN_AREA:
                lbl = class_index_to_label(bc)
                self.smoother.update(lbl, bf)
                self.last_boxes = res[0].plot()
            else:
                self.smoother.clear()
                self.last_boxes = res[0].plot() if len(res[0].boxes) > 0 else None

        fd = self.last_boxes.copy() if self.last_boxes is not None else inp.copy()
        sl, sc = self.smoother.get()
        if sl:
            cv2.putText(fd, f"{sl} conf={sc:.2f}", (10,35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, LABEL_COLOR.get(sl,(255,255,255)), 2)
        else:
            cv2.putText(fd, "None", (10,35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (150,150,150), 2)
        cv2.putText(fd, f"CAM: {self.name}", (10, FRAME_H-15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        return fd, sl, sc, False

    def release(self): self.cap.release()

# ===============================================================
# ROS2 PUBLISHER
# ===============================================================
class ReplayMapPublisher(Node):
    def __init__(self):
        super().__init__("replay_map_publisher")
        self.det_pub = self.create_publisher(Int32MultiArray, "/box_detections", 10)
        self.step_pub = self.create_publisher(Int32, "/current_step", 10)
        self.head_pub = self.create_publisher(Int32, "/heading", 10)
        self._lock = threading.Lock()
        self._labels = {n: ("", 0.0) for n in CAM_NAMES}
        self.create_timer(1.0/30.0, self._publish)
        self.get_logger().info("ReplayMapPublisher ready — /box_detections + /current_step + /heading")

    def update_labels(self, labels, confs):
        with self._lock:
            for cam in labels:
                self._labels[cam] = (labels[cam], confs.get(cam, 0.0))

    def pub_step(self, step):
        m = Int32(); m.data = step; self.step_pub.publish(m)

    def pub_heading(self, heading):
        m = Int32(); m.data = heading; self.head_pub.publish(m)

    def _publish(self):
        with self._lock:
            def g(cam):
                l, c = self._labels.get(cam, ("", 0.0))
                return encode_type(l) if l and c >= PUBLISH_CONF_THRESHOLD else TYPE_NONE
            lt, ft, rt = g("LEFT"), g("FRONT"), g("RIGHT")
        msg = Int32MultiArray(); msg.data = [lt, ft, rt]
        self.det_pub.publish(msg)

# ===============================================================
# ENTER-KEY LISTENER THREAD
# ===============================================================
_step_advance = threading.Event()

def enter_listener():
    """Waits for Enter key presses in terminal."""
    while True:
        try:
            input()
            _step_advance.set()
        except EOFError:
            break

# ===============================================================
# MAIN
# ===============================================================
def main():
    session_dir = DEFAULT_SESSION
    if not os.path.isdir(session_dir):
        print(f"❌ Session not found: {session_dir}"); sys.exit(1)

    video_map = {}
    for fname, cam in FILE_TO_CAM.items():
        p = os.path.join(session_dir, fname)
        if os.path.exists(p): video_map[cam] = p
    if not video_map:
        print("❌ No video files!"); sys.exit(1)

    # Load YOLO
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n  Loading model on {device}..."); sys.stdout.flush()
    model = YOLO(DEFAULT_MODEL).to(device)
    model.model.names = {0: "Fake", 1: "Real", 2: "R1"}
    model.predict(np.zeros((FRAME_H, FRAME_W, 3), np.uint8), conf=CONF_LEVEL, verbose=False)
    print(f"  Model ready on {device} ✅")

    # ROS2
    rclpy.init()
    ros_node = ReplayMapPublisher()
    threading.Thread(target=rclpy.spin, args=(ros_node,), daemon=True).start()

    # Camera processors
    procs = {}
    for cam in CAM_ORDER:
        if cam in video_map:
            procs[cam] = CamProcessor(cam, video_map[cam], model)
            print(f"  [{cam}] {os.path.basename(video_map[cam])} — {procs[cam].total} frames")

    # Map state
    step_map = [[0]*3 for _ in range(4)]
    path = []
    seq_idx = 0
    current_step = None
    current_heading = None
    pending_markers = []  # list of (frame_to_fire, target_step, kfs_type)

    # Enter listener
    threading.Thread(target=enter_listener, daemon=True).start()

    # AVI writers
    src_fps = list(procs.values())[0].fps if procs else 20.0
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    MAP_W, MAP_H = FRAME_W, FRAME_H
    combined_w = FRAME_W * 2
    combined_h = FRAME_H * 2
    out_path = os.path.join(session_dir, "output_with_map.avi")
    writer = cv2.VideoWriter(out_path, fourcc, src_fps, (combined_w, combined_h))

    print(f"\n{'='*60}")
    print(f" Replay + Map — 3 Cameras + Map Grid")
    print(f"{'='*60}")
    print(f" Session : {os.path.basename(session_dir)}")
    print(f" Layout  : 2x2 grid (FRONT | LEFT / RIGHT | MAP)")
    print(f" Saving  : {out_path}")
    print(f" Sequence: {' → '.join(str(s) for s in STEP_SEQUENCE)}")
    print(f" Controls: Press ENTER to advance bot step")
    print(f" Ctrl+C  : quit")
    print(f"{'='*60}\n")

    delay = 1.0 / src_fps
    done_set = set()
    gframe = 0

    try:
        while True:
            gframe += 1
            t0 = time.time()

            # Check for Enter key → advance step
            if _step_advance.is_set():
                _step_advance.clear()
                if seq_idx < len(STEP_SEQUENCE):
                    current_step = STEP_SEQUENCE[seq_idx]
                    current_heading = HEADING_SEQUENCE[seq_idx]
                    pos = find_pos(current_step)
                    if pos and (not path or path[-1] != pos):
                        path.append(pos)

                    # Schedule delayed KFS markers for this step
                    if current_step in MARKER_EVENTS:
                        for target_step, kfs_type in MARKER_EVENTS[current_step]:
                            fire_at = gframe + MARKER_DELAY_FRAMES
                            pending_markers.append((fire_at, target_step, kfs_type))

                    # Publish to ROS2
                    ros_node.pub_step(current_step)
                    ros_node.pub_heading(current_heading)

                    print(f"  >>> Step {seq_idx+1}: {STEP_EVENTS[seq_idx]} "
                          f"(step={current_step}, heading={current_heading})")
                    seq_idx += 1
                else:
                    print("  >>> Sequence complete!")

            # Fire any pending delayed markers
            still_pending = []
            for fire_at, target_step, kfs_type in pending_markers:
                if gframe >= fire_at:
                    p = find_pos(target_step)
                    if p:
                        step_map[p[0]][p[1]] = kfs_type
                        print(f"  [MAP] {type_name(kfs_type)} appeared at step {target_step}")
                else:
                    still_pending.append((fire_at, target_step, kfs_type))
            pending_markers = still_pending

            # Process camera frames
            frames = {}
            labels, confs = {}, {}
            for cam in CAM_ORDER:
                if cam not in procs or cam in done_set:
                    blank = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
                    cv2.putText(blank, f"{cam} DONE", (FRAME_W//4, FRAME_H//2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100,100,100), 2)
                    frames[cam] = blank
                    labels[cam], confs[cam] = "", 0.0
                    continue
                fd, lbl, conf, done = procs[cam].next_frame()
                if done:
                    done_set.add(cam)
                    blank = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
                    cv2.putText(blank, f"{cam} DONE", (FRAME_W//4, FRAME_H//2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100,100,100), 2)
                    frames[cam] = blank
                    labels[cam], confs[cam] = "", 0.0
                else:
                    frames[cam] = fd
                    labels[cam], confs[cam] = lbl, conf

            ros_node.update_labels(labels, confs)

            # Draw map
            map_img = draw_map(MAP_W, MAP_H, current_step, current_heading,
                               path, step_map)

            # Compose 2x2 layout: [FRONT | LEFT] / [RIGHT | MAP]
            top = cv2.hconcat([
                cv2.resize(frames.get("FRONT", np.zeros((FRAME_H,FRAME_W,3),np.uint8)), (FRAME_W, FRAME_H)),
                cv2.resize(frames.get("LEFT",  np.zeros((FRAME_H,FRAME_W,3),np.uint8)), (FRAME_W, FRAME_H)),
            ])
            bottom = cv2.hconcat([
                cv2.resize(frames.get("RIGHT", np.zeros((FRAME_H,FRAME_W,3),np.uint8)), (FRAME_W, FRAME_H)),
                cv2.resize(map_img, (FRAME_W, FRAME_H)),
            ])
            combined = cv2.vconcat([top, bottom])

            # Write to AVI
            writer.write(combined)

            # Show live
            cv2.imshow("Replay + Map (Press ENTER in terminal to advance)", combined)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break

            if len(done_set) >= len(procs):
                print(f"\n  All videos finished. {gframe} frames saved.")
                break

            sleep_t = delay - (time.time() - t0)
            if sleep_t > 0: time.sleep(sleep_t)

    except KeyboardInterrupt:
        print(f"\n  Interrupted. {gframe} frames saved.")

    writer.release()
    cv2.destroyAllWindows()
    for p in procs.values(): p.release()
    ros_node.destroy_node()
    rclpy.shutdown()

    sz = os.path.getsize(out_path) / (1024*1024)
    print(f"\n  Saved: {out_path} ({sz:.1f} MB)")
    print("[MAIN] Done.")


if __name__ == "__main__":
    main()
