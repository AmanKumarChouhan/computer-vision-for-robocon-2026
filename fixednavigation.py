#!/usr/bin/env python3
"""
Integrated Manual Maze + Live Localhost Web Visualizer

- Subscribes to /current_step, /heading, /box_detections
- Publishes /target_yaw, /step_command
- Runs a Flask server on http://localhost:5000 that shows the bot live

Open http://localhost:5000 in your browser after launching this node.

Place your PNG files in a folder called 'static/' next to this file:
    static/bot.png
    static/box_r1.png
    static/box_r2.png
    static/box_fake.png

Dependencies:
    pip install flask
"""

import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32, Int32MultiArray

from flask import Flask, jsonify, render_template_string
import logging


# ----------------------------------------------------------
# GRID
# ----------------------------------------------------------

steps = [
    [1,  2,  3 ],
    [4,  5,  6 ],
    [7,  8,  9 ],
    [10, 11, 12]
]

HEIGHTS = [
    [400, 200, 400],
    [200, 400, 600],
    [400, 600, 400],
    [200, 400, 200]
]


# ----------------------------------------------------------
# HELPERS
# ----------------------------------------------------------

def find_position(step_id):
    for r in range(4):
        for c in range(3):
            if steps[r][c] == step_id:
                return r, c
    return None


def in_bounds(r, c):
    return 0 <= r < 4 and 0 <= c < 3


def get_neighbor(r, c, direction):
    if direction == 'N': return r + 1, c
    if direction == 'S': return r - 1, c
    if direction == 'E': return r, c + 1
    if direction == 'W': return r, c - 1


def direction_from_delta(dr, dc):
    if dr == 1  and dc == 0:  return 0
    if dr == 0  and dc == 1:  return 1
    if dr == -1 and dc == 0:  return 2
    if dr == 0  and dc == -1: return 3
    return None


def direction_to_yaw(direction):
    return direction * 90


orientation_map = {
    0: ['N', 'E', 'S', 'W'],
    1: ['E', 'S', 'W', 'N'],
    2: ['S', 'W', 'N', 'E'],
    3: ['W', 'N', 'E', 'S'],
}


# ==========================================================
# SHARED STATE  (ROS thread  <->  Flask thread)
# ==========================================================

class SharedState:
    def __init__(self):
        self.lock          = threading.Lock()
        self.current_step  = None
        self.heading       = None
        self.path          = []
        self.path_headings = []
        self.step_map      = [[0]*3 for _ in range(4)]
        self.exit_reached  = False
        self.last_command  = {"yaw": None, "step": None}

    def update_position(self, step_id, heading):
        with self.lock:
            pos = find_position(step_id)
            if pos is None:
                return
            if not self.path or self.path[-1] != pos:
                self.path.append(pos)
                self.path_headings.append(heading)
            else:
                self.path_headings[-1] = heading
            self.current_step = step_id
            self.heading      = heading
            if pos[0] == 3:
                self.exit_reached = True

    def update_map(self, step_map):
        with self.lock:
            self.step_map = [row[:] for row in step_map]

    def update_command(self, yaw, step):
        with self.lock:
            self.last_command = {"yaw": yaw, "step": step}

    def snapshot(self):
        with self.lock:
            return {
                "current_step" : self.current_step,
                "heading"      : self.heading,
                "path"         : [list(p) for p in self.path],
                "path_headings": list(self.path_headings),
                "step_map"     : [row[:] for row in self.step_map],
                "exit_reached" : self.exit_reached,
                "heights"      : HEIGHTS,
                "steps"        : steps,
                "last_command" : dict(self.last_command),
            }


SHARED = SharedState()


# ==========================================================
# ROS NODE
# ==========================================================

class IntegratedManualMaze(Node):

    def __init__(self):
        super().__init__('integrated_manual_maze')

        self.heights              = HEIGHTS
        self.step_map             = [[0]*3 for _ in range(4)]
        self.current_step         = None
        self.heading              = None
        self.latest_detection     = [0, 0, 0]
        self.is_scanning_diagonals = False
        self.TYPE_R2   = 2
        self.TYPE_FAKE = 3

        self.create_subscription(Int32,          '/current_step',   self.step_cb,      10)
        self.create_subscription(Int32,          '/heading',        self.heading_cb,   10)
        self.create_subscription(Int32MultiArray,'/box_detections', self.detection_cb, 10)

        self.yaw_pub  = self.create_publisher(Int32, '/target_yaw',    10)
        self.step_pub = self.create_publisher(Int32, '/step_command',  10)

    # ------------------------------------------------------------------
    # CALLBACKS
    # ------------------------------------------------------------------

    def step_cb(self, msg):
        self.current_step = msg.data
        if self.heading is not None:
            SHARED.update_position(self.current_step, self.heading)

    def heading_cb(self, msg):
        self.heading = msg.data
        if self.current_step is not None:
            SHARED.update_position(self.current_step, self.heading)

    def detection_cb(self, msg):
        if len(msg.data) != 3:
            return
        self.latest_detection = list(msg.data)
        self.update_map()
        self.print_map()
        self.run_navigation()
        SHARED.update_map(self.step_map)

    # ------------------------------------------------------------------
    # MAP UPDATE
    # ------------------------------------------------------------------

    def update_map(self):
        if self.current_step is None or self.heading is None:
            return
        pos = find_position(self.current_step)
        if pos is None:
            return

        r, c = pos
        dirs      = orientation_map[self.heading]
        front_dir = dirs[0]
        right_dir = dirs[1]
        left_dir  = dirs[3]

        left, front, right = self.latest_detection

        if not self.is_scanning_diagonals:
            for val, d in [(front, front_dir), (right, right_dir), (left, left_dir)]:
                if val != 0:
                    nr, nc = get_neighbor(r, c, d)
                    if in_bounds(nr, nc):
                        self.step_map[nr][nc] = val
        else:
            if self.heading == 0:      # NORTH
                mapping = {'left': (r+1, c-1), 'front': (r+1, c), 'right': (r+1, c+1)}
            elif self.heading == 1:    # EAST
                mapping = {'left': (r+1, c+1), 'front': (r,   c+1), 'right': (r-1, c+1)}
            elif self.heading == 2:    # SOUTH
                mapping = {'left': (r-1, c+1), 'front': (r-1, c), 'right': (r-1, c-1)}
            else:                      # WEST
                mapping = {'left': (r-1, c-1), 'front': (r,   c-1), 'right': (r+1, c-1)}

            for key, val in zip(['left', 'front', 'right'], [left, front, right]):
                if val != 0:
                    nr, nc = mapping[key]
                    if in_bounds(nr, nc):
                        self.step_map[nr][nc] = val

    def print_map(self):
        self.get_logger().info("\n=== STEP MAP ===")
        for r in range(3, -1, -1):
            self.get_logger().info(" ".join(str(self.step_map[r][c]) for c in range(3)))
        self.get_logger().info("================\n")

    # ------------------------------------------------------------------
    # HEURISTIC
    # ------------------------------------------------------------------

    def calculate_heuristic(self, r, c, target_col):
        h_curr = self.heights[r][c]
        h_side = self.heights[r][target_col]
        cost   = 1 if (h_side - h_curr) >= 0 else 10
        if r + 1 < 4:
            h_up  = self.heights[r+1][target_col]
            cost += 1 if (h_up - h_side) >= 0 else 10
        else:
            cost += 10
        return cost

    def get_step_value(self, r1, c1, r2, c2):
        return 1 if (self.heights[r2][c2] - self.heights[r1][c1]) >= 0 else -1

    # ------------------------------------------------------------------
    # NAVIGATION
    # ------------------------------------------------------------------

    def run_navigation(self):
        if self.current_step is None or self.heading is None:
            return
        pos = find_position(self.current_step)
        if pos is None:
            return

        r, c = pos
        left, front, right = self.latest_detection

        # Exit row
        if r == 3:
            self.get_logger().info("EXIT COMMAND")
            yaw_msg       = Int32(); yaw_msg.data  = -1
            step_msg      = Int32(); step_msg.data =  0
            self.yaw_pub.publish(yaw_msg)
            self.step_pub.publish(step_msg)
            SHARED.update_command(-1, 0)
            return

        # Trigger diagonal scan
        if front == self.TYPE_FAKE and not self.is_scanning_diagonals:
            self.is_scanning_diagonals = True
            return

        if self.is_scanning_diagonals:
            has_left  = left  == self.TYPE_R2
            has_right = right == self.TYPE_R2

            can_go_left  = (c - 1) >= 0
            can_go_right = (c + 1) <  3

            if not can_go_left:  has_left  = False
            if not can_go_right: has_right = False

            if has_left and not has_right:
                target_col = c - 1
            elif has_right and not has_left:
                target_col = c + 1
            else:
                candidates = []
                if can_go_left:  candidates.append((self.calculate_heuristic(r, c, c-1), c-1))
                if can_go_right: candidates.append((self.calculate_heuristic(r, c, c+1), c+1))
                if not candidates:
                    return
                target_col = min(candidates, key=lambda x: x[0])[1]

            self.is_scanning_diagonals = False
            # Move diagonally: advance one row AND shift column
            target_r, target_c = r + 1, target_col
        else:
            target_r, target_c = r + 1, c

        if not in_bounds(target_r, target_c):
            return

        target_step = steps[target_r][target_c]
        dr, dc      = target_r - r, target_c - c
        direction   = direction_from_delta(dr, dc)
        if direction is None:
            return

        yaw      = direction_to_yaw(direction)
        step_val = self.get_step_value(r, c, target_r, target_c)

        yaw_msg       = Int32(); yaw_msg.data  = yaw
        step_msg      = Int32(); step_msg.data = step_val
        self.yaw_pub.publish(yaw_msg)
        self.step_pub.publish(step_msg)
        SHARED.update_command(yaw, step_val)

        self.get_logger().info(
            f"Move: {self.current_step} -> {target_step} | Yaw: {yaw} | Step: {step_val}"
        )


# ==========================================================
# FLASK WEB SERVER
# ==========================================================

app = Flask(__name__)

logging.getLogger('werkzeug').setLevel(logging.ERROR)


HTML_PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Step Estimator - Live View</title>
<style>
    * { box-sizing: border-box; }

    body {
        margin: 0;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        background: #1e1e2e;
        color: #e0e0e0;
        display: flex;
        min-height: 100vh;
        overflow-y: auto;       /* allow scroll if viewport is short */
    }

    #left {
        flex: 1;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: flex-start;   /* no vertical centering that clips top */
        padding: 20px;
    }

    h1 {
        margin: 0 0 16px 0;
        font-size: 22px;
        font-weight: 600;
        color: #fff;
    }

    canvas {
        background: #2a2a3e;
        border-radius: 8px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.4);
        display: block;
    }

    #side {
        width: 280px;
        padding: 24px 20px;
        background: #2a2a3e;
        box-shadow: -2px 0 10px rgba(0,0,0,0.3);
        display: flex;
        flex-direction: column;
        gap: 16px;
    }

    .panel-title {
        font-size: 13px;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #8a8aa0;
        margin-bottom: 8px;
    }

    .legend-item {
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 6px 0;
        font-size: 13px;
    }

    .swatch {
        width: 18px;
        height: 18px;
        border-radius: 3px;
        border: 1px solid #555;
        flex-shrink: 0;
    }

    .status { font-size: 14px; line-height: 1.7; }
    .status b { color: #fff; }

    .exit-banner {
        background: #ffeb3b;
        color: #d32f2f;
        text-align: center;
        font-size: 28px;
        font-weight: 800;
        padding: 14px;
        border-radius: 6px;
        border: 3px solid #d32f2f;
        letter-spacing: 4px;
        display: none;
    }
    .exit-banner.visible { display: block; }

    .divider { height: 1px; background: #444; margin: 4px 0; }
</style>
</head>
<body>

<div id="left">
    <h1>Step Estimator – Live Bot Tracking</h1>
    <canvas id="grid" width="540" height="720"></canvas>
</div>

<div id="side">
    <div id="exit" class="exit-banner">EXIT</div>

    <div>
        <div class="panel-title">Status</div>
        <div class="status">
            Step: <b id="step">--</b><br>
            Heading: <b id="heading">--</b><br>
            Last Yaw: <b id="yaw">--</b><br>
            Last Step Cmd: <b id="cmd">--</b>
        </div>
    </div>

    <div class="divider"></div>

    <div>
        <div class="panel-title">Heights</div>
        <div class="legend-item"><div class="swatch" style="background:#1b5e20"></div> 200 (dark)</div>
        <div class="legend-item"><div class="swatch" style="background:#4caf50"></div> 400 (medium)</div>
        <div class="legend-item"><div class="swatch" style="background:#a5d6a7"></div> 600 (light)</div>
    </div>

    <div>
        <div class="panel-title">Markers</div>
        <div class="legend-item"><div class="swatch" style="background:red"></div> Bot</div>
        <div class="legend-item"><div class="swatch" style="background:blue"></div> R1 Box</div>
        <div class="legend-item"><div class="swatch" style="background:#2e7d32"></div> R2 Box</div>
        <div class="legend-item"><div class="swatch" style="background:black"></div> Fake Box</div>
        <div class="legend-item"><div class="swatch" style="background:yellow"></div> Path Arrow</div>
    </div>
</div>

<script>
const canvas = document.getElementById('grid');
const ctx    = canvas.getContext('2d');

const COLS = 3, ROWS = 4, CELL = 180;

const HEIGHT_COLORS = { 200: '#1b5e20', 400: '#4caf50', 600: '#a5d6a7' };
const BOX_COLORS    = { 1: 'blue',      2: '#2e7d32',   3: '#222' };
const HEADING_LABEL = { 0: 'N', 1: 'E', 2: 'S', 3: 'W' };
// dx, dy in canvas coords (y increases downward)
const HEADING_DELTA = { 0: [0,-1], 1: [1,0], 2: [0,1], 3: [-1,0] };

// ── Image loader ──────────────────────────────────────────────────────
// Images are loaded from Flask's /static/ folder.
// If a file is missing the fallback colored shapes are used instead.

const IMG_SRCS = {
    bot:       '/static/bot.png',
    1:         '/static/box_r1.png',
    2:         '/static/box_r2.png',
    3:         '/static/box_fake.png',
};

const IMAGES = {};
for (const [key, src] of Object.entries(IMG_SRCS)) {
    const img = new Image();
    img.src   = src;
    IMAGES[key] = img;
}

/** Returns true only when an image loaded successfully (not 404 / broken). */
function imgReady(img) {
    return img && img.complete && img.naturalWidth > 0;
}

/**
 * Draw img at (x,y,w,h).
 * Falls back to fillRect with fallbackColor if the image isn't ready.
 */
function drawImgOrRect(img, x, y, w, h, fallbackColor) {
    if (imgReady(img)) {
        try {
            ctx.drawImage(img, x, y, w, h);
            return;
        } catch (_) { /* broken image – fall through */ }
    }
    ctx.fillStyle   = fallbackColor;
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = 'rgba(255,255,255,0.4)';
    ctx.lineWidth   = 1.5;
    ctx.strokeRect(x, y, w, h);
}

// ── Grid helpers ──────────────────────────────────────────────────────

function cellXY(r, c) {
    // r=0 → bottom of canvas, r=3 → top
    return [c * CELL, (ROWS - 1 - r) * CELL];
}

function cellCenter(r, c) {
    const [x, y] = cellXY(r, c);
    return [x + CELL / 2, y + CELL / 2];
}

function drawArrow(x1, y1, x2, y2, color, width) {
    ctx.strokeStyle = color;
    ctx.fillStyle   = color;
    ctx.lineWidth   = width;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();

    const angle = Math.atan2(y2 - y1, x2 - x1);
    const head  = 12;
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - head * Math.cos(angle - Math.PI / 6),
               y2 - head * Math.sin(angle - Math.PI / 6));
    ctx.lineTo(x2 - head * Math.cos(angle + Math.PI / 6),
               y2 - head * Math.sin(angle + Math.PI / 6));
    ctx.closePath();
    ctx.fill();
}

// ── Main render ───────────────────────────────────────────────────────

function render(state) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const heights = state.heights;
    const stepIds = state.steps;
    const stepMap = state.step_map;

    // 1. Draw all cells
    for (let r = 0; r < ROWS; r++) {
        for (let c = 0; c < COLS; c++) {
            const [x, y] = cellXY(r, c);
            const h      = heights[r][c];

            // Background
            ctx.fillStyle   = HEIGHT_COLORS[h] || 'gray';
            ctx.fillRect(x, y, CELL, CELL);
            ctx.strokeStyle = '#000';
            ctx.lineWidth   = 2;
            ctx.strokeRect(x, y, CELL, CELL);

            // Step number
            ctx.fillStyle    = 'white';
            ctx.font         = 'bold 18px sans-serif';
            ctx.textAlign    = 'left';
            ctx.textBaseline = 'top';
            ctx.fillText(stepIds[r][c], x + 8, y + 8);

            // Height label
            ctx.font         = '13px sans-serif';
            ctx.textAlign    = 'right';
            ctx.textBaseline = 'bottom';
            ctx.fillText('h=' + h, x + CELL - 8, y + CELL - 6);

            // Box image (or fallback rect)
            const btype = stepMap[r][c];
            if (btype && BOX_COLORS[btype]) {
                const bw = 60, bh = 40;
                const bx = x + (CELL - bw) / 2;
                const by = y + (CELL - bh) / 2;
                drawImgOrRect(IMAGES[btype], bx, by, bw, bh, BOX_COLORS[btype]);
            }
        }
    }

    // 2. Path arrows
    const path = state.path || [];
    for (let i = 0; i < path.length - 1; i++) {
        const [r1, c1] = path[i];
        const [r2, c2] = path[i + 1];
        const [x1, y1] = cellCenter(r1, c1);
        const [x2, y2] = cellCenter(r2, c2);
        drawArrow(x1, y1, x2, y2, 'yellow', 4);
    }

    // 3. Bot
    if (state.current_step !== null) {
        let br = null, bc = null;
        outer:
        for (let r = 0; r < ROWS; r++) {
            for (let c = 0; c < COLS; c++) {
                if (stepIds[r][c] === state.current_step) { br = r; bc = c; break outer; }
            }
        }
        if (br !== null) {
            const [cx, cy] = cellCenter(br, bc);
            const sz = 60;

            drawImgOrRect(IMAGES['bot'], cx - sz/2, cy - sz/2, sz, sz, 'red');

            // Heading arrow on top of bot
            if (state.heading !== null) {
                const [dx, dy] = HEADING_DELTA[state.heading];
                drawArrow(cx, cy, cx + dx * 35, cy + dy * 35, 'white', 3);
            }
        }
    }
}

// ── Polling ───────────────────────────────────────────────────────────

const HEADING_LABEL_MAP = { 0: 'N', 1: 'E', 2: 'S', 3: 'W' };

async function poll() {
    try {
        const resp  = await fetch('/state');
        const state = await resp.json();

        document.getElementById('step').textContent =
            state.current_step !== null ? state.current_step : '--';
        document.getElementById('heading').textContent =
            state.heading !== null ? HEADING_LABEL_MAP[state.heading] : '--';
        document.getElementById('yaw').textContent =
            state.last_command.yaw  !== null ? state.last_command.yaw  : '--';
        document.getElementById('cmd').textContent =
            state.last_command.step !== null ? state.last_command.step : '--';

        document.getElementById('exit').classList.toggle('visible', state.exit_reached);

        render(state);
    } catch (e) {
        console.error('poll error:', e);
    }
}

setInterval(poll, 250);
poll();
</script>
</body>
</html>
"""


@app.route('/')
def index():
    return render_template_string(HTML_PAGE)


@app.route('/state')
def state():
    return jsonify(SHARED.snapshot())


# ==========================================================
# MAIN
# ==========================================================

def ros_spin_thread(node):
    try:
        rclpy.spin(node)
    except Exception as e:
        print(f"ROS spin error: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = IntegratedManualMaze()

    spin_thread = threading.Thread(target=ros_spin_thread, args=(node,), daemon=True)
    spin_thread.start()

    print("=" * 60)
    print("  Live visualizer → http://localhost:5000")
    print("  Place PNGs in ./static/  (bot.png, box_r1.png,")
    print("                            box_r2.png, box_fake.png)")
    print("=" * 60)

    try:
        app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()