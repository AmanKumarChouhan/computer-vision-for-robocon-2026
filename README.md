# Computer Vision for Robocon 2026

> **Comprehensive Technical Project Report & GitHub Repository Documentation**  
> **Target Compute:** NVIDIA Jetson Orin Nano (CUDA) · **Middleware:** ROS 2 Humble (`rclpy`) · **Vision:** Ultralytics YOLO26 (Batched 2-Stage Pipeline) + OpenCV AprilTag/ArUco · **Localization:** 4× YDLIDAR SDM15 + IMU Fusion

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [System Architecture & ROS 2 Computation Graph](#2-system-architecture--ros-2-computation-graph)
3. [Visual Proof & Arena Validation](#3-visual-proof--arena-validation)
4. [Perception & Visual Servoing (`ros2fullcode/`)](#4-perception--visual-servoing-ros2fullcode)
5. [Autonomous Forest Navigation & Decision Engine](#5-autonomous-forest-navigation--decision-engine)
6. [Low-Level Robot Control, Climber & 2-DOF IK Arm (`r2_auto/`)](#6-low-level-robot-control-climber--2-dof-ik-arm-r2_auto)
7. [Dataset Engineering & Trained YOLO26 Models](#7-dataset-engineering--trained-yolo26-models)
8. [Repository Structure & Codebase Metrics](#8-repository-structure--codebase-metrics)
9. [Quick Start & Execution Runbook](#9-quick-start--execution-runbook)

---

## 1. Executive Summary

This repository contains the complete, working autonomous perception, localization, path-planning, step-climbing, and manipulation software stack for an **autonomous R2 omni-directional robot** built for the **ABU Robocon 2026 ("Kung Fu Quest" / Martial Arts Forest)** arena.

The project spans **100 Python modules (38,478 lines of code)** across multi-camera deep-learning perception, ROS 2 Humble state machines, 4-LiDAR arena localization, 6-sensor step-climbing kinematics, 2-DOF planar inverse kinematics (IK) arm control, and collaborative YOLO dataset curation.

### Key Engineering Highlights

- **Zero-Copy 3-Camera Batched Inference (`ros2fullcode/newfinal.py`):** Three V4L2 USB cameras (`FRONT`, `LEFT`, `RIGHT` at `640×480`) run in isolated `multiprocessing.Process` workers writing to `mp.RawArray` shared memory. A centralized GPU `InferenceThread` runs a **2-stage cascaded YOLO26n pipeline** (only **2 models in VRAM** instead of 6) with CLAHE preprocessing and 3-frame majority-vote temporal smoothing (`LabelSmoother`).
- **Closed-Loop Visual Servoing:** Real-time bounding-box center `(center_x)` and `area` PID alignment (`alignup`, `aligndown`, `armalignup`, `armaligndown`) fused with IMU `/yaw` and LiDAR `/sensor_values` to output 4-wheel `/rpm_sp` velocity commands.
- **Autonomous 4×3 Martial Arts Forest Brain (`ros2fullcode/controler_code.py`):** Models the 12-cell stepped arena (`200 mm`, `400 mm`, `600 mm` step heights), classifies surrounding KFS cubes (`R1`, `Real / R2`, `Fake`), prioritizes `Real` cube pickups with height-aware IK alignment, avoids `Fake`/`R1`/elevation hazards, and plans traversal to Exit Step 10.
- **AprilTag & Ramp/Spearhead Subsystems:** Supports in-plane Z-angle docking stage classification via `DICT_APRILTAG_36h11` (`aruco_servo.py` / `newfinal.py`), ramp box ROI presence (`arena3detection.py`), and YOLO26s spearhead target tracking (`spearheaddetection.py` + `r2_spearhead_pid_fin_v2.py`).
- **Hardware-Verified Playback & Sessions:** Validated on synchronized multi-camera field recordings (`session_20260510_082130`, `session_20260510_083353`) with live 2D arena map visualization (`output_with_map.avi`, 3,760 frames / 188 s).

---

## 2. System Architecture & ROS 2 Computation Graph

### 2.1 High-Level Software & Hardware Pipeline

```mermaid
flowchart LR
    subgraph Sensors["Sensors & Capture (640x480 / 50 Hz)"]
        CAM["3x USB Cameras<br/>/dev/video0,2,4 (V4L2)"]
        LID["4x YDLIDAR SDM15<br/>460800 baud (F/B/L/R)"]
        IMU["Phone UDP IMU +<br/>6x Step Distance Sensors"]
    end

    subgraph Vision["Perception Node (ros2fullcode/newfinal.py)"]
        SHM["mp.Process Workers<br/>+ mp.RawArray Shared Mem"]
        CLAHE["CLAHE Grayscale<br/>(clip=2.0, 8x8)"]
        BBOX["Stage 1: Box YOLO26n<br/>(largestboxmodel.pt, bs=3)"]
        SYM["Stage 2: Symbol YOLO26n<br/>(twothousahndimges.pt)"]
        ARUCO["AprilTag 36h11 +<br/>Ramp ROI + Visual PID"]
        MJPEG["HTTP MJPEG Stream<br/>(:5000)"]
    end

    subgraph Brain["Forest Planner (controler_code.py)"]
        MAP["4x3 Step Grid Map<br/>(200 / 400 / 600 mm)"]
        SM["State Machine:<br/>HANDLE_R2 -> CHOOSE_MOVE"]
    end

    subgraph Control["Actuation & Motion (r2_auto/)"]
        LOC["robot_node.py<br/>6000x12000mm Localization<br/>+ 4-Wheel Omni Kinematics"]
        CLIMB["climber/nav_states.py<br/>50 Hz Step Climber<br/>(goup / godown)"]
        ARM["arm/arm_auto.py<br/>2-DOF IK (L1=40, L2=25cm)<br/>+ Gripper Servos"]
    end

    CAM --> SHM --> CLAHE --> BBOX --> SYM
    SHM --> ARUCO
    SYM -->|"LabelSmoother"| MJPEG
    SYM -->|"/box_detections [L,F,R]"| MAP
    MAP --> SM
    SM -->|"/climb_state, /target_yaw"| CLIMB
    SM -->|"/climb_state ('pick')"| ARM
    ARUCO -->|"/rpm_sp, /april_stages, /box_present"| LOC
    LID --> LOC
    IMU --> LOC
    IMU --> CLIMB
    LOC -->|"/rpm_sp [FL,FR,RL,RR]"| Teensy["Teensy / Motor Firmware"]
    CLIMB -->|"/climber_target"| Teensy
    ARM -->|"arm_angles [t1,t2,s1,s2]"| Teensy
```

### 2.2 Core ROS 2 Topics Reference

| Topic | Message Type | Publisher(s) | Subscriber(s) | Description |
| :--- | :--- | :--- | :--- | :--- |
| `/box_detections` | `std_msgs/Int32MultiArray` | `newfinal.py` (30 Hz) | `controler_code.py` | `[left, front, right]` encoded as `0=None, 1=R1, 2=Real, 3=Fake` |
| `/climb_state` | `std_msgs/String` | `controler_code.py`, `nav_states.py`, `arm_auto.py`, `newfinal.py` | All coordination nodes | Command/ack bus: `"up"`, `"down"`, `"alignup"`, `"aligndown"`, `"armalignup"`, `"armaligndown"`, `"pick"`, `"aruco_scan"`, `"ramp"`, `"idle"` |
| `/rpm_sp` | `std_msgs/Float32MultiArray` / `Int32MultiArray` | `newfinal.py`, `robot_node.py`, `nav_states.py` | Teensy motor driver | 4-wheel omni/mecanum wheel RPM setpoints `[FL, FR, RL, RR]` |
| `/yaw` | `std_msgs/Float32` | IMU bridge | `newfinal.py`, `controler_code.py`, `nav_states.py` | Robot heading in degrees (`0°–360°`) |
| `/target_yaw` | `std_msgs/Float32` | `controler_code.py` | `nav_states.py` | Desired step-aligned yaw setpoint |
| `/sensor_values` | `std_msgs/Float32MultiArray` | Sensor bridge | `newfinal.py`, `r2_spearhead_pid_fin_v2.py` | `[front, right, back, left, yaw_phone, roll]` LiDAR/IMU vector |
| `/distances` | `std_msgs/Int32MultiArray` | Sensor Teensy | `nav_states.py` | 6 ultrasonic/step-edge distances for climbing state transitions |
| `/climber_target` | `std_msgs/Float32MultiArray` | `nav_states.py`, `r2_spearhead_pid_fin_v2.py` | Climber PID firmware | `[target_f, target_b]` front/rear climber actuator setpoints |
| `arm_angles` | `std_msgs/Int32MultiArray` | `arm_auto.py` | Arm servo Teensy | `[theta1, theta2, servo1, servo2]` IK joint & gripper angles |
| `/april_stages` | `std_msgs/String` | `newfinal.py` | Docking controller | AprilTag 36h11 rotation stage (`"waiting_to_dock"`, `"done_docking"`) |
| `/box_present` | `std_msgs/Bool` | `newfinal.py`, `arena3detection.py` | Ramp controller | `True` when a box detection center falls inside the ramp ROI |
| `/spear_detection` | `std_msgs/Bool` | `spearheaddetection.py` | `r2_spearhead_pid_fin_v2.py` | `True` when spearhead target center falls within alignment ROI |
| `/robot_diagnostics` | `std_msgs/String` | `robot_node.py` | `input.py` | Live pose `(x, y)`, error, velocity, RPM, and yaw telemetry |

---

## 3. Visual Proof & Arena Validation

All screenshots below are directly extracted from workspace assets (`static/bot.png`, `r1dataset/augmentation_preview.jpg`, `r1dataset/yolo_dataset`, `newboxdetectiondataset`, and field-recorded test sessions `session_20260510_082130` & `session_20260510_083353`).

### 3.1 Robot Mechanical Layout & Multi-Camera Raw Capture

| Top-Down Robot CAD (`static/bot.png`) | Synchronized 3-Camera RGB Feed (`session_20260510_083353`) |
| :---: | :---: |
| ![Robot CAD Top View](docs/images/robot_cad_topview.png) | ![Raw 3-Camera Feed](docs/images/raw_3cam_session_083353.jpg) |
| *4-wheel omni chassis with climber & robotic arm/gripper* | *Synchronized `LEFT`, `FRONT`, `RIGHT` V4L2 captures (`640×480` @ 20 fps, ~299 s)* |

### 3.2 CLAHE Preprocessing & Dataset Ground Truth

| CLAHE + `r1kfs` Augmentation Pipeline | Ground-Truth YOLO Annotations (`real`, `fake`, `r1kfs`, `box`) |
| :---: | :---: |
| ![CLAHE Augmentation Preview](docs/images/clahe_augmentation_preview.jpg) | ![Dataset Ground Truth Samples](docs/images/dataset_ground_truth_samples.jpg) |
| *Grayscale CLAHE + H-Flip, Brightness, and Noise augmentations to balance `r1kfs`* | *Annotated training boxes across symbol & whole-cube detection datasets* |

### 3.3 End-to-End Multi-Camera Inference & Live 2D Arena Map (`session_20260510_082130`)

The replay pipeline (`replay_with_map.py` / `newmapupdationfinal.py`) runs live YOLO inference over the 3 camera streams while updating the 4×3 Martial Arts Forest elevation map (`h=200/400/600 mm`) and tracing the robot's autonomous path (`2 → 5 → 8 → 7 → 10`):

| Step 2: Detecting `Real (0.93)` on Left & Mapping Step 1 & 3 | Detecting `R1 (0.94)` Robocon 2026 Cube on Right Camera |
| :---: | :---: |
| ![Map Frame 0900](docs/images/map_frame_0900.jpg) | ![Map Frame 1800](docs/images/map_frame_1800.jpg) |

| Step 8 (`h=600mm`): Simultaneous `Real (0.71)` Front + `Fake (0.88)` Left | Step 10: Full Path Completion (`2 → 5 → 8 → 7 → 10`) |
| :---: | :---: |
| ![Map Frame 2600](docs/images/map_frame_2600.jpg) | ![Map Frame 3400](docs/images/map_frame_3400.jpg) |

**3-Camera Stitched Inference Output (`1920×480` from `output_combined.avi`):**

![Combined 3-Camera Inference](docs/images/combined_frame_2600.jpg)

---

## 4. Perception & Visual Servoing (`ros2fullcode/`)

The latest production perception node is [`ros2fullcode/newfinal.py`](ros2fullcode/newfinal.py) (1,346 lines), designed for **NVIDIA Jetson Orin Nano**:

1. **Multiprocessing Camera Capture (`cam_worker`):**
   - Spawns 3 independent `mp.Process` workers (`spawn` start method) for `CAMERA_IDS = [2, 0, 4]` (`FRONT`, `LEFT`, `RIGHT`).
   - Requests `640×480` at `30 FPS` via `cv2.CAP_V4L2` and writes directly to pre-allocated `mp.RawArray` shared memory buffers, eliminating Python GIL contention.
2. **CLAHE Normalization (`apply_clahe`):**
   - Converts each BGR frame to grayscale, applies `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))`, and merges back to a 3-channel tensor to make symbol classification robust to arena glare and shadow changes.
3. **2-Stage Cascaded Batched YOLO26n Inference (`InferenceThread`):**
   - Runs every `YOLO_EVERY_N = 5` frames.
   - **Stage 1 (`largestboxmodel.pt`, `CONF=0.5`):** Predicts a fixed batch of 3 frames (`bs=3`) and selects the largest bounding box per camera.
   - **Stage 2 (`twothousahndimges.pt`, `CONF=0.70`):** Dynamically batches only cameras containing a valid box, matches symbol detections against the largest box by IoU (`compute_iou`), and updates a 3-frame majority-vote `LabelSmoother` (`require ≥ 2/3 matching frames`).
4. **Closed-Loop Visual Alignment (`alignup`, `aligndown`, `armalignup`, `armaligndown`):**
   - Computes pixel horizontal error (`target_x - center_x`) and distance-proxy bounding-box area error (`target_area - largest_area`) against per-camera, per-elevation calibrated targets:
     - `FRONT` up/down: `X=257 / 298`, `AREA=48700 / 37000`
     - `LEFT` up/down: `X=241 / 207`, `AREA=36300 / 28000`
     - `RIGHT` up/down: `X=317 / 362`, `AREA=54700 / 43300`
     - `ARM` up/down: `X1=66 / 82`, `X2=291 / 298`, `AREA=65000 / 55600`, `LIDAR=47 / 490`
   - Outputs clamped `[vx, vy, w, 0.0]` commands (`MAX_CMD = 50.0`, `KP_X = 0.49`, `KP_AREA = 0.23`) on `/rpm_sp` and publishes `"idle"` to `/climb_state` once tolerances (`±5 px`, `±150 area`) are satisfied.
5. **Auxiliary Vision Modes:**
   - **AprilTag Servo Stage (`aruco_scan`):** Uses `cv2.aruco.DICT_APRILTAG_36h11` (ID `5`) on the left camera to extract in-plane Z rotation (`0°`, `60°`, `120°`, `180°` ± `20°`) with 5-frame stability filtering (`aruco_servo.py` & `newfinal.py`).
   - **Ramp ROI (`ramp`):** Checks if detected box centers fall inside `[30, 40, 200, 250]` (`RAMP_CONF = 0.75`) and publishes `/box_present`.
   - **Spearhead Detection (`spearheaddetection.py`):** Uses `exp2.pt` (YOLO26s) with ROI `[160, 80, 323, 239]` to publish `/spear_detection`.
   - **Live HUD & MJPEG Stream:** Overlays camera name, bounding-box area, IoU, and stabilized class onto natural frames and serves them via `ThreadingHTTPServer` on port `5000`.

---

## 5. Autonomous Forest Navigation & Decision Engine

[`ros2fullcode/controler_code.py`](ros2fullcode/controler_code.py) implements the `Brain` ROS 2 node governing the **4×3 Martial Arts Forest** step grid:

```text
Row 3 (Exit):  [ 10 (200mm) ]  [ 11 (400mm) ]  [ 12 (200mm) ]
Row 2:         [  7 (400mm) ]  [  8 (600mm) ]  [  9 (400mm) ]
Row 1:         [  4 (200mm) ]  [  5 (400mm) ]  [  6 (600mm) ]
Row 0 (Start): [  1 (400mm) ]  [  2 (200mm) ]  [  3 (400mm) ]
```

### Operational Loop (`ARRIVED_AT_STEP → HANDLE_R2 → CHOOSE_MOVE`)

1. **Arrival & Settling:** Upon reaching a step (`1/2/3` entry), waits `settle_delay = 7.0 s` for mechanical vibrations to subside, then collects `1.0 s` of `/box_detections` samples and computes the per-camera majority class (`get_majority_detection`).
2. **Map Update (`update_map`):** Projects `left`, `front`, `right` detections into grid coordinates `(nr, nc)` based on `current_heading` (`0=N, 1=E, 2=S, 3=W`).
3. **R2 Pickup Priority (`handle_r2`):** Scans visible neighbors (`right`, `front`, `left`) for `BOX_R2` (`Real`). Depending on height difference (`target_h >= current_h`), dispatches turns (`LEFT TURN` / `RIGHT TURN`), visual alignment (`armalignup` / `armaligndown`), and height-matched pickup (`pickup` / `pickdown` / `pickupplace` / `pickdownplace`).
4. **Hazard-Aware Traversal (`choose_move`):** Advances toward Exit Step `10`, navigating around `BOX_FAKE`, `BOX_R1`, and unpickable elevation transitions while commanding `"up"` / `"down"` climbs and `/target_yaw` rotations. At Step 10, executes `TURN_LEFT → TURN_LEFT → DESCEND → EXIT`.

---

## 6. Low-Level Robot Control, Climber & 2-DOF IK Arm (`r2_auto/`)

The `r2_auto` directory is a ROS 2 `ament_python` package (`r2_auto/package.xml`, `r2_auto/setup.py`) containing the robot's real-time hardware controllers:

### 6.1 4-LiDAR Localization & 4-Wheel Omni Kinematics (`r2_auto/r2_auto/robot_node.py`)
- **Sensors:** 4× `YDLIDAR SDM15` serial rangefinders (`/dev/ttyUSB0,1,2,4` at `460800` baud) + Phone UDP IMU yaw (`0°–360°`).
- **Arena Localization (`_compute_pose`):** Computes robot `(X, Y)` inside the `6000 × 12000 mm` arena accounting for robot half-width (`OFFSET = 292.5 mm`) and snapped cardinal yaw (`0°/90°/180°/270°`).
- **50 Hz Inverse Kinematics:** Transforms global position errors `(ex, ey)` into robot-frame velocities `(tvx, tvy)` and angular correction `w` (with rotate-first priority on heading changes), mixing into 4 wheel RPM setpoints `[FL, FR, RL, RR]` (`max_rpm = 150`) published on `/rpm_sp`.
- **Ramp Mode & Spearhead Mode (`r2_spearhead_pid_fin_v2.py`):** Automatically transitions when rear LiDAR detects ramp entry (`d_back >= 8500 mm`), tracks left-wall offset (`TARGET_LEFT = 60 cm`), and integrates `/spear_detection` for autonomous spear alignment.

### 6.2 Autonomous Step Climber (`r2_auto/climber/nav_states.py`)
- **Node:** `JetsonCommander` running a 50 Hz (`0.02 s`) tick loop.
- **Yaw Guard:** Locks climbing until `|target_yaw - current_yaw| < 2.0°` (`KP_YAW = 10`).
- **Sensor-Driven Climb/Descend (`goup` / `godown`):** Evaluates 6 step-edge distance sensors (`/distances`) and encoder `/moving` feedback to sequence front/rear climber actuators (`/climber_target = [target_f, target_b]`) and TRX drive motion (`right_y = ±30.0`), publishing `"idle"` to `/climb_state` upon step completion.

### 6.3 2-DOF Planar Robotic Arm (`r2_auto/arm/arm_auto.py`)
- **Geometry:** `L1 = 40.0 cm`, `L2 = 25.0 cm` with strict workspace safety bounds (`is_valid_workspace`: `x, y ∈ [-70, 70]`, excluding rear/collision quadrants).
- **Analytical IK (`computeIK`):** Solves elbow-up/elbow-down joint angles `(t1, t2)` and pairs them with wrist/gripper servo angles `(s1, s2)` on `arm_angles` (`Int32MultiArray`) upon receiving `"pick"` after `"idle"`.

---

## 7. Dataset Engineering & Trained YOLO26 Models

### 7.1 Trained Model Weights Inventory

| Model File | Size | Architecture | Task / Classes | Where Used |
| :--- | :--- | :--- | :--- | :--- |
| `largestboxmodel.pt` | 5.14 MB | YOLO26n | Stage 1 whole-cube detector (`box`) | `ros2fullcode/newfinal.py`, `new_centerallign_cameramodule.py` |
| `twothousahndimges.pt` | 5.13 MB | YOLO26n | Stage 2 3-class symbol classifier (`Fake`, `Real`, `R1`) | `ros2fullcode/newfinal.py` |
| `withr1sym.pt` | 5.13 MB | YOLO26n | 3-class symbol / arena3 classifier (`fake`, `real`, `r1kfs`) | `master_node.py`, `arena3detection.py`, `replay_with_map.py`, `cameraModule.py` |
| `final2.pt` | 5.12 MB | YOLO26n | Box / KFS detector | `cameraModule.py`, `yolo_batched_v2.py` |
| `boxdetection200.pt` | 5.12 MB | YOLO26n | Single-class `box` detector | `master_node.py`, `boxdetection.py` |
| `exp2.pt` | 19.38 MB | YOLO26s | Spearhead target detector | `ros2fullcode/spearheaddetection.py`, `spearhead.py`, `master_node.py` |

### 7.2 Dataset Pipelines & Counts

| Dataset / Script | Split & Image Counts | Classes | Notes |
| :--- | :--- | :--- | :--- |
| `r1dataset/yolo_dataset` | **1,457** total (`1,243` train / `160` val / `54` test) | `0: fake`, `1: real`, `2: r1kfs` | Built from 1,080 raw images (`build_yolo_dataset.py`) + class-balancing augmentations (`augment_r1kfs.py`) |
| `yolo_dataset` | **2,117** total (`1,807` train / `310` val) | Multi-class KFS | Merged collaborative team annotations (`merge_and_split.py`, `custom_downloader.py`) |
| `newboxdetectiondataset` | **700** train images (`768` labels) | `0: box` | Whole-cube bounding box training set |
| `ultralytics_upload` | **2,111** train images + labels | `0: box` | Packaged ZIP export (`prepare_for_ultralytics.py`) for Ultralytics cloud training |
| `boxdataset` | **200** raw images | `0: box` | Early single-class box collection |

---

## 8. Repository Structure & Codebase Metrics

Total verified Python codebase: **100 `.py` files / 38,478 lines of Python**.

```text
amanvideoround/
├── ros2fullcode/                  # Latest production ROS 2 vision & forest planner (12 files, 8,383 LOC)
│   ├── newfinal.py                # 3-cam batched YOLO26n + PID visual servo + AprilTag + Ramp + MJPEG
│   ├── controler_code.py          # Autonomous 4x3 Martial Arts Forest state machine (Brain node)
│   ├── final_code.py              # Previous integrated camera + alignment node
│   ├── master_node.py             # Mode-switched unified launcher (camera / spearhead / arena / stop)
│   ├── aruco_servo.py             # Standalone AprilTag 36h11 docking stage node
│   ├── arena3detection.py         # Ramp / Arena-3 ROI box detector
│   ├── spearheaddetection.py      # YOLO26s spearhead ROI detector (/spear_detection)
│   ├── dataset_collector.py       # Multi-camera synchronized session recorder
│   └── input.py                   # Diagnostics monitor & target/climber/servo CLI injector
├── r2_auto/                       # ROS 2 ament_python low-level control package (45 files, 14,062 LOC)
│   ├── r2_auto/
│   │   ├── robot_node.py          # 4x SDM15 LiDAR + IMU pose + 50 Hz omni kinematics
│   │   ├── r2_spearhead_pid_fin_v2.py  # Spearhead PID + climber integration
│   │   └── YDLIDAR_SDM15_python/  # SDM15 serial LiDAR driver
│   ├── climber/
│   │   └── nav_states.py          # 50 Hz step-climbing/descending state machine (JetsonCommander)
│   └── arm/
│       └── arm_auto.py            # 2-DOF planar IK arm & gripper sequence node
├── r1dataset/                     # Dataset builder & r1kfs augmentation scripts (3 files, 485 LOC)
├── FullCode/                      # Earlier navigation & manual maze simulator (sim.py) (3 files, 1,896 LOC)
├── docs/images/                   # Curated visual proof screenshots for GitHub documentation
├── static/                        # Robot CAD render & KFS symbol icons
├── session_20260510_082130/       # Field test session + rendered detection & map proof videos
├── session_20260510_083353/       # Synchronized 3-camera raw RGB field capture (metadata.json)
├── *.py (top-level)               # Replay tools (replay_with_map.py), dataset utils, earlier prototypes (37 files, 13,652 LOC)
├── *.pt                           # 6 trained YOLO26 model checkpoints
└── command.txt                    # Quick ROS 2 environment & topic echo reference
```

---

## 9. Quick Start & Execution Runbook

### Environment Setup

```bash
# 1. Activate Python AI environment (PyTorch / Ultralytics / OpenCV)
source ~/envs/ai_env/bin/activate

# 2. Source ROS 2 Humble
source /opt/ros/humble/setup.bash
```

### Launching Subsystems

```bash
# Terminal 1: 3-Camera Batched Perception, Visual Servoing & AprilTag Node
python3 ros2fullcode/newfinal.py
# Live MJPEG HUD available at http://localhost:5000

# Terminal 2: Autonomous Martial Arts Forest Brain
python3 ros2fullcode/controler_code.py

# Terminal 3: Low-Level Robot Localization & Omni Drive (from ROS 2 workspace)
python3 r2_auto/r2_auto/robot_node.py

# Terminal 4: Step Climber & 2-DOF Arm Controllers
python3 r2_auto/climber/nav_states.py
python3 r2_auto/arm/arm_auto.py

# Terminal 5 (Optional): Spearhead Detection (Arena 3)
python3 ros2fullcode/spearheaddetection.py
```

### Diagnostics & Live Topic Inspection (from `command.txt`)

```bash
ros2 topic echo /box_detections
ros2 topic echo /spear_detection
ros2 topic echo /climb_state
ros2 topic echo /robot_diagnostics
```

### Offline Visual Proof Replay

```bash
# Replay recorded 3-camera session with live 2D arena step map
python3 replay_with_map.py
```
