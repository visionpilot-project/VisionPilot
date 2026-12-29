<p align="center">
  <img src="media/readme/bannernobg.png" alt="VisionPilot Banner" height="200" />
</p>

# VisionPilot: Autonomous Driving Simulation, Computer Vision & Real-Time Perception (BeamNG.tech)

<p align="center">
  <img src="media/demo_gifs/combined_demos_finetune.gif" alt="VisionPilot demo: fine-tuned UFLDv2 lane detection, Foxglove telemetry, traffic sign/light/object detection and radar AEB" width="640" />
  <br />
  <sub>Top left: fine-tuned UFLDv2 lane detection (day, night, tunnel) · Top right: Foxglove telemetry · Bottom left: traffic sign, light and object detection · Bottom right: radar AEB</sub>
  <br />
  <br/>
  <a href="https://github.com/visionpilot-project/VisionPilot/releases/tag/v0.2.0-alpha">v0.2.0-alpha released</a>: fine-tuned UFLDv2 lane model and MPC control
</p>

## Overview

A modular Python project for autonomous driving research and prototyping, built on the BeamNG.tech simulator. VisionPilot uses deep learning for perception (UFLDv2, YOLO, CNN) and Model Predictive Control for driving:

- **Lane Detection**: UFLDv2 fine-tuned on BeamNG footage (about 2-3x lower lane error than the stock weights, see [UFLDv2 Fine-Tuning](#ufldv2-fine-tuning-on-beamng)), lane points projected to the ground plane and fitted in metric vehicle coordinates
- **Traffic Sign**: Classification & Detection (display only, not yet used for decisions)
- **Traffic Lights**: Classification & Detection (display only)
- **Multi-Class Object Detection**: Vehicles, pedestrians, cyclists and more (display only)
- **Radar**: Front radar for emergency braking and cruise control (being reworked)
- **Control**: MPC for steering and speed, with a PID controller as a baseline
- **Configuration System**: YAML-based modular settings

> **Lane detection:** The classical computer vision lane pipeline (color thresholding, pixel voting, sliding windows, BEV warping) has been removed. Lane detection is now UFLDv2-only, with the lane points projected to the ground plane and fitted into the lane center polynomial the MPC follows. The stock CULane weights struggle on BeamNG, particularly in low light and tunnels, so UFLDv2 was fine-tuned on BeamNG footage with labels generated automatically from the game's road network. With the fine-tuned weights the car held the lane at every time of day tested, including pitch-dark night, and drove through a tunnel and a highway curve under MPC control. Forks, merges and sharp non-highway curves are not solved yet, and more maps (Utah, East Coast), cars and camera heights are planned (see [limitations](#what-is-not-solved-yet)).
  
> **Looking Ahead**: While VisionPilot currently runs on BeamNG.tech, integration with the **CARLA Simulator** is planned on our roadmap. If you are interested in helping build the CARLA bridge, PRs are welcome and much appreciated!

> **Architecture & Design**: For a deep dive into how the system, perception pipeline, MPC control, and data flow fit together, see [docs/architecture.md](docs/architecture.md).
  
## Table of Contents

- [VisionPilot: Autonomous Driving Simulation, Computer Vision \& Real-Time Perception (BeamNG.tech)](#visionpilot-autonomous-driving-simulation-computer-vision--real-time-perception-beamngtech)
  - [Overview](#overview)
  - [Table of Contents](#table-of-contents)
  - [Usage](#usage)
  - [Demos](#demos)
    - [Lane Detection \& Keeping](#lane-detection--keeping)
    - [Emergency Braking (AEB)](#emergency-braking-aeb)
    - [Sign \& Traffic Light Detection](#sign--traffic-light-detection)
    - [Foxglove Visualization](#foxglove-visualization)
  - [UFLDv2 Fine-Tuning on BeamNG](#ufldv2-fine-tuning-on-beamng)
    - [Results](#results)
    - [How it was built](#how-it-was-built)
    - [What is not solved yet](#what-is-not-solved-yet)
  - [Sensor Suite](#sensor-suite)
  - [Roadmap](#roadmap)
  - [Note on Installation](#note-on-installation)
  - [Known Limitations](#known-limitations)
  - [Credits](#credits)
  - [License](#license)


## Usage

### 1. Download BeamNG.tech

First, download and install BeamNG.tech from the [official website](https://www.beamng.tech/). This is required to run the simulation environment.

### 2. Configure BeamNG Path

The checked-in settings provide a working baseline; for a default run, only update `beamng.yaml` if your BeamNG.tech installation path differs.

**Configuration Files Overview:**

| File | Purpose |
|------|---------|
| **beamng.yaml** | Main configuration file containing the path to your BeamNG.tech installation. **Required for basic setup** |
| **config.py** | Python configuration module that loads and manages all YAML settings |
| **control.yaml** | Steering, throttle, MPC & PID parameters, and speed control settings |
| **perception.yaml** | Perception settings (detection thresholds, radar) |
| **scenarios.yaml** | Simulation scenario definitions and test environments |
| **sensors.yaml** | Sensor configuration (camera, LiDAR, radar parameters) |

Advanced users can also customize `sensors.yaml` to adjust sensor parameters.

### 3. Install Python Dependencies

From the repository root, install the required Python packages listed in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

### 4. Download Pretrained Models

Download the pretrained models for object detection, traffic light detection, traffic sign detection, and classification from the **[VisionPilot v0.2.0-alpha Release](https://github.com/visionpilot-project/VisionPilot/releases/tag/v0.2.0-alpha)**. Extract the downloaded model package into the `models` root folder with the following structure:

> **Note:** Pretrained models are provided with the **v0.2.0-alpha release**, including the BeamNG fine-tuned and the stock UFLDv2 lane weights. Download the `visionpilot-v0.2.0-models.zip` package from the release assets and extract its contents into the `models` folder.

```text
models/
├── object_detection/
│   └── object_detection.pt
├── traffic_light/
│   └── traffic_light_detection.pt
├── traffic_sign/
│   ├── traffic_sign_detection.pt
│   └── traffic_sign_classification.h5
└── ufld/
    ├── ufld_beamng_res18.pth      # fine-tuned on BeamNG (used by default)
    └── ufld_culane_res18.pth      # stock CULane weights (baseline)
```
### 5. Specify Model Paths

Verify that the model loading section in your main script matches your model directory structure:

```python
print("[Main] Loading local models...")
local_models = {}
local_models['vehicle'] = YOLO('models/object_detection/object_detection.pt')
local_models['traffic_light'] = YOLO('models/traffic_light/traffic_light_detection.pt')
local_models['sign_detect'] = YOLO('models/traffic_sign/traffic_sign_detection.pt')
local_models['sign_classify'] = load_model('models/traffic_sign/traffic_sign_classification.h5')
```

Update these paths if your model structure differs from the default.

#### UFLD Lane Detection Model

VisionPilot includes the required UFLDv2 code and configuration files. No separate UFLDv2 repository is required.

The checkpoint is chosen in `config/config.py`:

```python
UFLD_MODEL = MODELS_DIR / "ufld" / "ufld_beamng_res18.pth"   # fine-tuned on BeamNG
# UFLD_MODEL = MODELS_DIR / "ufld" / "ufld_culane_res18.pth" # stock CULane weights
```

Both files are in the latest [release](https://github.com/visionpilot-project/VisionPilot/releases/latest). If you switch back to the stock weights, set `min_row_exist_frac` in `config/perception.yaml` back to `0.5`: the stock model marks an ego line on more than half of the row anchors, while the fine-tuned one marks it only where the road is visible (about 34% of the anchors, the hood and the horizon cover the rest), so it needs `0.2`.

### 6. Start the Simulation

Navigate to the `scripts` directory and run the startup script:

Linux/macOS:

```bash
cd scripts
./start_simulation.sh
```

Windows Powershell:
```bash
cd scripts
start_simulation.bat
```

The simulation will initialize BeamNG.tech, load the perception models, and begin streaming sensor data and AI predictions in real-time.

## Demos

### Lane Detection & Keeping

UFLDv2 lane detection with MPC steering, using the model [fine-tuned on BeamNG](#ufldv2-fine-tuning-on-beamng). The GIF shows stock CULane weights (left) against the fine-tuned model (right) on normal highway driving, then the fine-tuned model alone at night without headlights, then a tunnel where the stock model loses the lane lines. The full video runs the same route with the same time-of-day schedule, from day through night and dawn into the tunnel.

<img src="media/demo_gifs/lane_finetune_demo.gif" alt="Lane Detection and Keeping: stock vs fine-tuned" width="800" />

**Full Demo (recommended):** [Watch the full video here](https://youtu.be/1E0ybLSOowo) &nbsp;|&nbsp; [How the model was fine-tuned](#ufldv2-fine-tuning-on-beamng)

<details>
<summary>Older versions (v3, v2, v1) and the old multi-lane stress test</summary>

**v3** (stock CULane weights + MPC, before the fine-tune): steady highway driving, plus merges, exits, a sudden handbrake and a tunnel in the full video. Low light and tunnels were still a weak spot here, and in the tunnel I had to give the car a nudge towards the end.

<img src="media/demo_gifs/demo.gif" alt="Lane Detection and Keeping Demo (v3)" width="403" height="358" />

[Watch the full video (v3)](https://youtu.be/86T5Wf502rc)

**v2:** recorded with the fused CV + SCNN lane detection and PID steering: [Watch the video (v2)](https://www.youtube.com/watch?v=7eA_XfIkLWQ)

**v1:** the original version, kept for reference: [Watch the video (v1)](https://youtu.be/f9mHigMKME8)

**Multi-lane stress test (old hybrid UFLD + classical CV pipeline, superseded):** high-glare transitions, low-light tunnels and heavy fog: [Watch the video](https://youtu.be/IvmJ01pYCSE)

</details>

---

### Emergency Braking (AEB)

Watch the Emergency Braking System (AEB) in action with real-time radar filtering and collision avoidance:

<img src="media/demo_gifs/aeb_gif.gif" alt="AEB Demo" width="600" height="337" />

**Extended Demo:** [Watch the full video here](https://www.youtube.com/watch?v=Z8Y2-MpmrRg)

---

### Sign & Traffic Light Detection

<details>
<summary>Sign detection and traffic light detection demos</summary>

**Sign Detection & Classification:** real-time traffic sign detection and classification.

<img src="media/demo_gifs/sign_demo.gif" alt="Sign Detection and Vehicle/Pedestrian Detection Demo" width="600" height="337" />

**Extended Demo:** [Watch the full video here](https://youtu.be/ujGkQJ2BqV0)

> VisionPilot does not yet support multi-camera. This is for demonstration purposes only.

**Traffic Light Detection & Classification:** real-time traffic light detection and classification.

<img src="media/demo_gifs/traffic_light_demo.gif" alt="Traffic Light Detection & Classification Demo" width="600" height="337" />

> No extended demo available yet.

</details>

---

### Foxglove Visualization

See real-time LiDAR point cloud streaming and autonomous vehicle telemetry in Foxglove Studio:

<img src="media/demo_gifs/foxglove.gif" alt="Foxglove Visualization Demo" width="600" height="337" />

**Extended Demo:** [Watch the full video here](https://www.youtube.com/watch?v=4HJDvL2Q6AY)

---

> More demo videos and visualizations will be added as features are completed.


## UFLDv2 Fine-Tuning on BeamNG

The pretrained CULane weights were trained on real-world dashcam footage. In BeamNG they lose lines at dusk, at night and in low sun, and they treat painted lines, curbs and guardrails inconsistently. To fix that, UFLDv2 (ResNet-18) was fine-tuned on frames recorded in BeamNG itself, with the lane labels generated automatically instead of drawn by hand.

<p align="center">
  <img src="media/demo_gifs/lane_finetune_demo.gif" alt="Stock vs fine-tuned lane detection: day, night without headlights, tunnel" width="800" />
</p>

**Demo video (stock vs fine-tuned, day to night to tunnel):** [Watch on YouTube](https://youtu.be/1E0ybLSOowo)

### Results

Measured on **11 held-out road spots (1,084 frames) that were never used for training**, from both maps. "Row error" is the mean horizontal distance, in pixels of the 1920-wide frame, between the predicted ego lane lines and the labelled ones (lower is better).

| Time of day | Stock CULane | Fine-tuned | Improvement |
|---|---|---|---|
| **All frames** | 37.4 px | **14.4 px** | **2.6x** |
| Day | 9.1 px | 5.6 px | 1.6x |
| Low sun | 10.2 px | 5.5 px | 1.9x |
| Dusk | 45.3 px | 7.9 px | 5.7x |
| Night | 40.9 px | 15.9 px | 2.6x |
| Dawn | 37.4 px | 16.6 px | 2.3x |
| Bright early sun | 45.6 px | 17.8 px | 2.6x |

The typical frame is much better than the average suggests: the median error is 4.4 px, and the worst 5% of frames (mostly forks and tight curves, see below) account for almost half of the total error.

<p align="center">
  <img src="media/finetune/results_compare.png" alt="Stock vs fine-tuned: row error, existence accuracy, ego lines found, far-lane lines kept" width="900" />
</p>

*Stock CULane vs. the first fine-tune (`first_run`), the shipped model (`curb_run`) and a weight average of the two (`avg_run`, not used: it just lands between the two and loses the curbs).*

In manual tests in the simulator, the fine-tuned model held the lane at **every time of day tested, including pitch-dark night without headlights**, and the MPC drove it through a **tunnel** and a **highway curve** without trouble. The ego lane lines were solid throughout, only the outermost lane lines inside the tunnel were sometimes shaky. These are hands-on checks on highway driving (single runs), not a benchmark.

### How it was built

1. **Data collection.** A scripted collector lets BeamNG's AI drive 118 highway spots on two maps (Italy and West Coast USA, one vehicle and camera: the etk800 `camera_front` used by VisionPilot) and records frames at six lighting conditions: day, low sun, dusk, night, dawn and bright early sun. Night is over-represented on purpose (about 37% of the frames). The result is 10,117 labelled frames.
2. **Automatic labels.** The painted lane lines are read from BeamNG's road network (the road decals), projected through the camera model, masked where the hood covers the road, and encoded as UFLDv2 row and column anchor targets. Frames where the AI drove on the wrong side of the road, or where both ego lines are not in the road data, are dropped. No frame was labelled by hand.
3. **Fine-tuning.** Starting from the CULane weights, trained on a Kaggle T4 with photometric augmentation only (brightness, contrast, gamma, color, noise, blur) so the labels stay valid. Whole road spots are held out for evaluation, so no validation frame sits next to a training frame.
4. **Keeping the curbs.** Painted-line labels know nothing about curbs, barriers or road edges. The first run therefore learned to drop them: it kept only 11% of the far-right lines the stock model sees. For the second run, the stock model's far-lane lines were added as pseudo labels where no paint exists, and the stock model also stayed in training as a frozen teacher (knowledge distillation). The shipped model keeps 77% of far-right and 90% of far-left lines, while the ego lines stay on the exact paint labels.

<p align="center">
  <img src="media/finetune/label_samples.jpg" alt="Auto-generated lane labels on BeamNG frames across times of day, both maps and tunnel entrances" width="900" />
</p>

*Auto-generated labels on raw frames: day, night, dusk, tunnel entrances, Italy and West Coast.*

<p align="center">
  <img src="media/finetune/curbs_night.jpg" alt="Night: stock, first fine-tune, shipped model and paint label" width="900" />
  <br />
  <img src="media/finetune/curbs_dusk.jpg" alt="Dusk: stock, first fine-tune, shipped model and paint label" width="900" />
</p>

*Night (top) and dusk (bottom), held-out frames. The first fine-tune learned from paint labels only and drops the guardrail and road-edge lines (pink); the shipped model keeps them, like the stock model, while the ego lines stay on the paint.*

<details>
<summary>More: pseudo-label check and training curves</summary>

<p align="center">
  <img src="media/finetune/pseudo_label_check.jpg" alt="Pseudo labels from the stock model, outlined in white, next to the paint labels" width="800" />
</p>

*Paint labels (solid) and the stock-model pseudo labels (white outline) used for the curbs and barriers.*

<p align="center">
  <img src="media/finetune/training_curves.png" alt="Training curves of the second fine-tune run" width="800" />
</p>

</details>

### What is not solved yet

- **Forks, merges and sharper curves.** In the worst held-out frames I inspected, which are mostly forks, merges and tight bends, the model picks a different line as the ego lane. Ordinary highway curves worked in the simulator. The control stack should still treat low-confidence detections with care (hold the last fit) instead of trusting them.

  <details>
  <summary>Two examples</summary>

  <p align="center">
    <img src="media/finetune/worst_examples.jpg" alt="Two hard held-out frames: paint label vs shipped model" width="800" />
  </p>

  *Left: paint label, right: shipped model. Top: a bend where the road forks, the model follows the near line instead of the labelled ego lane. Bottom: a merge with several parallel lines. These two frames are among the worst of the held-out set (about 220 and 260 px off); the median frame is 4.4 px off.*

  </details>

- **Tunnels.** BeamNG's road data has no lane lines inside most tunnels, so only the entrances are in the training data. The model still handled a tunnel run, with solid ego lines and some shakiness on the outermost lines, but tunnels were checked with a single run and the interiors are unlabelled.
- **Two maps, one car, one camera.** Everything was recorded on Italy and West Coast USA with the etk800 and its `camera_front`, so generalization to other maps, cars and camera heights is unknown. Scores are against the auto-generated labels, not hand-labelled ground truth.

**Planned:** more maps (Utah, East Coast USA), more vehicles and camera heights, and more frames on Italy and West Coast to cover more scenarios (forks, merges, tunnels, more road types). Held-out maps will be kept for evaluation.


## Sensor Suite

The vehicle is equipped with a comprehensive multi-sensor suite for autonomous perception and control:

| Sensor                      | Specification                                        | Purpose                                                         |
| --------------------------- | ---------------------------------------------------- | --------------------------------------------------------------- |
| **Front Camera**            | 1920x1080 @ 50Hz, 70° FOV, Depth enabled             | Lane detection, traffic signs, traffic lights, object detection |
| **LiDAR (Top)**             | 80 vertical lines, 360° horizontal, 120m range, 20Hz | Obstacle detection, 3D scene understanding                      |
| **Front Radar**             | 200m range, 128×64 bins, 50Hz                        | Collision avoidance, adaptive cruise control                    |
| **Rear Left & Right Radar** | 30m range, 64×32 bins, 50Hz                          | Blindspot monitoring, rear object detection                     |

<table>
  <tr>
    <td align="center"><img src="media/readme/sensors.png" alt="Sensor Array 1" width="280"/></td>
    <td align="center"><img src="media/readme/radar_front.png" alt="Radar Front" width="280"/></td>
    <td align="center"><img src="media/readme/radar_rear.png" alt="Radar Rear" width="280"/></td>
    <td align="center"><img src="media/readme/lidar.png" alt="Lidar Visualization" width="280"/></td>
  </tr>
  <tr>
    <td align="center"><em>Sensor Array</em></td>
    <td align="center"><em>Front Radar</em></td>
    <td align="center"><em>Rear Radars</em></td>
    <td align="center"><em>Lidar Visualization</em></td>
  </tr>
</table>

> Configuration files are located in the `/config` directory:

<details>
<summary>Planned Microservices Architecture (Click to expand)</summary>

## Microservices Architecture

> **Note:** The microservices architecture is documented below as the intended design. **Currently, for active development and rapid iteration, all perception models run locally in-process** (bypassing Docker containers and the aggregator). This allows faster prototyping and validation of the complete pipeline. The containerized microservices will be re-integrated once the core perception, sensor fusion, and control systems are finalized and validated.

VisionPilot is designed to use a **containerized microservices architecture** where each perception task runs as an independent Flask service, orchestrated by a central Aggregator:

### Service Stack (Intended Design)

| Service | Port | Function | Model/Framework |
|---------|------|----------|-----------------|
| **Object Detection** | 5777 | Vehicle, pedestrian, cyclist detection | YOLOv11 |
| **Traffic Light Detection** | 6777 | Traffic light detection & state classification | YOLOv11 |
| **Sign Detection** | 7777 | Traffic sign detection | YOLOv11 |
| **Sign Classification** | 8777 | Traffic sign type classification | CNN |

### Data Flow

```
BeamNG Simulation Loop
    ↓
PerceptionClient.process_frame()
    ↓
Aggregator (concurrent orchestration)
    ├─→ Object Detection (5777)
    ├─→ Traffic Light (6777)
    ├─→ Sign Detection (7777)
    ├─→ Sign Classification (8777)
    ↓
Merge all responses
    ↓
Return unified AggregationResult
    ↓
Extract individual results + visualize
```

### Benefits

**Concurrency**: All services run in parallel (ThreadPoolExecutor)  
**Modularity**: Add/remove services without modifying BeamNG code  
**Scalability**: Easy horizontal scaling with container orchestration  
**Fault Tolerance**: Individual service failures don't break the pipeline  
**Reusability**: Services can be used independently or together

</details>

## Roadmap

### Legend

> 🔥  High Priority

> ⭐  Refining / In Progress (Working baseline, needs tuning and improvements)

> 💤  Backlog / Postponed (Nice to have, deferred)

### Perception

- [ ] 2D Object & Scene Detection
  - [x] Sign classification & Detection (CNN / YOLO)
  - [x] Traffic light classification & Detection (CNN / YOLO)
  - [x] Multi-class object detection (Cars, Trucks, Buses, Pedestrians, Cyclists)
  - [ ] Road Marking Detection (Arrows, Crosswalks, Stop Lines)

- [ ] 3D Perception & Spatial Estimation
  - [ ] Speed Estimation using detection from camera and lidar
  - [ ] Lidar Object Detection
  - [ ] 💤 Multi Camera Setup (Will implement after all other camera-based features are finished)
  - [ ] Multi-Object Tracking (MOT)
  
- [ ] Lane Detection
  - [x] Ultra Fast Lane Detection (UFLDv2) integration
  - [x] ~~Traditional CV lane detection and UFLD/CV pixel voting~~ (removed in favor of UFLDv2-only)
  - [x] 🔥 Project UFLD lane points to the ground plane and fit the lane center polynomial
  - [ ] 🔥 Lane-state Kalman filter (replaces ad-hoc plausibility gates)
  - [x] Fine-tune UFLDv2 on BeamNG footage (auto-labelled from the road network, Italy + West Coast USA)
  - [ ] Fine-tune follow-ups: more maps (Utah, East Coast USA), more vehicles and camera heights, more scenarios on the current maps, forks / merges / sharper curves, outer lane lines in tunnels, a confidence-based fallback

### Sensor Fusion

- [ ] Sensor Hardware Integration
  - [x] Integrate Radar
  - [x] Integrate Lidar
  - [ ] ~~Integrate GPS~~
  - [ ] ~~Integrate IMU~~
  - [ ] 💤 Ultrasonic Sensor Integration

- [ ] State Estimation & Mapping
  - [ ] Kalman Filtering (Standard & Extended)
  - [ ] 💤💤 SLAM (simultaneous localization and mapping)
    - [ ] Build HD Map of the BeamNG.tech map
    - [ ] Localize Vehicle on HD Map

### Control & Planning

- [x] Low Level Motion Control
  - [x] Vehicle Control integration (Throttle, Steering, Braking)
  - [x] Integrate PIDF controller for steering and speed control
  - [x] ⭐ Model Predictive Control (MPC) for more advanced control strategies

- [ ] Safety & Driving Assist
  - [ ] ⭐ Adaptive Cruise Control (ACC) (being reworked to feed the MPC target speed)
    - [x] Cruise Control (CC)
  - [ ] ⭐ Automatic Emergency Braking (AEB) (being reworked as an independent safety supervisor)
  - [ ] 🔥 Blind Spot Monitoring (BSD)
  - [x] Dynamic Target Speed
  - [x] Curve Speed Optimization
  
- [ ] Tactical & Behavior Planning
  - [ ] Behavior Tree Architecture (Stop, Yield, Lane Change, Overtake)
  - [ ] Traffic Rule Enforcement (Stop at red lights, stop signs, yield signs)
  - [ ] 🔥 Lane Change Logic (Check Blindspot, Signal, Execute)
  - [ ] Obstacle Avoidance (Depends on Behavior Tree)
  - [ ] Parking Logic (Parallel / Perpendicular Path Finding)

- [ ] Trajectory & Path Planning
  - [ ] Frenet Frame Transformation
  - [ ] Global Path Planning
  - [ ] Local Path Planning
  - [ ] 💤 Trajectory Prediction (Surrounding Vehicle Intent) 

### Simulation & Scenarios

- [x] Integrate and test in BeamNG.tech simulation
- [x] Modularize and clean up BeamNG.tech pipeline
- [ ] **CARLA Simulator Integration** (Planned / Help Wanted)
  > *Note: CARLA support is planned for multi-simulator testing, but active development hasn't started yet. PRs and community contributions are welcome!*
- [ ] Environmental Conditions (Fog, Night, Dawn/Dusk, Tunnels/Low-Light)
- [ ] Traffic scenarios (Light, Moderate, Heavy)
- [ ] 💤 Physical RC Deployment

### Visualization & Logging

- [x] ⭐ Full Foxglove visualization integration (Overhaul needed)
- [x] Modular YAML configuration system
- [x] Real-time drive logging and telemetry

> **Note:** Considering moving away from Foxglove entirely to build a custom dashboard. Not a priority at this time.

- [ ] Spatial & Path Visualization
  - [ ] 🔥 Birds-Eye View (BEV)
  - [ ] Map & Real Time Perception Overlay
  - [ ] Trajectory & Path Plan Overlays in Foxglove

### Deployment & Infrastructure

- [ ] 💤💤 Microservices Architecture
  - [ ] Containerize models with Docker
  - [ ] Aggregator service for concurrent inference orchestration
  - [ ] Message Broker (Redis)

### Meta & Documentation

- [x] Build and deploy project website
- [x] Redo project structure for better modularity
- [x] README Demo Media
- [ ] Performance Benchmarks
- [ ] 💤 Documentation
- [x] First release with pre-trained models
- [x] Architecture Documentation (docs/architecture.md)
- [x] Known Limitations Documentation (docs/known_limitations.md)
- [x] Diagrams


## Note on Installation

> **Status:** This project is currently in **active development**. A stable, production-ready release with pre-trained models and complete documentation will be available eventually.

## Known Limitations

For a detailed engineering breakdown of current constraints and bottlenecks, see [docs/engineering/known-limitations.md](docs/engineering/known-limitations.md).

## Credits

**Simulation & Tools:**

- BeamNG.tech by [BeamNG GmbH](https://www.beamng.tech/)
- Foxglove Studio for visualization
- Docker & Docker Compose for containerization

**Special Thanks:**

- Kaggle for free GPU resources (Model Training)
- Mr. Pratt (Teacher/Supervisor) for guidance

## Acknowledgements

**Academic Papers & Research:**

Ultra Fast Deep Lane Detection v2
```bibtex
@ARTICLE{qin2022ultrav2,
  author={Qin, Zequn and Zhang, Pengyi and Li, Xi},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence}, 
  title={Ultra Fast Deep Lane Detection With Hybrid Anchor Driven Ordinal Classification}, 
  year={2022},
  doi={10.1109/TPAMI.2022.3182097}
}
```

## Citation

If you use VisionPilot in your project, please cite:

```bibtex
@software{visionpilot2026,
  title={VisionPilot: Autonomous Driving Simulation, Computer Vision & Real-Time Perception},
  author={Julian Stamm},
  year={2026},
  url={https://github.com/visionpilot-project/VisionPilot}
}
```

### BeamNG.tech Citation

> **Title:** BeamNG.tech  
> **Author:** BeamNG GmbH  
> **Address:** Bremen, Germany  
> **Year:** 2025  
> **Version:** 0.35.0.0  
> **URL:** https://www.beamng.tech/

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.
