<p align="center">
  <img src="media/readme/bannernobg.png" alt="VisionPilot Banner" height="200" />
</p>

# VisionPilot: Autonomous Driving Simulation, Computer Vision & Real-Time Perception (BeamNG.tech)

<p align="center">
  <img src="media/demo_gifs/combined_demos.gif" alt="Combined demo preview" width="560" />
</p>

## Overview

A modular Python project for autonomous driving research and prototyping, built on the BeamNG.tech simulator. VisionPilot uses deep learning for perception (UFLDv2, YOLO, CNN) and Model Predictive Control for driving:

- **Lane Detection**: UFLDv2 lane points projected to the ground plane and fitted in metric vehicle coordinates
- **Traffic Sign**: Classification & Detection (display only, not yet used for decisions)
- **Traffic Lights**: Classification & Detection (display only)
- **Multi-Class Object Detection**: Vehicles, pedestrians, cyclists and more (display only)
- **Radar**: Front radar for emergency braking and cruise control (being reworked)
- **Control**: MPC for steering and speed, with a PID controller as a baseline
- **Configuration System**: YAML-based modular settings

> **Architecture overhaul in progress:** The classical computer vision lane pipeline (color thresholding, pixel voting, sliding windows, BEV warping) has been removed. Lane detection is now UFLDv2-only, and the fit from UFLD lane points to the lane center polynomial the MPC follows is being built. Until it lands, the vehicle does not steer on its own.
  
> **Looking Ahead**: While VisionPilot currently runs on BeamNG.tech, integration with the **CARLA Simulator** is planned on our roadmap. If you are interested in helping build the CARLA bridge, PRs are welcome and much appreciated!

> **Architecture & Design**: For a deep dive into how the system, perception pipeline, MPC control, and data flow fit together, see [docs/architecture.md](docs/architecture.md).
  
## Table of Contents

- [VisionPilot: Autonomous Driving Simulation, Computer Vision \& Real-Time Perception (BeamNG.tech)](#visionpilot-autonomous-driving-simulation-computer-vision--real-time-perception-beamngtech)
  - [Overview](#overview)
  - [Table of Contents](#table-of-contents)
  - [Usage](#usage)
  - [Demos](#demos)
    - [Multi-Lane Detection Stress Testing](#multi-lane-detection-stress-testing)
    - [Emergency Braking (AEB)](#emergency-braking-aeb-demo)
    - [Blind Spot Detection (BSD)](#blind-spot-detection-bsd)
    - [Sign Detection \& Classification](#sign-detection--classification)
    - [Traffic Light Detection \& Classification](#traffic-light-detection--classification-demo)
    - [Lane Detection & Keeping (v2)](#lane-detection--keeping-v2)
    - [Previous Lane Detection & Keeping (v1)](#previous-lane-detection--keeping-v1)
    - [Ultra-Fast Lane Detection (UFLD)](#ultra-fast-lane-detection-ufld)
    - [Foxglove Visualization](#foxglove-visualization)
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

Download the pretrained models for object detection, traffic light detection, traffic sign detection, and classification from the **[VisionPilot v0.1.0-alpha Release](https://github.com/visionpilot-project/VisionPilot/releases/tag/v0.1.0-alpha)**. Extract the downloaded model package into the `models` root folder with the following structure:

> **Note:** Pretrained models are provided with the **v0.1.0-alpha release**. Download the `visionpilot-v0.1.0-models.zip` package from the release assets and extract its contents into the `models` folder.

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
    └── ufld_culane_res18.pth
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

In `src/perception/lane_detection/main.py`, verify:

```python
model_path = MODELS_DIR / "ufld" / "ufld_culane_res18.pth"
```
Ensure the `ufld_culane_res18.pth` model weights are available before running the simulation.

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

> **Note:** The lane detection demos below were recorded with the previous hybrid UFLD + classical CV pipeline, which has since been replaced by UFLDv2-only lane detection.

### Multi-Lane Detection Stress Testing
Evaluation of the previous multi-lane perception pipeline across various environmental edge cases, including high-glare transitions, low-light tunnels, and heavy atmospheric fog:

<img src="media/demo_gifs/multi-lane.gif" alt="Multi-Lane Detection Stress Testing" width="600" height="337" />

**Extended Demo:** [Watch the full video here](https://youtu.be/IvmJ01pYCSE)

---

### Emergency Braking (AEB)

Watch the Emergency Braking System (AEB) in action with real-time radar filtering and collision avoidance:

<img src="media/demo_gifs/aeb_gif.gif" alt="AEB Demo" width="600" height="337" />

**Extended Demo:** [Watch the full video here](https://www.youtube.com/watch?v=Z8Y2-MpmrRg)

<!--
---

### Blind Spot Detection (BSD)
See the Blind Spot Detection (BSD) system in action using radar data to identify vehicles in the blind spot:
<img src="media/demo_gifs/bsd_demo.gif" alt="Blind Spot Detection Demo" width="600" height="337" />
**Extended Demo:** [Watch the full video here](https://www.youtube.com/watch?v=Z8Y2-MpmrRg)

-->

---

### Sign Detection & Classification

This demo shows real-time traffic sign detection and classification:

<img src="media/demo_gifs/sign_demo.gif" alt="Sign Detection and Vehicle/Pedestrian Detection Demo" width="600" height="337" />

**Extended Demo:** [Watch the full video here](https://youtu.be/ujGkQJ2BqV0)

> VisionPilot does not yet support multi-camera. This is for demonstration purposes only.

---

### Traffic Light Detection & Classification

This demo shows real-time traffic light detection and classification:

<img src="media/demo_gifs/traffic_light_demo.gif" alt="Traffic Light Detection & Classification Demo" width="600" height="337" />

> No extended demo available yet.

---

### Lane Detection & Keeping (v2)

Watch the improved autonomous lane keeping demo (v2) in BeamNG.tech, recorded with the earlier fused CV + SCNN lane detection and PID steering:

<img src="media/demo_gifs/lane.gif" alt="Lane Detection Demo" width="600" height="337" />

**Extended Demo:** [Watch the full video here](https://www.youtube.com/watch?v=7eA_XfIkLWQ)

> Note: Very low-light (tunnel) scenarios are not yet supported.

### Previous Lane Detection & Keeping (v1)

The original demo is still available for reference:

[Lane Keeping & Multi-Model Detection Demo (v1)](https://youtu.be/f9mHigMKME8)

---

### Ultra-Fast Lane Detection (UFLD)
Watch UFLDv2 perform real-time lane detection on highway video. UFLDv2 is now VisionPilot's only lane detection model.

<img src="media/demo_gifs/ufld_demo.gif" alt="UFLD Lane Detection Demo" width="600" height="337" />

**Extended Demo:** [Watch the full video here](https://youtu.be/Dkj-diRK334)

---

### Foxglove Visualization

See real-time LiDAR point cloud streaming and autonomous vehicle telemetry in Foxglove Studio:

<img src="media/demo_gifs/foxglove.gif" alt="Foxglove Visualization Demo" width="600" height="337" />

**Extended Demo:** [Watch the full video here](https://www.youtube.com/watch?v=4HJDvL2Q6AY)

---

> More demo videos and visualizations will be added as features are completed.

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
  - [ ] Fine-tune UFLDv2 on recorded BeamNG drives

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
