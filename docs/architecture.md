# VisionPilot Architecture

## Introduction

**VisionPilot** is a modular autonomous driving and ADAS (Advanced Driver-Assistance Systems) stack built in Python and validated in the **BeamNG.tech** simulator.

What started as a focused experiment in classical computer vision—detecting lane markings on static road images for one of my highschool classes, grew over a year of iteration into a full closed-loop driving pipeline. As the project moved into a live physics simulator, individual scripts evolved into distinct perception, sensor fusion, and control modules: combining deep learning models (YOLOv11, UFLDv2, Keras CNNs) with ground-plane lane geometry, radar-based Time-to-Collision (TTC) safety overrides, and Model Predictive Control (MPC).

The primary goal of VisionPilot is **reliable, closed-loop highway driving in simulation**, serving as both a hands-on testbed for autonomous driving algorithms and a transparent engineering sandbox.

## System Overview

```mermaid
%%{init: {'flowchart': {'curve': 'stepAfter', 'nodeSpacing': 25, 'rankSpacing': 35}}}%%
flowchart TD
    classDef sim fill:#f1f5f9,stroke:#000000,stroke-width:1.5px,color:#0f172a
    classDef core fill:#ecfdf5,stroke:#000000,stroke-width:1.5px,color:#0f172a
    classDef active fill:#eff6ff,stroke:#000000,stroke-width:1.2px,color:#0f172a
    classDef legacy fill:#f8fafc,stroke:#000000,stroke-width:1.2px,stroke-dasharray: 4 3,color:#334155
    classDef planned fill:#f8fafc,stroke:#000000,stroke-width:1px,stroke-dasharray: 3 3,color:#475569
    classDef cfg fill:#f1f5f9,stroke:#000000,stroke-width:1px,color:#0f172a

    CFG["YAML Configs<br/>config/*.yaml<br/>(beamng, sensors, perception, control, scenarios)"]:::cfg

    subgraph SIM["Simulation Environment (BeamNG.tech)"]
        BNG["BeamNGpy Engine<br/>Scenario & Vehicle Physics"]:::sim
        SENS["Sensors<br/>Camera (Front + Zoomed Sign) · Radar (Front + Rear L/R)<br/>LiDAR · GPS · IMU"]:::sim
    end

    ORCH["Central Orchestrator<br/>simulation/beamng.py<br/>Sequential Loop · Model Loader · Frame-Skip"]:::core

    subgraph PERC["Perception (src/perception)"]
        LANE["Lane Detection<br/>UFLDv2 Only + Ground-Plane Lane Fit<br/>Plausibility Gate"]:::active
        OBJ["Object Detection<br/>YOLO (Vehicles / Pedestrians)"]:::active
        TL["Traffic Light Detection<br/>Single-Stage YOLO"]:::active
        SIGN["Traffic Sign Pipeline<br/>YOLO26s Detect + Classify"]:::active
    end

    subgraph FUSION["Sensor Fusion (src/sensor_fusion)"]
        RADAR["Radar Processing<br/>Front TTC (AEB/ACC) · Rear L/R (BSD)"]:::active
        LIDAR["LiDAR Processing<br/>Point Cloud / Boundaries (Experimental)"]:::legacy
        ULTRA["Ultrasonic Processing<br/>Reserved for Parking"]:::planned
    end

    subgraph CTRL["Control & Planning (src/control_planning)"]
        MPC["MPC Controller (Primary)<br/>Lateral δ + Longitudinal a"]:::active
        PID["PID + LaneKeeper (Baseline)<br/>Selectable Fallback"]:::legacy
        AEB["AEB / Cruise Arbitration<br/>TTC Override & Pedal Mapping"]:::active
    end

    subgraph OBS["Telemetry & Visualization"]
        CVWIN["OpenCV Debug Windows (Optional)<br/>UFLD Lane Overlay & Combined Detections"]:::active
        FG["Foxglove Bridge<br/>WebSocket 3D / Telemetry"]:::active
    end

    CFG --> ORCH
    BNG <-->|"Vehicle Actuators & State"| ORCH
    SENS -->|"Raw Sensor Polls"| ORCH

    ORCH --> PERC
    ORCH --> FUSION
    PERC --> CTRL
    FUSION --> CTRL
    CTRL -->|"throttle, brake, steering"| ORCH

    ORCH --> CVWIN
    ORCH --> FG

    style SIM fill:none,stroke:#000000,stroke-width:1.2px
    style PERC fill:none,stroke:#000000,stroke-width:1.2px
    style FUSION fill:none,stroke:#000000,stroke-width:1.2px
    style CTRL fill:none,stroke:#000000,stroke-width:1.2px
    style OBS fill:none,stroke:#000000,stroke-width:1.2px
```

## 2. System Architecture

VisionPilot runs on a centralized sequential loop inside [beamng.py](../simulation/beamng.py), which orchestrates the simulation environment, sensor testing and polling, perception, sensor fusion, and control logic. Everything currently runs in a single main loop, but the architecture is designed to be modular and extensible, allowing for future features to be added or removed easily.

VisionPilot is a configuration-driven setup (`config/*.yaml`), meaning the user can easily change sensor configurations, which perception models they want to run, and what weights they want to use for the MPC.

## 3. Perception Architecture

VisionPilot's perception stack is built around 4 core modules: Lane Detection, Object Detection, Traffic Light Detection, and Traffic Sign Detection & Classification.

### Lane Detection (UFLDv2 Only)

Lane detection is handled entirely by UFLDv2 (ResNet-18). The model outputs lane line points for up to four slots relative to the vehicle: the left and right ego lane lines, plus the outer lines of the neighbouring lanes. Those image points are projected onto the road plane through a flat-road pinhole camera model (`GroundCamera`), and each ego line is fitted with a polynomial in metres (`LaneFitter`). The lane center polynomial is derived from both ego lines, or from a single line plus the remembered lane width if only one is visible. Fits are rejected if the lane width is out of range or the two lines are not parallel. The lane center is then passed through the plausibility gate (`lane_coeffs_plausible`), which checks if the detected lane is plausible, and if not, falls back to the last known good lane center before the MPC sees it. Since the outer lines are detected as well, multi-lane information remains available for future lane change maneuvers.

The earlier classical CV pipeline (color thresholding, pixel-level voting, dynamic ROI, BEV warp and multi-window sliding search) has been removed. See [Key Design Decisions](#7-key-design-decisions--trade-offs) for why.

**Fine-tuning on BeamNG:** The CULane pretrained weights struggle in some scenarios, especially low light and tunnels. UFLDv2 was therefore fine-tuned on BeamNG footage with labels generated from the road network, and these weights are now the default. See the [README](../README.md#ufldv2-fine-tuning-on-beamng) for the results and what is not solved yet.

### Object Detection

For object detection, I have chosen to go with a simple YOLOv11 model, which detects vehicles, pedestrians, and other objects like traffic signs. YOLO is accurate and reliable, with fast inference speeds that won't take away too much compute from other VisionPilot modules. At the moment, VisionPilot does not actually do anything with these detections other than display them. In the future they will be used for lane change maneuvers and other behavioral decisions.

### Traffic Light Detection

Just like object detection, traffic light detection and classification is also done using a YOLO model. The model detects the traffic light and returns its state as well as bounding box. These detections are not used for any behavioral decisions yet, but will be in the future.

### Traffic Sign Detection & Classification

Traffic signs are found and read by a single YOLO26s model, fine-tuned on BeamNG footage with automatically generated labels (Italy map). It replaces the earlier YOLO detector plus Keras CNN classifier: one model instead of two, and it knows the signs that appear in BeamNG. Besides the speed limits it knows 25 other sign types, such as stop, give way, no entry and one way.

The model gets its images from a separate `camera_sign` (see `config/sensors.yaml`): same position as the front camera but with 3x zoom, so signs are large enough to read from about 50 m. A sign that is still too small to read is reported as "Speed sign" or "Other sign". The boxes are converted to front camera pixels for display.

Like object and traffic light detections, sign detections are not used for behavioral decisions yet. Currently, traffic sign detections from the object detection model merge together with the standalone model, this will most likely change once the main object detection model is strong enough on its own.

```mermaid
%%{init: {'flowchart': {'curve': 'stepAfter', 'nodeSpacing': 25, 'rankSpacing': 35}}}%%
flowchart LR
    classDef input fill:#f1f5f9,stroke:#000000,stroke-width:1.5px,color:#0f172a
    classDef dl fill:#eff6ff,stroke:#000000,stroke-width:1.2px,color:#0f172a
    classDef cv fill:#ecfdf5,stroke:#000000,stroke-width:1.2px,color:#0f172a
    classDef gate fill:#f8fafc,stroke:#000000,stroke-width:1.2px,color:#334155
    classDef out fill:#f1f5f9,stroke:#000000,stroke-width:1.2px,color:#1e293b

    CAM["Front Camera Frame<br/>RGB / BGR (camera.poll)"]:::input
    SIGNCAM["Sign Camera Frame<br/>1920x640, 3x Zoom"]:::input

    subgraph LANE_PIPE["UFLDv2-Only Lane Pipeline (src/perception/lane_detection)"]
        direction TB
        UFLD["UFLDv2 (ResNet-18)<br/>ufld_beamng_res18.pth<br/>(Fine-Tuned on BeamNG)"]:::dl
        PTS["Lane Points per Slot<br/>Outer L · Ego L · Ego R · Outer R"]:::cv
        GROUND["Ground-Plane Projection<br/>GroundCamera.image_to_ground<br/>(Image Points → Road Metres)"]:::cv
        FIT["Lane Line Fit<br/>LaneFitter.fit_line<br/>Polynomial in Metres"]:::cv
        CENTER["Lane Center<br/>Both Ego Lines or One Line + Lane Width<br/>center_coeffs (c0..c3)"]:::cv
        GATE["Plausibility Gate (MPC)<br/>lane_coeffs_plausible<br/>Reject / Jump Diagnostics"]:::gate

        UFLD --> PTS --> GROUND --> FIT --> CENTER --> GATE
    end

    subgraph OBJ_PIPE["Object Detection"]
        YOLO_OBJ["YOLOv11 / YOLO<br/>object_detection.pt<br/>conf ≥ 0.40"]:::dl
    end

    subgraph TL_PIPE["Traffic Light (Single-Stage)"]
        YOLO_TL["YOLO Detect + Classify<br/>traffic_light_detection.pt<br/>conf ≥ 0.20"]:::dl
    end

    subgraph SIGN_PIPE["Traffic Sign (Single-Stage)"]
        YOLO_SIGN["YOLO26s Detect + Classify<br/>traffic_sign.pt<br/>(Fine-Tuned on BeamNG)<br/>conf ≥ 0.40"]:::dl
    end

    OUT_LANE["Lane State → MPC / PID"]:::out
    OUT_DET["Combined Detections<br/>OpenCV Overlay / Future Planner"]:::out

    CAM --> UFLD
    CAM --> YOLO_OBJ
    CAM --> YOLO_TL
    SIGNCAM --> YOLO_SIGN

    GATE --> OUT_LANE
    YOLO_OBJ --> OUT_DET
    YOLO_TL --> OUT_DET
    YOLO_SIGN --> OUT_DET

    style LANE_PIPE fill:none,stroke:#000000,stroke-width:1.2px
    style OBJ_PIPE fill:none,stroke:#000000,stroke-width:1.2px
    style TL_PIPE fill:none,stroke:#000000,stroke-width:1.2px
    style SIGN_PIPE fill:none,stroke:#000000,stroke-width:1.2px
```

## 4. Sensor Processing & Safety

This is probably the area where the most progress and improvement can be done for VisionPilot. Right now, the system performs **single-sensor safety arbitration** rather than true multi-sensor fusion: we use the front radar independently for Automatic Emergency Braking, overriding the MPC throttle and brake commands when a collision is imminent.

AEB follows the nearest object in a straight corridor in front of the car and gets the closing speed from how its distance changes between ticks. It brakes partially below a Time-to-Collision (TTC) of 2 s, and fully below 1 s or when avoiding the object needs more than 5 m/s^2 of deceleration. The thresholds are in `config/perception.yaml`. Since the corridor is straight, objects next to the road can trigger it in tight curves, and an object ahead can be missed there.

Combining multiple sensors (front/rear radars, LiDAR, and camera detections) into a shared representation of the environment—such as using the 2 rear radars for blind spot detection and LiDAR for 3D object detection—is planned for future iterations.

## 5. Control & Planning

The control side of VisionPilot has seen the most amount of progress and improvements—from further tuning of the [PID controller](../src/control_planning/lateral_control/pid_controller.py), to now switching over to a [Model Predictive Control (MPC)](../src/control_planning/lateral_control/mpc_controller.py) approach. Although the lane detection would be good enough, the PID controller was always a point of failure, from oscillations to overshooting, or just not being able to follow the lane markings at all. It also wasn't "smart" by any means. MPC handles coupled lateral and longitudinal dynamics much better than PID, though it introduces its own challenges—including model accuracy, computational overhead, constraint selection, and weight tuning. It also gives VisionPilot a foundation for future improvements like lane change maneuvers and traffic avoidance.
From just using baseline MPC weights and configs, there has already been huge improvements in the control side of VisionPilot. I was initially hesitant to implement something I dont truly understand, so I waited until I had a good understanding of how MPC works, and how to tune it.

Radar AEB runs with both controllers and in every speed control mode. It overrides the throttle and brake commands if a collision is imminent, while steering stays with the controller. Adaptive Cruise Control only works with the PID controller for now. Additionally if lanes are lost for too long, instead of keeping acceleration the system goes into coasting mode.

## 6. Data Flow & Telemetry

Every tick in [beamng.py](../simulation/beamng.py) follows a deterministic, sequential pipeline from simulation step to vehicle actuation:

1. **Simulation Step & Sensor Polling:** BeamNGpy advances the physics engine, then the orchestrator polls the front RGB camera, vehicle state (speed, position, direction), and active radars (plus LiDAR if enabled).
2. **Perception & State Caching:** Enabled perception modules run on their configured frame-skip intervals. To keep the controller fed on skipped frames—or when a detection is rejected—the loop maintains a tick state cache for the last valid lane coefficients, deviation, and lost-lane count. UFLDv2 inference and the lane fit happen on the same tick, so there is no one-tick hand-off between a mask and a second pipeline anymore.
3. **Control Arbitration & Actuation:** The active lateral controller (MPC, or the PID baseline) computes steering and target acceleration, then AEB checks the front radar and overrides throttle and brake if a collision is imminent. If the lost-lane count exceeds the maximum threshold, MPC resets and the vehicle coasts. Final throttle, brake, and steering values are sent to BeamNG.
4. **Telemetry, Logging & Visualization:** The Foxglove bridge runs its WebSocket server inside the simulation process and sends the car model, lane lines, planned path, LiDAR points, annotated camera image and controls of each tick. The OpenCV windows are optional and off by default.

```mermaid
%%{init: {'flowchart': {'curve': 'stepAfter', 'nodeSpacing': 25, 'rankSpacing': 35}}}%%
flowchart TB
    classDef step fill:#f1f5f9,stroke:#000000,stroke-width:1.4px,color:#0f172a
    classDef proc fill:#eff6ff,stroke:#000000,stroke-width:1.2px,color:#0f172a
    classDef state fill:#ecfdf5,stroke:#000000,stroke-width:1.2px,color:#0f172a
    classDef warn fill:#f8fafc,stroke:#000000,stroke-width:1.2px,color:#1e293b

    S1["1. Step Simulation<br/>beamng.control.step(10)"]:::step
    S2["2. Poll Sensors & Vehicle State<br/>Camera RGB · Vehicle Speed & Pose<br/>Front & Rear Radars · LiDAR (optional)"]:::step

    S3["3. Sequential Perception (Frame-Skip Gated)<br/>Object / TL / Sign YOLO → Detections<br/>UFLDv2 → Lane Points → Ground-Plane Fit → Lane Center"]:::proc

    CACHE[("Tick State Cache<br/>last_center_coeffs · lane_lost_ticks<br/>last_deviation")]:::state

    subgraph S4["4. Control Arbitration"]
        direction LR
        LAT["Lateral Control<br/>MPC (delta, accel) if lane valid<br/>else Coast/Reset · PID (baseline)"]:::proc
        LON["Longitudinal Control<br/>Cruise: accel_to_pedals (MPC) or Speed PID<br/>Adaptive: Radar Gap → Speed PID<br/>AEB: Front Radar overrides Throttle / Brake"]:::warn
    end

    S5["5. Vehicle Actuation<br/>vehicle.control(throttle, brake, steering)"]:::step

    subgraph S6["6. Post-Step Outputs & Telemetry"]
        direction LR
        UI["OpenCV Windows (optional)<br/>UFLD Lane Overlay + Combined Detections"]:::proc
        BSD["Rear Radar BSD<br/>Left / Right Blind-Spot Warnings"]:::proc
        FG["Foxglove Bridge<br/>Car Model, Lanes, Path, LiDAR, Camera, Controls"]:::proc
    end

    S1 --> S2 --> S3
    S3 <--> CACHE
    CACHE --> LAT
    S2 --> LON
    LAT --> S5
    LON --> S5
    S5 --> S6
    S6 -.->|"Next Control Tick"| S1

    style S4 fill:none,stroke:#000000,stroke-width:1.2px
    style S6 fill:none,stroke:#000000,stroke-width:1.2px
```

## 7. Key Design Decisions & Trade-offs

### UFLDv2-Only vs. Hybrid Lane Detection

VisionPilot started with a hybrid approach and now uses UFLDv2 only. My original reasoning for the hybrid is kept below:

> I chose to go with a hybrid approach for lane detection, since both approaches have their own strengths and weaknesses. The deep learning model can handle faint lane markings or shadows very well, but means the entire system has more moving parts and requires more compute. The classical CV approach is faster, but can be much harder to tune thresholds for and can easily fail from noise like a roadside bush or stray pixels. Combining both through pixel-level voting works well in practice and logically—if all methods agree on a pixel, it is genuinely a lane. The trade-off is having to maintain perspective calibration, voting thresholds, and a plausibility gate instead of relying on a single model.

Honestly, this is something I should have done earlier. I was trying to hold onto classical CV for no good reason, and that was a mistake: it cost time for not-so-good results. That said, I wouldn't say I should have gone UFLD-only from the start, since building the CV pipeline taught me a lot about lane geometry, and that knowledge carried directly into the ground-plane lane fit that replaced it.

Going UFLD-only removes the perspective calibration, color/voting thresholds and BEV tuning. The stock UFLDv2 weights still struggled in low light and tunnels, which is where the hybrid was supposed to help. Rather than bring CV back, I fine-tuned UFLDv2 on the BeamNG domain. The plausibility gate and the MPC's lost-lane coasting remain as safety nets.

### Frame-Skipping + State Caching vs. Every-Frame Inference

Running heavy YOLO and UFLDv2 models on every single simulation tick would bog down the main loop and hurt responsiveness. Instead, VisionPilot uses frame-skipping flags so each detector only runs every few frames, while caching the last valid lane outputs for the ticks in between. This keeps the control loop fast and responsive, with the trade-off that perception data can be a few ticks behind between refreshes.

