# VisionPilot Architecture

## Introduction

**VisionPilot** is a modular autonomous driving and ADAS (Advanced Driver-Assistance Systems) stack built in Python and validated in the **BeamNG.tech** simulator.

What started as a focused experiment in classical computer vision—detecting lane markings on static road images for one of my highschool classes, grew over a year of iteration into a full closed-loop driving pipeline. As the project moved into a live physics simulator, individual scripts evolved into distinct perception, sensor fusion, and control modules: combining deep learning models (YOLOv11, UFLDv2, Keras CNNs) with classical bird's-eye-view (BEV) geometry, radar-based Time-to-Collision (TTC) safety overrides, and Model Predictive Control (MPC).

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
        SENS["Sensors<br/>Camera (Front) · Radar (Front + Rear L/R)<br/>LiDAR · GPS · IMU"]:::sim
    end

    ORCH["Central Orchestrator<br/>simulation/beamng.py<br/>Sequential Loop · Model Loader · Frame-Skip"]:::core

    subgraph PERC["Perception (src/perception)"]
        LANE["Lane Detection<br/>Hybrid UFLDv2 + CV BEV<br/>Multi-Lane + Plausibility Gate"]:::active
        OBJ["Object Detection<br/>YOLO (Vehicles / Pedestrians)"]:::active
        TL["Traffic Light Detection<br/>Single-Stage YOLO"]:::active
        SIGN["Traffic Sign Pipeline<br/>YOLO Detect → Keras .h5 Classify"]:::active
    end

    subgraph FUSION["Sensor Fusion (src/sensor_fusion)"]
        RADAR["Radar Processing<br/>Front TTC (AEB/ACC) · Rear L/R (BSD)"]:::active
        LIDAR["LiDAR Processing<br/>Point Cloud / Boundaries (Experimental)"]:::legacy
        ULTRA["Ultrasonic Processing<br/>Reserved for Parking"]:::planned
    end

    subgraph CTRL["Control & Planning (src/control_planning)"]
        MPC["MPC Controller (Primary)<br/>Lateral δ + Longitudinal a"]:::active
        PID["PID + LaneKeeper (Legacy)<br/>Selectable Fallback"]:::legacy
        AEB["AEB / Cruise Arbitration<br/>TTC Override & Pedal Mapping"]:::active
    end

    subgraph OBS["Telemetry & Visualization"]
        LOG["MPC Run Logger & Diagnostics<br/>CSV · Plots · Rejected BEV Frames"]:::active
        CVWIN["OpenCV Debug Windows<br/>Lanes & Combined Detections"]:::active
        FG["Foxglove Bridge (Standby)<br/>WebSocket 3D / Telemetry Dashboard"]:::legacy
    end

    DOCKER["perception_client.py<br/>Docker Microservices Aggregator (Set Aside)"]:::planned

    CFG --> ORCH
    BNG <-->|"Vehicle Actuators & State"| ORCH
    SENS -->|"Raw Sensor Polls"| ORCH

    ORCH --> PERC
    ORCH --> FUSION
    PERC --> CTRL
    FUSION --> CTRL
    CTRL -->|"throttle, brake, steering"| ORCH

    ORCH --> LOG
    ORCH --> CVWIN
    ORCH -.->|"Optional / Standby"| FG
    ORCH -.->|"Future Offload"| DOCKER

    style SIM fill:none,stroke:#000000,stroke-width:1.2px
    style PERC fill:none,stroke:#000000,stroke-width:1.2px
    style FUSION fill:none,stroke:#000000,stroke-width:1.2px
    style CTRL fill:none,stroke:#000000,stroke-width:1.2px
    style OBS fill:none,stroke:#000000,stroke-width:1.2px
```

## 2. System Architecture

VisionPilot runs on a centralized sequential loop inside [beamng.py](../simulation/beamng.py), which orchestrates the simulation environment, sensor testing and polling, perception, sensor fusion, and control logic. Everything currently runs in a single main loop, but the architecture is designed to be modular and extensible, allowing for future features to be added or removed easily.

For the moment, I have opted to keep the system this way instead of continuing to work on implementing a microservices architecture. Although it has many benefits, getting it to a working state would have taken away time to work on much more important things like MPC integration and perception improvements.

VisionPilot is a configuration-driven setup (`config/*.yaml`), meaning the user can easily change sensor configurations, which perception models they want to run, and what weights they want to use for the MPC.

## 3. Perception Architecture

VisionPilot's perception stack is built around 4 core modules: Lane Detection, Object Detection, Traffic Light Detection, and Traffic Sign Detection & Classification.

### Lane Detection (Hybrid UFLDv2 + Classical CV)

For the lane detection I have chosen to go with a hybrid approach, combining a deep learning model (UFLDv2) with a classical computer vision approach. The deep learning model detects lane markings and outputs a mask which is fed into the same CV pipeline. The lane masks from both approaches get fed into `apply_thresholds_with_voting`, where pixel-level voting happens. The output mask is then BEV warped and cropped using a dynamic ROI based on the vehicle's speed. Using a multi-window sliding approach, the lane markings are finally detected and fitted with a polynomial. Using this approach, we can detect multiple lanes, which will aid lane change maneuvers in the future. The lane detection module also has a plausibility gate (`lane_coeffs_plausible`), which checks if the detected lanes are plausible, and if not, falls back to the last known good lane markings.

### Object Detection

For object detection, I have chosen to go with a simple YOLOv11 model, which detects vehicles, pedestrians, and other objects like traffic signs. YOLO is accurate and reliable, with fast inference speeds that won't take away too much compute from other VisionPilot modules. At the moment, VisionPilot does not actually do anything with these detections other than display them. In the future they will be used for lane change maneuvers and other behavioral decisions.

### Traffic Light Detection

Just like object detection, traffic light detection and classification is also done using a YOLO model. The model detects the traffic light and returns its state as well as bounding box. These detections are not used for any behavioral decisions yet, but will be in the future.

### Traffic Sign Detection & Classification

For traffic signs, VisionPilot uses a two-stage approach:

1. **Localization:** A standalone YOLO model trained specifically to detect signs crops all detected signs.
2. **Classification:** Cropped ROIs are passed to a Keras CNN classifier, which classifies each sign into one of 43 classes.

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

    subgraph LANE_PIPE["Hybrid Multi-Lane Pipeline (src/perception/lane_detection)"]
        direction TB
        UFLD["UFLDv2 (ResNet-18)<br/>ufld_culane_res18.pth<br/>(Cached Mask from Prev Tick)"]:::dl
        THRESH["Thresholding + Voting<br/>apply_thresholds_with_voting<br/>(CV + UFLD Mask)"]:::cv
        BEV["Dynamic ROI & BEV Warp<br/>get_src_points(speed, steer)<br/>perspective_warp"]:::cv
        DASH["Dashed Gap Fill<br/>detect_lane_type + fill_dashed_lane_gaps"]:::cv
        SLIDE["Multi-Lane Sliding Window<br/>detect_multiple_lanes (3 → 1 fallback)<br/>+ get_current_lane"]:::cv
        METRICS["Curve & Offset Metrics<br/>center_coeffs (c0..c3)<br/>deviation, curvature_radius"]:::cv
        GATE["Plausibility Gate (MPC)<br/>lane_coeffs_plausible<br/>Reject / Jump Diagnostics"]:::gate

        UFLD -->|"ufld_mask"| THRESH
        THRESH --> BEV --> DASH --> SLIDE --> METRICS --> GATE
    end

    subgraph OBJ_PIPE["Object Detection"]
        YOLO_OBJ["YOLOv11 / YOLO<br/>object_detection.pt<br/>conf ≥ 0.40"]:::dl
    end

    subgraph TL_PIPE["Traffic Light (Single-Stage)"]
        YOLO_TL["YOLO Detect + Classify<br/>traffic_light_detection.pt<br/>conf ≥ 0.20"]:::dl
    end

    subgraph SIGN_PIPE["Traffic Sign (Two-Stage)"]
        direction LR
        YOLO_SIGN["Stage 1: YOLO Detect<br/>traffic_sign_detection.pt<br/>conf ≥ 0.45"]:::dl
        CNN_SIGN["Stage 2: Keras CNN<br/>traffic_sign_classification.h5<br/>Crop ROI → Sign Class"]:::dl
        YOLO_SIGN -->|"Cropped Sign BBox"| CNN_SIGN
    end

    OUT_LANE["Lane State → MPC / PID"]:::out
    OUT_DET["Combined Detections<br/>OpenCV Overlay / Future Planner"]:::out

    CAM --> UFLD
    CAM --> THRESH
    CAM --> YOLO_OBJ
    CAM --> YOLO_TL
    CAM --> YOLO_SIGN

    GATE --> OUT_LANE
    YOLO_OBJ --> OUT_DET
    YOLO_TL --> OUT_DET
    CNN_SIGN --> OUT_DET

    style LANE_PIPE fill:none,stroke:#000000,stroke-width:1.2px
    style OBJ_PIPE fill:none,stroke:#000000,stroke-width:1.2px
    style TL_PIPE fill:none,stroke:#000000,stroke-width:1.2px
    style SIGN_PIPE fill:none,stroke:#000000,stroke-width:1.2px
```

## 4. Sensor Processing & Safety

This is probably the area where the most progress and improvement can be done for VisionPilot. Right now, the system performs **single-sensor safety arbitration** rather than true multi-sensor fusion: we use the front radar independently to compute Time-to-Collision (TTC) for Automatic Emergency Braking (and soon Adaptive Cruise Control), overriding MPC throttle and brake commands when a collision is imminent.

Combining multiple sensors (front/rear radars, LiDAR, and camera detections) into a shared representation of the environment—such as using the 2 rear radars for blind spot detection and LiDAR for 3D object detection—is planned for future iterations.

## 5. Control & Planning

The control side of VisionPilot has seen the most amount of progress and improvements—from further tuning of the [PID controller](../src/control_planning/lateral_control/pid_controller.py), to now switching over to a [Model Predictive Control (MPC)](../src/control_planning/lateral_control/mpc_controller.py) approach. Although the lane detection would be good enough, the PID controller was always a point of failure, from oscillations to overshooting, or just not being able to follow the lane markings at all. It also wasn't "smart" by any means. MPC handles coupled lateral and longitudinal dynamics much better than PID, though it introduces its own challenges—including model accuracy, computational overhead, constraint selection, and weight tuning. It also gives VisionPilot a foundation for future improvements like lane change maneuvers and traffic avoidance.
From just using baseline MPC weights and configs, there has already been huge improvements in the control side of VisionPilot. I was initially hesitant to implement something I dont truly understand, so I waited until I had a good understanding of how MPC works, and how to tune it.

Radar AEB always overrides the MPC's throttle and brake commands if a collision is iminent, and will apply appropriate braking. Additionally if lanes are lost for too long, instead of keeping acceleration the system goes into coasting mode.

## 6. Data Flow & Telemetry

Every tick in [beamng.py](../simulation/beamng.py) follows a deterministic, sequential pipeline from simulation step to vehicle actuation:

1. **Simulation Step & Sensor Polling:** BeamNGpy advances the physics engine, then the orchestrator polls the front RGB camera, vehicle state (speed, position, direction), and active radars (plus LiDAR if enabled).
2. **Perception & State Caching:** Enabled perception modules run on their configured frame-skip intervals. To keep the controller fed on skipped frames—or when a detection is rejected—the loop maintains a tick state cache for the last valid lane coefficients, deviation, UFLD mask, and lost-lane count. Notably, the CV lane pipeline consumes the UFLD mask from the previous tick, and UFLDv2 refreshes it afterward for the next pass.
3. **Control Arbitration & Actuation:** The active lateral controller (MPC or legacy PID) computes steering and target acceleration, while adaptive mode checks front radar TTC to override throttle and brake if a collision is imminent. If the lost-lane count exceeds the maximum threshold, MPC resets and the vehicle coasts. Final throttle, brake, and steering values are sent to BeamNG.
4. **Telemetry, Logging & Visualization:** The Foxglove WebSocket bridge is also wired here for 3D and telemetry streaming, though it is currently on standby.

```mermaid
%%{init: {'flowchart': {'curve': 'stepAfter', 'nodeSpacing': 25, 'rankSpacing': 35}}}%%
flowchart TB
    classDef step fill:#f1f5f9,stroke:#000000,stroke-width:1.4px,color:#0f172a
    classDef proc fill:#eff6ff,stroke:#000000,stroke-width:1.2px,color:#0f172a
    classDef state fill:#ecfdf5,stroke:#000000,stroke-width:1.2px,color:#0f172a
    classDef warn fill:#f8fafc,stroke:#000000,stroke-width:1.2px,color:#1e293b
    classDef standby fill:#f8fafc,stroke:#000000,stroke-width:1px,stroke-dasharray: 3 3,color:#64748b

    S1["1. Step Simulation<br/>beamng.control.step(10)"]:::step
    S2["2. Poll Sensors & Vehicle State<br/>Camera RGB · Vehicle Speed & Pose<br/>Front & Rear Radars · LiDAR (optional)"]:::step

    S3["3. Sequential Perception (Frame-Skip Gated)<br/>Object / TL / Sign YOLO → Detections<br/>CV Lane (uses cached ufld_mask) → Lane Metrics<br/>UFLDv2 → Refreshes ufld_mask for Next Tick"]:::proc

    CACHE[("Tick State Cache<br/>last_center_coeffs · lane_lost_ticks<br/>last_deviation · last_ufld_mask")]:::state

    subgraph S4["4. Control Arbitration"]
        direction LR
        LAT["Lateral Control<br/>MPC (delta, accel) if lane valid<br/>else Coast/Reset · PID (legacy)"]:::proc
        LON["Longitudinal Control<br/>Adaptive: Radar Front TTC → AEB Brake / Warn<br/>Cruise: accel_to_pedals (MPC) or Speed PID"]:::warn
    end

    S5["5. Vehicle Actuation<br/>vehicle.control(throttle, brake, steering)"]:::step

    subgraph S6["6. Post-Step Outputs & Telemetry"]
        direction LR
        LOG["MPCRunLog + Diagnostics<br/>CSV, Summary Plots, BEV PNGs"]:::proc
        UI["OpenCV Windows<br/>CV Lanes + Combined Detections"]:::proc
        BSD["Rear Radar BSD<br/>Left / Right Blind-Spot Warnings"]:::proc
        FG["Foxglove Bridge (Standby)<br/>Image, Control, Pose over WebSocket"]:::standby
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

### Hybrid Lane Detection vs. Either Or

I chose to go with a hybrid approach for lane detection, since both approaches have their own strengths and weaknesses. The deep learning model can handle faint lane markings or shadows very well, but means the entire system has more moving parts and requires more compute. The classical CV approach is faster, but can be much harder to tune thresholds for and can easily fail from noise like a roadside bush or stray pixels. Combining both through pixel-level voting works well in practice and logically—if all methods agree on a pixel, it is genuinely a lane. The trade-off is having to maintain perspective calibration, voting thresholds, and a plausibility gate instead of relying on a single model.

### Frame-Skipping + State Caching vs. Every-Frame Inference

Running heavy YOLO and UFLDv2 models on every single simulation tick would bog down the main loop and hurt responsiveness. Instead, VisionPilot uses frame-skipping flags so each detector only runs every few frames, while caching the last valid lane and mask outputs for the ticks in between. This keeps the control loop fast and responsive, with the trade-off that perception data can be a few ticks behind between refreshes.

