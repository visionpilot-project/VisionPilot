# VisionPilot's Known Limitations

This document outlines the current limitations of VisionPilot, including environment constraints, perception weaknesses, control limitations, and simulation dependencies. It distinguishes known shortcomings from features that have not yet been implemented. For full system context, see [Architecture](../architecture.md).

## Environment & Map Constraints

- **Highway-Only & Italy Map**: VisionPilot is currently designed for highway driving and has been tested exclusively on the Italy map within BeamNG.Tech. It will not perform well in urban or rural environments. CV lane detection like the ROI, perspective warp, and thresholds, are tuned specifically for the Italy highway at the moment. This is done to have an initial baseline working, before expanding into other lane markings, and more difficult scenarios. Expanding to other maps or city roads requires recalibration, but can be done.

- **Sharp Intersections & Turns**: Highway curves work, but sharper turns/corners fail because the BEV polynomial fit and sliding window assume continuous, forward-extending lane lines.

- **Low Light & Shadow Intensity**: Even though UFLDv2 handles low light and shadows better, it's coupled with classical CV in a hybrid approach, meaning if one of them drops out, the system doesn't just rely on one to drive. Once one of them is clearly better, this will change, but for now I wanted the lane detection to be more robust.

- **BeamNG.Tech**: Only validated in BeamNG.Tech, meaning Carla or real world deployment is not yet implemented.

## Vehicle & Sensor Hardware

- **Single Vehicle calibration (ETK800)**: ROI and BEV geometry are tuned specifically for ETK's mounting position. Switching to another vehicle, while keeping realistic camera mounting (Top of the windshield, centered), will require recalibration. This is definitely fixable, and will be done once everything else is working well.

- **Single Camera**: VisionPilot currently only uses a single front-facing camera. More cameras are not needed unless we pivot to end-to-end (Tesla-style).

## Speed & Control Boundaries

- **High-Speed Lane Loss (>50 km/h)**: VisionPilot has been tested reliably around 30 km/h, but above 50–70 km/h it starts losing lanes. Because of frame-skipping and sequential inference latency, the vehicle travels farther between updates, and the BEV lookahead and polynomial fit struggle to keep up at higher speeds.

- **No Traffic or Obstacle Constraints in MPC**: Object, sign, and traffic light detections are display-only right now. The MPC only tracks lane geometry, while front radar TTC handles emergency braking, but there is no obstacle avoidance or lane-change planning around other traffic yet.

## System & Runtime Bottlenecks

- **Sequential In-Process Execution**: All models and controllers share the single main loop in `beamng.py`, which caps overall FPS and causes perception outputs to be a few ticks stale when frame-skipping is active.

- **No Temporal Object Tracking**: Detections run frame-by-frame without a Kalman filter or tracker, which can cause bounding boxes and detections to flicker between ticks.