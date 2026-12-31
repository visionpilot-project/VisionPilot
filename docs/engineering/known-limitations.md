# VisionPilot's Known Limitations

This document outlines the current limitations of VisionPilot, including environment constraints, perception weaknesses, control limitations, and simulation dependencies. It distinguishes known shortcomings from features that have not yet been implemented. For full system context, see [Architecture](../architecture.md).

## Environment & Map Constraints

- **Highway-Only, Two Maps**: VisionPilot is designed for highway driving. The lane model was trained and tested on the Italy and West Coast USA maps only. It may work on other maps, but that has not been checked, and it will not perform well in urban or rural environments.

- **Forks, Merges & Sharp Turns**: Ordinary highway curves work, but at forks, merges and tight bends the lane model can pick a different line as the ego lane.

- **Tunnels**: BeamNG's road data has no lane lines inside most tunnels, so only the entrances are in the training data. One tunnel run worked, with some shakiness on the outermost lane lines.

- **BeamNG.Tech**: Only validated in BeamNG.Tech, meaning Carla or real world deployment is not yet implemented.

## Vehicle & Sensor Hardware

- **Single Vehicle (ETK800)**: The lane model was only trained with the ETK800's front camera, and the ground-plane projection depends on the camera height and pitch in `config/sensors.yaml`. Other vehicles and camera heights have not been tested with it.

- **Traffic Signs**: The sign model was trained and tested on the Italy map only, with the ETK800's `camera_sign`. US signs (mph) are not trained yet. It looks at single frames, so an occasional wrong reading is possible.

- **Forward View Only**: VisionPilot only looks ahead, with the front camera and a zoomed camera for traffic signs. More cameras are not needed unless we pivot to end-to-end (Tesla-style).

## Speed & Control Boundaries

- **High-Speed Lane Loss (>50 km/h)**: VisionPilot has been tested reliably around 45 km/h, but above 50–70 km/h it starts losing lanes. Because of frame-skipping and sequential inference latency, the vehicle travels farther between updates, and the polynomial fit struggles to keep up at higher speeds.

- **No Traffic or Obstacle Constraints in MPC**: Object, sign, and traffic light detections are display-only right now. The MPC only tracks lane geometry. Emergency braking from the front radar can override its throttle and brake, but there is no obstacle avoidance or lane-change planning around other traffic yet.

- **Emergency Braking (AEB)**: AEB only looks at a straight corridor in front of the car, so in tight curves it can brake for objects next to the road or miss a car ahead. The current logic was checked with synthetic radar data and still needs testing and tuning in BeamNG.

- **Adaptive Cruise Control**: ACC only works with the PID controller. With the MPC, the car holds its target speed and relies on AEB behind slower traffic.

## System & Runtime Bottlenecks

- **Sequential In-Process Execution**: All models and controllers share the single main loop in `beamng.py`, which caps overall FPS and causes perception outputs to be a few ticks stale when frame-skipping is active.

- **No Temporal Object Tracking**: Detections run frame-by-frame without a Kalman filter or tracker, which can cause bounding boxes and detections to flicker between ticks.