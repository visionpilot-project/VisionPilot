import sys
import os
import traceback
import yaml
import logging

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from control_planning.lateral_control.pid_controller import PIDController, LaneKeepingController
from control_planning.lateral_control.mpc_controller import MPCController, lane_coeffs_plausible
from utils.mpc_logger import MPCRunLog
from utils.lane_diagnostics import save_lane_diagnostic

MAX_DIAG_FRAMES = 300  # cap on diagnostic images per run

from beamngpy import BeamNGpy, Scenario, Vehicle
from beamngpy.sensors import Camera, Lidar, Radar, GPS, AdvancedIMU
from foxglove.schemas import Color

from ultralytics import YOLO
import tensorflow as tf
from tensorflow.keras.models import load_model

import torch
import numpy as np
import time
import math
import cv2
from scipy.spatial.transform import Rotation as R

print("[Main] Loading local models...")
# loaded models locally to bypass docker
local_models = {}
local_models['vehicle'] = YOLO('models/object_detection/object_detection.pt')
local_models['traffic_light'] = YOLO('models/traffic_light/traffic_light_detection.pt')
local_models['sign_detect'] = YOLO('models/traffic_sign/traffic_sign_detection.pt')
local_models['sign_classify'] = load_model('models/traffic_sign/traffic_sign_classification.h5')

# UFLD model is lazy-loaded in lane detection module (on first frame)

import sys
sys.modules['__main__'].MODELS = local_models

from src.perception.object_detection.main import process_frame as object_process
from src.perception.traffic_light_detection.main import process_frame as tl_process
from src.perception.sign_detection.main import process_frame as sign_process
from src.perception.lane_detection.main import process_frame_cv as cv_lane_process, process_frame_ufld
from src.perception.lane_detection.cv.perspective import perspective_warp, get_src_points

from src.sensor_fusion.lidar.main import process_frame as lidar_process_frame
from src.sensor_fusion.radar.main import process_frame as radar_process_frame
from src.sensor_fusion.radar.main import process_bsd_frame as radar_bsd_process

from simulation.foxglove_integration.bridge_instance import bridge

logger = logging.getLogger(__name__)

# removed redundant MODELS = {} 

def yaw_to_quat(yaw_deg):
    """
    Convert yaw angle in degrees to a quaternion representation for vehicle orientation.
    Args:
        yaw_deg (float): Yaw angle in degrees
    Returns:
        tuple: Quaternion (x, y, z, w)
    """
    yaw = math.radians(yaw_deg)
    w = math.cos(yaw / 2)
    z = math.sin(yaw / 2)
    return (0.0, 0.0, z, w)

def yaw_rad_to_quaternion(yaw_rad):
    """
    Convert yaw angle in radians to a quaternion representation for vehicle orientation.
    Args:
        yaw_rad (float): Yaw angle in radians
    Returns:
        tuple: Quaternion (x, y, z, w)
    """
    w = math.cos(yaw_rad / 2)
    z = math.sin(yaw_rad / 2)
    return (0.0, 0.0, z, w)

def get_timestamp_ns():
    """
    Get current timestamp in nanoseconds since epoch.
    Returns:
        int: Timestamp in nanoseconds
    """
    return int(time.time_ns())

def load_config():
    """Load all configuration files."""
    config_path = os.path.join(os.path.dirname(__file__), '..', 'config')
    
    with open(os.path.join(config_path, 'beamng.yaml'), 'r') as f:
        beamng_config = yaml.safe_load(f)
    with open(os.path.join(config_path, 'scenarios.yaml'), 'r') as f:
        scenarios_config = yaml.safe_load(f)
    with open(os.path.join(config_path, 'sensors.yaml'), 'r') as f:
        sensors_config = yaml.safe_load(f)
    with open(os.path.join(config_path, 'control.yaml'), 'r') as f:
        control = yaml.safe_load(f)
    with open(os.path.join(config_path, 'perception.yaml'), 'r') as f:
        perception_config = yaml.safe_load(f)

    return beamng_config, scenarios_config, sensors_config, control, perception_config


def sim_setup(map_name='west_coast_usa', scenario_type='highway', vehicle_name='q8_andronisk'):
    """
    Setup BeamNG simulation, scenario, vehicle, spawn point and sensors.
    Args:
        map_name (str): Name of the map ('west_coast_usa' or 'italy')
        scenario_type (str): Scenario type ('highway' or 'city')
        vehicle_name (str): Name of the vehicle to use ('etk800' or 'q8_andronisk')
    """
    beamng_config, scenarios_config, sensors_config, _, _ = load_config()
    
    if map_name not in scenarios_config['maps']:
        raise ValueError(f"Map '{map_name}' not found in config. Available maps: {list(scenarios_config['maps'].keys())}")
    
    map_cfg = scenarios_config['maps'][map_name]
    
    if scenario_type not in map_cfg or scenario_type not in ['highway', 'city']:
        raise ValueError(f"Scenario type '{scenario_type}' not found for map '{map_name}'. Available: {list(map_cfg.keys())}")
    
    scenario_cfg = map_cfg[scenario_type]
    
    if vehicle_name not in beamng_config['vehicles']:
        raise ValueError(f"Vehicle '{vehicle_name}' not found in config. Available vehicles: {list(beamng_config['vehicles'].keys())}")
    
    vehicle_cfg = beamng_config['vehicles'][vehicle_name]
    
    sim_cfg = beamng_config['simulation']
    beamng = BeamNGpy(sim_cfg['host'], sim_cfg['port'], home=sim_cfg['home'])
    beamng.open()

    scenario = Scenario(map_cfg['map_path'], scenario_cfg['scene'])

    vehicle = Vehicle(
        vehicle_cfg['name'],
        model=vehicle_cfg['model'],
        licence=vehicle_cfg['license'],
        part_config=vehicle_cfg.get('part_config', None),
        color=vehicle_cfg.get('color'),
        color2=vehicle_cfg.get('color2'),
        color3=vehicle_cfg.get('color3')
    )

    # Spawn vehicle
    rot = yaw_to_quat(scenario_cfg['spawn_yaw'])
    scenario.add_vehicle(vehicle, pos=tuple(scenario_cfg['spawn_pos']), rot_quat=rot)

    scenario.make(beamng)
    beamng.settings.set_deterministic(sim_cfg['deterministic_fps'])
    beamng.scenario.load(scenario)
    beamng.scenario.start()
    # step() only advances a paused simulation, otherwise it keeps running while we process a frame
    beamng.control.pause()

    # Setup sensors - select config based on vehicle model
    vehicle_model = vehicle_cfg['model']
    if vehicle_model not in sensors_config:
        raise ValueError(f"Sensor configuration for vehicle model '{vehicle_model}' not found in config")
    
    sensors = sensors_config[vehicle_model]
    cameras = {}
    lidar = None
    radars = {}
    gps_sensors = {}
    imus = {}

    # Initialize cameras - support multiple cameras (camera_front, camera_left, camera_right, etc.)
    for sensor_key, sensor_cfg in sensors.items():
        if sensor_key.startswith('camera_') and sensor_cfg.get('enabled', False):
            try:
                camera = Camera(
                    sensor_cfg['name'],
                    beamng,
                    vehicle,
                    requested_update_time=sensor_cfg['requested_update_time'],
                    is_using_shared_memory=sensor_cfg.get('is_using_shared_memory', False),
                    pos=tuple(sensor_cfg['pos']),
                    dir=tuple(sensor_cfg['dir']),
                    field_of_view_y=sensor_cfg['field_of_view_y'],
                    near_far_planes=tuple(sensor_cfg['near_far_planes']),
                    resolution=tuple(sensor_cfg['resolution']),
                    is_streaming=sensor_cfg.get('is_streaming', False),
                    is_render_colours=sensor_cfg.get('is_render_colours', True),
                    is_render_depth=sensor_cfg.get('is_render_depth', False),
                    is_visualised=sensor_cfg.get('is_visualised', False),
                )
                cameras[sensor_key] = camera
                print(f"Camera '{sensor_key}' initialized")
            except Exception as e:
                print(f"Camera '{sensor_key}' initialization error: {e}")
                cameras[sensor_key] = None

    # Initialize LiDAR - support multiple LiDARs (lidar_top, lidar_rear, etc.)
    for sensor_key, sensor_cfg in sensors.items():
        if sensor_key.startswith('lidar_') and sensor_cfg.get('enabled', False):
            try:
                lidar = Lidar(
                    sensor_cfg['name'],
                    beamng,
                    vehicle,
                    requested_update_time=sensor_cfg['requested_update_time'],
                    is_using_shared_memory=sensor_cfg.get('is_using_shared_memory', False),
                    is_rotate_mode=sensor_cfg.get('is_rotate_mode', False),
                    horizontal_angle=sensor_cfg.get('horizontal_angle', 360),
                    vertical_angle=sensor_cfg.get('vertical_angle', 26.9),
                    vertical_resolution=sensor_cfg.get('vertical_resolution', 64),
                    density=sensor_cfg.get('density', 1),
                    frequency=sensor_cfg.get('frequency', 20),
                    max_distance=sensor_cfg.get('max_distance', 120),
                    pos=tuple(sensor_cfg['pos']),
                    dir=tuple(sensor_cfg.get('dir', [0, -1, 0])),
                    is_visualised=sensor_cfg.get('is_visualised', False),
                )
                print(f"[LiDAR] LiDAR '{sensor_key}' initialized")
                break  # Use first enabled LiDAR as primary
            except Exception as e:
                print(f"[LiDAR] LiDAR '{sensor_key}' initialization error: {e}")

    # Initialize Radars - support multiple radars (radar_front, radar_rear_left, radar_rear_right, etc.)
    for sensor_key, sensor_cfg in sensors.items():
        if sensor_key.startswith('radar_') and sensor_cfg.get('enabled', False):
            try:
                print(f"[Radar] Attempting {sensor_key} initialization...")
                radar = Radar(
                    sensor_cfg['name'],
                    beamng,
                    vehicle,
                    requested_update_time=sensor_cfg.get('requested_update_time', 0.05),
                    pos=tuple(sensor_cfg['pos']),
                    dir=tuple(sensor_cfg.get('dir', [0, -1, 0])),
                    up=tuple(sensor_cfg.get('up', [0, 0, 1])),
                    size=tuple(sensor_cfg.get('size', [200, 200])),
                    near_far_planes=tuple(sensor_cfg.get('near_far_planes', [0.1, 200])),
                    field_of_view_y=sensor_cfg.get('field_of_view_y', 18),
                    range_min=sensor_cfg.get('range_min', 0.5),
                    range_max=sensor_cfg.get('range_max', 150.0),
                    vel_min=sensor_cfg.get('vel_min', -40),
                    vel_max=sensor_cfg.get('vel_max', 40),
                    range_bins=sensor_cfg.get('range_bins', 128),
                    azimuth_bins=sensor_cfg.get('azimuth_bins', 64),
                    vel_bins=sensor_cfg.get('vel_bins', 32),
                    half_angle_deg=sensor_cfg.get('half_angle_deg', 9),
                    is_visualised=sensor_cfg.get('is_visualised', False),
                )
                radars[sensor_key] = radar
                print(f"[Radar] {sensor_key.replace('_', ' ').title()} initialized")
            except Exception as e:
                print(f"[Radar] {sensor_key.replace('_', ' ').title()} initialization error: {e}")
                radars[sensor_key] = None

    # Initialize GPS sensors - support multiple GPS (gps_front, gps_rear, etc.)
    for sensor_key, sensor_cfg in sensors.items():
        if sensor_key.startswith('gps_') and sensor_cfg.get('enabled', False):
            try:
                print(f"[GPS] Attempting {sensor_key} initialization...")
                gps = GPS(
                    sensor_cfg['name'],
                    beamng,
                    vehicle,
                    gfx_update_time=sensor_cfg.get('gfx_update_time', 0.0),
                    physics_update_time=sensor_cfg.get('physics_update_time', 0.05),
                    pos=tuple(sensor_cfg['pos']),
                    ref_lon=sensor_cfg.get('ref_lon', 13.1856),
                    ref_lat=sensor_cfg.get('ref_lat', 51.5074),
                    is_send_immediately=sensor_cfg.get('is_send_immediately', False),
                    is_visualised=sensor_cfg.get('is_visualised', False),
                    is_snapping_desired=sensor_cfg.get('is_snapping_desired', False),
                    is_force_inside_triangle=sensor_cfg.get('is_force_inside_triangle', False),
                    is_dir_world_space=sensor_cfg.get('is_dir_world_space', False),
                )
                gps_sensors[sensor_key] = gps
                print(f"[GPS] {sensor_key.replace('_', ' ').title()} initialized")
            except Exception as e:
                print(f"[GPS] {sensor_key} initialization error: {e}")
                gps_sensors[sensor_key] = None

    # Initialize IMU sensors
    for sensor_key, sensor_cfg in sensors.items():
        if sensor_key.startswith('imu_') and sensor_cfg.get('enabled', False):
            try:
                print(f"[IMU] Attempting {sensor_key} initialization...")
                imu = AdvancedIMU(
                    sensor_cfg['name'],
                    beamng,
                    vehicle,
                    gfx_update_time=sensor_cfg.get('gfx_update_time', 0.0),
                    physics_update_time=sensor_cfg.get('physics_update_time', 0.01),
                    pos=tuple(sensor_cfg['pos']),
                    dir=tuple(sensor_cfg.get('dir', [0, -1, 0])),
                    up=tuple(sensor_cfg.get('up', [0, 0, 1])),
                    smoother_strength=sensor_cfg.get('smoother_strength', 1.0),
                    is_send_immediately=sensor_cfg.get('is_send_immediately', False),
                    is_using_gravity=sensor_cfg.get('is_using_gravity', False),
                    is_allow_wheel_nodes=sensor_cfg.get('is_allow_wheel_nodes', False),
                    is_visualised=sensor_cfg.get('is_visualised', False),
                    is_snapping_desired=sensor_cfg.get('is_snapping_desired', False),
                    is_force_inside_triangle=sensor_cfg.get('is_force_inside_triangle', False),
                    is_dir_world_space=sensor_cfg.get('is_dir_world_space', False),
                )
                imus[sensor_key] = imu
                print(f"[IMU] {sensor_key.replace('_', ' ').title()} initialized")
            except Exception as e:
                print(f"[IMU] {sensor_key} initialization error: {e}")
                imus[sensor_key] = None

    # Return primary camera (camera_front) and primary GPS for backwards compatibility
    primary_camera = cameras.get('camera_front', next(iter(cameras.values())) if cameras else None)
    primary_gps = gps_sensors.get('gps_front', next(iter(gps_sensors.values())) if gps_sensors else None)
    primary_imu = imus.get('imu_1', next(iter(imus.values())) if imus else None)

    return beamng, scenario, vehicle, primary_camera, lidar, radars, primary_gps, primary_imu, vehicle_model

def get_vehicle_speed(vehicle):
    """
    Get the vehicle speed in m/s and kph, and also return position.
    Args:
        vehicle (Vehicle): BeamNG vehicle object
    Returns:
        tuple: (speed_mps, speed_kph, position)
    """

    vehicle.poll_sensors()
    if 'vel' in vehicle.state:
        speed_mps = float(np.linalg.norm(vehicle.state['vel']))
        speed_kph = speed_mps * 3.6
    else:
        speed_mps = 0.0
        speed_kph = 0.0

    if 'pos' in vehicle.state:
        position = vehicle.state['pos']
    else:
        print("Vehicle position not available")
        position = None

    if 'dir' in vehicle.state:
        direction = vehicle.state['dir']
    else:
        print("Vehicle direction not available")
        direction = None

    return speed_mps, speed_kph, position, direction


def radar_aeb_acc(radar_front, perception_cfg, speed_kph):
    radar_cfg = perception_cfg['radar']
    radar_result = radar_process_frame(radar_front, radar_cfg, speed_kph)
    return radar_result

def radar_bsd(radar_left, radar_right, perception_cfg):
    """
    Check left and right blind spots using rear radars.
    Returns dictionary with warning statuses for each side.
    """
    radar_cfg = perception_cfg['radar']
    # If the radar sensor exists process its frame to determine if theres a vehicle in blind spot
    left_warning = radar_bsd_process(radar_left, radar_cfg) if radar_left else False
    right_warning = radar_bsd_process(radar_right, radar_cfg) if radar_right else False
    
    return {
        'left_warning': left_warning,
        'right_warning': right_warning
    }


def draw_combined_detections(img, sign_detections, vehicle_detections, tl_detections):
    result_img = img.copy()
    
    # Draw Signs in blue
    for det in sign_detections:
        x1, y1, x2, y2 = det['bbox']
        classification = det.get('classification', 'Sign')
        conf = det.get('classification_confidence', 0.0)
        label = f"{classification} {conf:.2f}"
        cv2.rectangle(result_img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
        cv2.putText(result_img, label, (int(x1), int(y1)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # Draw Vehicles in green
    for det in vehicle_detections:
        x1, y1, x2, y2 = det['bbox']
        label = f"{det['class']} {det['confidence']:.2f}"
        cv2.rectangle(result_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(result_img, label, (int(x1), int(y1)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Draw Traffic Lights in orange
    for det in tl_detections:
        x1, y1, x2, y2 = det['bbox']
        label = f"{det['class']} {det['confidence']:.2f}"
        cv2.rectangle(result_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 165, 255), 2) 
        cv2.putText(result_img, label, (int(x1), int(y1)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
        
    return result_img

def cruise_control(target_speed_kph, current_speed_kph, speed_pid, SIM_DT):
    """
    Simple cruise control to maintain target speed using PID controller.
    Args:
        target_speed_kph (float): Desired speed in kph
        current_speed_kph (float): Current speed in kph
        speed_pid (PIDController): PID controller instance for speed
        SIM_DT (float): Simulation time delta in seconds
    Returns:
        float: Throttle value between 0.0 and 1.0
    """
    speed_error = target_speed_kph - current_speed_kph
    throttle = speed_pid.update(speed_error, SIM_DT)
    return throttle

def _fmt(value, spec):
    """Format a number, or return its str when it is None (for debug prints that must not crash the loop)."""
    if isinstance(value, (int, float, np.floating, np.integer)):
        return format(value, spec)
    return str(value)

def accel_to_pedals(accel, mpc_cfg):
    """
    Map an MPC acceleration command (m/s^2) to BeamNG pedals in [0, 1].
    Linear first guess: full throttle at accel_max, full brake at accel_min. Calibrate in sim.
    """
    if accel >= 0.0:
        throttle = accel / mpc_cfg['accel_max']
        brake = 0.0
    else:
        throttle = 0.0
        brake = accel / mpc_cfg['accel_min']
    return float(np.clip(throttle, 0.0, 1.0)), float(np.clip(brake, 0.0, 1.0))

def main():
    """
    Main function to run the simulation.
    """
    # bypass aggregator setup for now

    # print("Initializing aggregator client")
    # perception_client = PerceptionClient(
    #     host='localhost',
    #     service_ports={
    #         'cv_lane_detection': 4777,
    #         'object_detection': 5777,
    #         'traffic_light_detection': 6777,
    #         'sign_detection': 7777,
    #         'sign_classification': 8777,
    #     },
    #     timeout=2.0,
    #     auto_health_check=True
    # )
    # print("Aggregator ready\n")


    # Change map/scenario here: use map_name='west_coast_usa' or 'italy', scenario_type='highway' or 'city'
    # vehicle_name can be 'etk800' or 'q8_andronisk'
    beamng, scenario, vehicle, camera, lidar, radars, gps, imu, vehicle_model = sim_setup(
        map_name='italy', 
        scenario_type='highway', 
        vehicle_name='etk800'
    )
    print("[Main] Simulation setup complete")

    print("[Main] Waiting for sensors to initialize")
    time.sleep(3)
    
    try:
        print("[Camera] Testing camera...")
        camera_test = camera.poll()
        print(f"[Camera] Camera working: {type(camera_test)}")
    except Exception as e:
        print(f"[Camera] Camera error: {e}")
        
    try:
        print("[LiDAR] Testing lidar...")
        lidar_test = lidar.poll()
        print(f"[LiDAR] LiDAR working: {type(lidar_test)}")
    except Exception as e:
        print(f"[LiDAR] LiDAR error: {e}")

    # Test all radars
    try:
        for radar_name, radar in radars.items():
            try:
                radar_test = radar_name.poll()
                print(f"[Radar] {radar_name} working: {type(radar_test)}")
            except Exception as e:
                print(f"[Radar] {radar_name} error: {e}")
    except Exception as e:
        print(f"[Radar] {radar_name} error: {e}")

    try:
        print("[GPS] Testing GPS...")
        gps_test = gps.poll()
        print(f"[GPS] GPS working: {type(gps_test)}")
    except Exception as e:
        print(f"[GPS] GPS error: {e}")

    try:
        print("[IMU] Testing IMU...")
        imu_test = imu.poll()
        print(f"[IMU] IMU working: {type(imu_test)}")
    except Exception as e:
        print(f"[IMU] IMU error: {e}")

    # print("[Main] Setting up traffic")
    # try:
    #     beamng.traffic.spawn(max_amount=3, police_ratio=0.0, extra_amount=0, parked_amount=0)
    #     print("Traffic spawned: 3 vehicles")
    # except Exception as e:
    #     print(f"[Main] Traffic setup error: {e}")

    # Load control parameters from config
    beamng_cfg, _, _, control, perception_config = load_config()
    control_cfg = control['control']
    perception_cfg = perception_config['perception']
    
    # load perception module flags from beamng config
    perception_flags = beamng_cfg.get('perception', {})
    enable_cv_lane = perception_flags.get('enable_cv_lane_detection', True)
    enable_obj_det = perception_flags.get('enable_object_detection', True)
    enable_tl_det = perception_flags.get('enable_traffic_light_detection', True)
    enable_sign_det = perception_flags.get('enable_sign_detection', True)
    enable_ufld = perception_flags.get('enable_ufld', True)
    enable_lidar_processing = perception_flags.get('enable_lidar_processing', False)
    debug_cv_lane = perception_flags.get('debug_cv_lane_detection', False)
    debug_perspective = perception_flags.get('debug_perspective', False)
    print(f"[Main] perception flags - lane:{enable_cv_lane} obj:{enable_obj_det} tl:{enable_tl_det} sign:{enable_sign_det} debug:{debug_cv_lane}")

    # Enable debug for steering PID to see terms
    lane_keeper = LaneKeepingController(control_cfg['lane_keeping'], debug=False)
    previous_steering = 0.0

    min_gap = control_cfg['min_gap']
    set_speed_kph = control_cfg['target_speed_kph']
    target_speed_kph = set_speed_kph
    speed_pid = PIDController(**control_cfg['speed_pid'], out_min=0.0, out_max=1.0)

    # Speed control mode: 'cruise' (normal), 'adaptive' (ACC), or 'none' (manual)
    speed_control_mode = control_cfg['speed_control_mode']
    print(f"[Main] Speed control mode: {speed_control_mode}")

    frame_count = 0

    # Cache last valid lane detection for frame skipping
    last_deviation = 0.0
    last_deviation_ahead = 0.0
    last_curvature_radius = float('inf')
    last_ufld_mask = None
    object_frame_skip = perception_flags.get('object_detection_frame_skip', 6)
    traffic_light_frame_skip = perception_flags.get('traffic_light_detection_frame_skip', 6)
    sign_frame_skip = perception_flags.get('sign_detection_frame_skip', 10)
    cv_lane_frame_skip = perception_flags.get('cv_lane_detection_frame_skip', 2)
    ufld_frame_skip = perception_flags.get('ufld_frame_skip', 1)

    object_detections = []
    traffic_light_detections = []
    sign_detections = []

    last_time = time.time()
    # Simulation runs deterministic at deterministic_fps, beamng.control.step(10) advances 10 physics steps
    # At 60 fps 10 steps = 10/60 = 0.1667s simulation time
    SIM_DT = 10.0 / beamng_cfg['simulation']['deterministic_fps']

    # Controller: 'mpc' (default) or 'pid'. The MPC handles cruise speed itself, so it needs speed_control_mode 'cruise'
    controller_type = control_cfg.get('controller', 'mpc')
    print(f"[Main] Controller: {controller_type}")
    if controller_type == 'mpc':
        if speed_control_mode != 'cruise':
            raise ValueError(f"controller 'mpc' needs speed_control_mode 'cruise', got '{speed_control_mode}'")
        mpc_cfg = control_cfg['mpc']
        mpc = MPCController(mpc_cfg, SIM_DT)
        mpc_accel = 0.0
        mpc_u_prev = (0.0, 0.0)  # (a, delta) applied on the previous tick, rad
        delta = 0.0
        set_speed_mps = set_speed_kph / 3.6
        last_center_coeffs = None
        lane_lost_ticks = 0  # counted on detection frames
        mpc_log = MPCRunLog()  # saved as CSV + PNG when the run ends
        diag_saved = 0  # diagnostic BEV images saved for rejected or jumping lane fits
    else:
        mpc_log = None
    try:
        step_i = 0
        while True:
            loop_start = time.perf_counter()

            try:
                step_start = time.perf_counter()
                beamng.control.step(10)
                print(f"[TIMING] sim step: {(time.perf_counter()-step_start)*1000:.1f}ms")
            except Exception as e:
                print(f"[Main] Simulation step error: {e}")

            poll_start = time.perf_counter()
            images = camera.poll()
            print(f"[TIMING] camera poll: {(time.perf_counter()-poll_start)*1000:.1f}ms")
            if images is None or 'colour' not in images:
                print(f"[Camera] Invalid camera poll response")
                continue
            
            img = np.array(images['colour'], dtype=np.uint8)

            # Send camera image to Foxglove
            try:
                timestamp_ns = get_timestamp_ns()
                bridge.send_camera_image(img, timestamp_ns, frame_id="camera")
            except Exception as camera_send_e:
                print(f"[Foxglove] Error sending camera image to Foxglove: {camera_send_e}")

            # Speed
            try:
                speed_mps, speed_kph, car_pos, direction = get_vehicle_speed(vehicle)
                speed_mps = abs(speed_mps)
                speed_kph = abs(speed_kph)
            except Exception as e:
                print(f"[Simulation] Speed retrieval error: {e}")
                continue

            # Lane Detection
            # bypassed docker aggregation, checks flags for each module
            try:
                start_proc = time.time()
                img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

                # conditional execution based on perception flags
                if enable_obj_det and frame_count % object_frame_skip == 0:
                    obj_start = time.perf_counter()
                    object_detections, _ = object_process(img_bgr, confidence_threshold=0.4, draw_detections=False, model=local_models.get('vehicle'))
                    print(f"[TIMING] object detection: {(time.perf_counter()-obj_start)*1000:.1f}ms")
                elif not enable_obj_det:
                    object_detections = []

                if enable_tl_det and frame_count % traffic_light_frame_skip == 0:
                    tl_start = time.perf_counter()
                    traffic_light_detections, _ = tl_process(img_bgr, confidence_threshold=0.2, draw_detections=False, model=local_models.get('traffic_light'))
                    print(f"[TIMING] traffic light detection: {(time.perf_counter()-tl_start)*1000:.1f}ms")
                elif not enable_tl_det:
                    traffic_light_detections = []

                if enable_sign_det and frame_count % sign_frame_skip == 0:
                    sign_start = time.perf_counter()
                    sign_detections, _ = sign_process(img_bgr, confidence_threshold=0.45, draw_detections=False, detection_model=local_models.get('sign_detect'), classification_model=local_models.get('sign_classify'))
                    print(f"[TIMING] sign detection: {(time.perf_counter()-sign_start)*1000:.1f}ms")
                elif not enable_sign_det:
                    sign_detections = []

                if enable_cv_lane and (frame_count % cv_lane_frame_skip == 0):
                    lane_start = time.perf_counter()
                    cv_result_image, metrics = cv_lane_process(
                        img,
                        speed=speed_kph,
                        previous_steering=previous_steering,
                        debug_display=debug_cv_lane,
                        perspective_debug_display=debug_perspective,
                        vehicle_model=vehicle_model,
                        num_lanes=3,
                        lookahead_m=lane_keeper.lookahead_m(speed_kph),
                        ufld_mask=last_ufld_mask
                    )
                    print(f"[TIMING] lane detection: {(time.perf_counter()-lane_start)*1000:.1f}ms")

                    # Update cache with new detection
                    lane_metrics = metrics
                    if lane_metrics.get('valid'):
                        last_deviation = lane_metrics.get('deviation', last_deviation)
                        last_deviation_ahead = lane_metrics.get('deviation_ahead', last_deviation_ahead)
                        last_curvature_radius = lane_metrics.get('curvature_radius', last_curvature_radius)

                    # Gate the lane fit before the MPC sees it
                    new_coeffs = lane_metrics.get('center_coeffs')
                    diag_kind = None
                    diag_reason = ''
                    if new_coeffs is not None and controller_type == 'mpc':
                        gate_cfg = mpc_cfg['lane_gate']
                        accepted, reason = lane_coeffs_plausible(new_coeffs, last_center_coeffs, gate_cfg)
                        if not accepted:
                            print(f"[MPC] lane fit rejected: {reason}")
                            new_coeffs = None
                            diag_kind, diag_reason = 'rejected', reason
                        elif last_center_coeffs is not None:
                            d0 = new_coeffs[0] - last_center_coeffs[0]
                            d1 = new_coeffs[1] - last_center_coeffs[1]
                            if abs(d0) > gate_cfg['diag_offset_jump_m'] or abs(d1) > gate_cfg['diag_heading_jump_rad']:
                                diag_kind, diag_reason = 'jump', f"jump d0={d0:+.3f} m, d1={d1:+.3f} rad"

                    if diag_kind is not None and mpc_log is not None and lane_metrics.get('bev_debug') is not None and diag_saved < MAX_DIAG_FRAMES:
                        current_lane = lane_metrics.get('current_lane') or {}
                        raw = lane_metrics.get('center_coeffs')
                        save_lane_diagnostic(
                            os.path.join(mpc_log.out_dir, 'diagnostics'),
                            f"frame_{frame_count:05d}_{diag_kind}.png",
                            lane_metrics['bev_debug'],
                            [
                                f"frame {frame_count}  t={frame_count * SIM_DT:.2f}s  v={speed_kph:.1f} kph",
                                f"{diag_kind}: {diag_reason}",
                                f"lane {current_lane.get('lane_class', '?')} ID {current_lane.get('lane_id', '?')}",
                                f"raw c0={_fmt(raw[0] if raw else None, '+.3f')} c1={_fmt(raw[1] if raw else None, '+.3f')}",
                                f"lane width (geometry) {_fmt(lane_metrics.get('lane_width_geom_m'), '.2f')} m",
                            ],
                        )
                        diag_saved += 1

                    if new_coeffs is not None:
                        last_center_coeffs = new_coeffs
                        lane_lost_ticks = 0
                    else:
                        lane_lost_ticks += 1
                else:
                    cv_result_image = None
                    lane_metrics = {'valid': False}
                    print(f"[TIMING] lane detection: SKIPPED (using cached)")

                # Refresh UFLD after CV so the next CV pass uses the newest mask.
                if enable_ufld and frame_count % ufld_frame_skip == 0:
                    ufld_start = time.perf_counter()
                    last_ufld_mask = process_frame_ufld(img)
                    print(f"[TIMING] UFLD: {(time.perf_counter()-ufld_start)*1000:.1f}ms")

                logger.info(f"Local processing latency: {(time.time()-start_proc)*1000:.1f}ms")

                # Use current detection if valid, else fall back to cached
                if lane_metrics.get('valid'):
                    deviation = lane_metrics.get('deviation')
                    deviation_ahead = lane_metrics.get('deviation_ahead')
                else:
                    deviation = last_deviation
                    deviation_ahead = last_deviation_ahead
                curvature_radius = last_curvature_radius
                
                # Log lane tracking info (only on detection frames)
                if frame_count % cv_lane_frame_skip == 0:
                    current_lane = lane_metrics.get('current_lane')
                    if deviation is None:
                        print(f"[MAIN] Lane not valid: {lane_metrics.get('error', 'metrics rejected')}")
                    elif current_lane:
                        print(f"[MAIN] Tracking: lane={current_lane.get('lane_class', '?')} (ID:{current_lane.get('lane_id', '?')}), pos_in_lane={_fmt(current_lane.get('position_in_lane'), '.2f')}, deviation={_fmt(deviation, '.3f')}m, dev_ahead={_fmt(deviation_ahead, '.3f')}m @ {_fmt(lane_metrics.get('lookahead_m'), '.1f')}m, R={_fmt(curvature_radius, '.0f')}m")
                    else:
                        print(f"[MAIN] No lane tracked, deviation={_fmt(deviation, '.3f')}m, dev_ahead={_fmt(deviation_ahead, '.3f')}m")

            except Exception as agg_e:
                print(f"[Main] Local perception error: {agg_e}")
                traceback.print_exc()
                continue

            mpc_solve_ms = np.nan
            mpc_success = np.nan
            if controller_type == 'mpc':
                if last_center_coeffs is not None and lane_lost_ticks <= mpc_cfg['lane_gate']['max_lost_frames']:
                    mpc_result = mpc.update(last_center_coeffs, speed_mps, set_speed_mps, u_prev=mpc_u_prev)
                    mpc_accel = mpc_result['a']
                    delta = mpc_result['delta']
                    mpc_u_prev = (mpc_accel, delta)
                    mpc_solve_ms = mpc_result['solve_time'] * 1000.0
                    mpc_success = float(mpc_result['success'])
                    # rad -> normalized BeamNG steering
                    steering = float(np.clip(mpc_cfg['steering_sign'] * delta / mpc_cfg['max_steer_rad'], -1.0, 1.0))
                else:
                    # Lane lost for too long: stop steering, coast, and restart the solver warm start
                    mpc.reset()
                    mpc_accel = 0.0
                    mpc_u_prev = (0.0, 0.0)
                    steering = 0.0
                    delta = 0.0
            else:
                steering = lane_keeper.update(deviation_ahead, speed_kph, SIM_DT)

            throttle = 0.0
            brake = 0.0

            if speed_control_mode == 'adaptive':
                try:
                    radar_front = radars.get('radar_front', None)
                    radar_result = radar_aeb_acc(radar_front, perception_cfg, speed_kph)

                    ttc = radar_result.get('ttc', float('inf'))
                    closest_distance = radar_result.get('closest_distance', float('inf'))
                    closest_velocity = radar_result.get('closest_velocity', float('inf'))

                    if ttc <= 1.0:
                        # full braking
                        print(f"[AEB] EMERGENCY BRAKING: TTC {ttc:.2f}s, Distance {closest_distance:.2f}m")
                        throttle = 0.0
                        brake = 1.0
                    elif ttc <= 3.0:
                        # medium braking
                        print(f"[AEB] MEDIUM BRAKING: TTC {ttc:.2f}s, Distance {closest_distance:.2f}m")
                        throttle = 0.0
                        brake = 0.3
                    elif closest_distance < 60.0:
                        # ACC maintain time-gap behind lead vehicle
                        desired_gap = 5.0 + 1.5 * speed_mps # 5m + 1.5s * speed
                        gap_error = closest_distance - desired_gap
                        lead_speed_kph = max(0.0, speed_kph + closest_velocity * 3.6)
                        acc_target_kph = min(target_speed_kph, max(0.0, lead_speed_kph + 1.5 * gap_error))
                        print(f"[ACC] Following: Dist {closest_distance:.1f}m (gap {desired_gap:.1f}m), Target {acc_target_kph:.1f} kph")
                        throttle = cruise_control(acc_target_kph, speed_kph, speed_pid, SIM_DT)
                        brake = 0.0
                    else:
                        # No object detected normal cruise control
                        if controller_type == 'mpc':
                            throttle, brake = accel_to_pedals(mpc_accel, mpc_cfg)
                        else:
                            throttle = cruise_control(target_speed_kph, speed_kph, speed_pid, SIM_DT)
                            brake = 0.0
                    
                except Exception as radar_e:
                    print(f"[AEB] Radar processing error: {radar_e}")
                    throttle = cruise_control(target_speed_kph, speed_kph, speed_pid, SIM_DT)
                    brake = 0.0

            elif speed_control_mode == 'cruise':
                # Normal cruise control (no adaptive features)
                if controller_type == 'mpc':
                    throttle, brake = accel_to_pedals(mpc_accel, mpc_cfg)
                else:
                    throttle = cruise_control(target_speed_kph, speed_kph, speed_pid, SIM_DT)
                    brake = 0.0

            elif speed_control_mode == 'none':
                # No automatic speed control manual throttle
                throttle = 0.0
                brake = 0.0
            
            # Limit throttle based on steering angle to prevent spinning out
            if speed_control_mode == 'none':
                throttle = 0.0
            elif controller_type == 'pid':
                # The MPC already limits lateral acceleration, so this cap only applies to the PID
                throttle *= (1.0 - 0.3 * abs(steering))
                throttle = float(np.clip(throttle, 0.0, 0.3))
            
            #Application of the vehicle controls to BeamNG

            try:
                ctrl_start = time.perf_counter()
                vehicle.control(throttle=float(throttle), brake=float(brake), steering=float(steering))
                print(f"[TIMING] vehicle control: {(time.perf_counter()-ctrl_start)*1000:.1f}ms")
            except Exception as e:
                print(f"[Main] Error sending control to vehicle: {e}")

            if mpc_log is not None:
                mpc_log.add(
                    t=frame_count * SIM_DT, v=speed_mps, v_ref=set_speed_mps, lane_lost_ticks=lane_lost_ticks,
                    c0=last_center_coeffs[0] if last_center_coeffs is not None else None,
                    c1=last_center_coeffs[1] if last_center_coeffs is not None else None,
                    c2=last_center_coeffs[2] if last_center_coeffs is not None else None,
                    c3=last_center_coeffs[3] if last_center_coeffs is not None else None,
                    dev_bottom=deviation, dev_ahead=deviation_ahead,
                    lane_width_geom=lane_metrics.get('lane_width_geom_m'),
                    a=mpc_accel, delta=delta, steer=steering, throttle=throttle, brake=brake,
                    solve_ms=mpc_solve_ms, success=mpc_success,
                )

            previous_steering = steering

            # Display CV lane detection window
            if cv_result_image is not None:
                cv_disp = cv2.cvtColor(cv_result_image, cv2.COLOR_RGB2BGR) if len(cv_result_image.shape) == 3 else cv_result_image
                cv_disp = cv2.resize(cv_disp, (0, 0), fx=0.5, fy=0.5)
                cv2.imshow('CV Lane Detection', cv_disp)


            # Draw and show Combined object detections window, only when a detector is enabled
            if enable_obj_det or enable_tl_det or enable_sign_det:
                try:
                    img_bgr_for_obj = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                    combined_img = draw_combined_detections(img_bgr_for_obj, sign_detections, object_detections, traffic_light_detections)
                    combined_disp = cv2.resize(combined_img, (0, 0), fx=0.5, fy=0.5)
                    cv2.imshow('Object Detections', combined_disp)
                except Exception as draw_e:
                    print(f"[Object Detection] Error drawing detections: {draw_e}")
            
            # Calculate vehicle yaw from direction
            car_yaw = np.arctan2(-direction[1], -direction[0])
            
            lidar_offset = np.array([0.0, -0.35, 1.425])
            car_quat = yaw_rad_to_quaternion(car_yaw)
            rotation = R.from_quat([car_quat[0], car_quat[1], car_quat[2], car_quat[3]])
            lidar_pos_in_map = rotation.apply(lidar_offset) + car_pos
            lidar_yaw = car_yaw  # LiDAR has same yaw as vehicle
            filtered_points = None

            if enable_lidar_processing:
                try:
                    lidar_lane_boundaries, filtered_points = lidar_process_frame(lidar, beamng=beamng, speed=speed_kph, debug_window=None, vehicle=vehicle, car_position=car_pos, car_direction=direction)
                except Exception as lidar_e:
                    print(f"[LiDAR] Lidar process error: {lidar_e}")
                    lidar_lane_boundaries = None
                    filtered_points = None


            # Lidar Object Detection
            # lidar_detections, lidar_obj_img = lidar_object_detections(lidar, camera_detections=vehicle_detections)

            # Blind Spot Monitoring bsd
            try:
                radar_left = radars.get('radar_rear_left', None)
                radar_right = radars.get('radar_rear_right', None)
                if radar_left or radar_right:
                    bsd_status = radar_bsd(radar_left, radar_right, perception_cfg)
                    if bsd_status['left_warning']:
                        print(f"[BSD] Vehicle in left blind spot")
                    if bsd_status['right_warning']:
                        print(f"[BSD] Vehicle in right blind spot")
            except Exception as bsd_e:
                print(f"[BSD] Processing error: {bsd_e}")

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            frame_count += 1
            step_i += 1

            try:
                fox_start = time.perf_counter()
                # Send vehicle control state (steering, throttle, brake)
                timestamp_ns = get_timestamp_ns()
                bridge.send_vehicle_control(
                    timestamp_ns=timestamp_ns,
                    speed_kph=speed_kph,
                    steering=steering,
                    throttle=throttle,
                    brake=brake
                )
                print(f"[TIMING] foxglove send_vehicle_control: {(time.perf_counter()-fox_start)*1000:.1f}ms")
            except Exception as control_send_e:
                print(f"[Foxglove] Error sending vehicle control to Foxglove: {control_send_e}")

            try:
                # Send vehicle pose (PosesInFrame)
                car_yaw = np.arctan2(-direction[1], -direction[0])
                quat_x, quat_y, quat_z, quat_w = yaw_rad_to_quaternion(car_yaw)
                timestamp_ns = get_timestamp_ns()
                bridge.send_vehicle_pose(
                    timestamp_ns=timestamp_ns,
                    x=car_pos[0],
                    y=car_pos[1],
                    z=car_pos[2],
                    quat_x=quat_x,
                    quat_y=quat_y,
                    quat_z=quat_z,
                    quat_w=quat_w,
                    frame_id="map"
                )
            except Exception as pose_send_e:
                print(f"[Foxglove] Error sending vehicle pose to Foxglove: {pose_send_e}")

            try:
                # Publish complete TF tree (map - base_link - lidar_top)
                car_yaw = np.arctan2(-direction[1], -direction[0])
                quat_x, quat_y, quat_z, quat_w = yaw_rad_to_quaternion(car_yaw)
                timestamp_ns = get_timestamp_ns()
                bridge.send_tf_tree(
                    timestamp_ns=timestamp_ns,
                    x=car_pos[0],
                    y=car_pos[1],
                    z=car_pos[2],
                    quat_x=quat_x,
                    quat_y=quat_y,
                    quat_z=quat_z,
                    quat_w=quat_w
                )
            except Exception as tf_send_e:
                print(f"[Foxglove] Error publishing TF tree to Foxglove: {tf_send_e}")

            try:
                # Send LiDAR point cloud
                if filtered_points is not None and len(filtered_points) > 0:
                    timestamp_ns = get_timestamp_ns()
                    
                    bridge.send_lidar(
                        filtered_points,
                        timestamp_ns=timestamp_ns,
                        frame_id="map"
                    )
            except Exception as lidar_send_e:
                print(f"[Foxglove] Error sending LiDAR to Foxglove: {lidar_send_e}")

            try:
                timestamp_ns = get_timestamp_ns()
                all_detections = []
                
                for detection in object_detections:
                    all_detections.append({
                        'bbox': detection['bbox'],
                        'class': detection['class'],
                        'confidence': detection['confidence'],
                        'type': 'vehicle'
                    })
                
                for sign_det in sign_detections:
                    all_detections.append({
                        'bbox': sign_det['bbox'],
                        'class': sign_det.get('classification', 'Sign'),
                        'confidence': sign_det.get('classification_confidence', 0.0),
                        'type': 'sign'
                    })
                
                for tl_det in traffic_light_detections:
                    all_detections.append({
                        'bbox': tl_det['bbox'],
                        'class': tl_det.get('class', 'Traffic Light'),
                        'confidence': tl_det.get('confidence', 0.0),
                        'type': 'traffic_light'
                    })
                
                if all_detections:
                    bridge.send_2d_detections(all_detections, timestamp_ns, image_width=1280, image_height=720)
                    
                    bridge.send_2d_detections_as_3d(
                        all_detections,
                        timestamp_ns,
                        camera_pos=car_pos + np.array([0, -1.3, 1.4]),
                        camera_dir=direction,
                        frame_id="map"
                    )
            except Exception as det_send_e:
                print(f"[Foxglove] Error sending detections: {det_send_e}")

    except KeyboardInterrupt:
        print("Interrupted by user")
    except Exception as e:
        print(f"[Main] Error: {e}")
    finally:
        if mpc_log is not None:
            mpc_log.save()
        cv2.destroyAllWindows()
        # if 'perception_client' in locals():
        #     perception_client.shutdown()
        beamng.close()

if __name__ == "__main__":
    main()