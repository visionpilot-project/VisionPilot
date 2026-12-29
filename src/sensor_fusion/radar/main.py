from math import cos, sin
import numpy as np

def get_raw_points(radar_data):
    if radar_data is None:
        return []
    elif isinstance(radar_data, np.ndarray):
        return radar_data.tolist() if len(radar_data) > 0 else []
    elif isinstance(radar_data, dict):
        if 'point_cloud' in radar_data:
            return radar_data['point_cloud']
        else:
            return radar_data.get('points', radar_data.get('readings', []))
    else:
        return []

def process_frame(radar_front_sensor, radar_cfg):
    """
    Poll the front radar and return the filtered points as (x, y, z, doppler_vel, rcs, metric).
    x is forward from the sensor in meters, y sideways, z up.
    """
    raw_points = get_raw_points(radar_front_sensor.poll())
    return convert_to_xyz(filter_radar(raw_points, radar_cfg))


class ForwardCollisionMonitor:
    """
    Follows the nearest object in the car's path and decides if AEB has to brake.

    The closing speed comes from how the measured distance changes over the last few ticks, not from the
    Doppler value: it is not documented if BeamNG's Doppler velocity includes the ego motion.
    The path is a straight corridor, so in tight curves it can pick up objects next to the road.
    """

    def __init__(self, radar_cfg, mount_height_m):
        cfg = radar_cfg['aeb']
        self.half_width = cfg['corridor_half_width']
        self.min_height = cfg['min_target_height'] - mount_height_m  # relative to the radar
        self.min_points = cfg['min_points']
        self.ttc_partial = cfg['ttc_threshold']
        self.ttc_full = cfg['ttc_full_brake']
        self.full_brake_decel = cfg['full_brake_decel']
        self.min_distance = cfg['min_distance']
        self.partial_brake = cfg['partial_brake']
        self.history = []  # (time, distance) of the current target
        self.emergency = False
        self.lost_ticks = 0

    def _target_distance(self, points):
        """Forward distance to the nearest object in the corridor, None if it is clear."""
        ahead = sorted(p[0] for p in points if p[0] > 0 and abs(p[1]) <= self.half_width and p[2] >= self.min_height)
        # The n-th nearest point, so single stray returns do not count as an object
        return ahead[self.min_points - 1] if len(ahead) >= self.min_points else None

    def _closing_speed(self):
        """Slope of the distance history in m/s, positive when getting closer. 0 until there are two samples."""
        if len(self.history) < 2:
            return 0.0
        t, d = np.array(self.history).T
        t = t - t.mean()
        return float(-np.sum(t * d) / np.sum(t * t))

    def update(self, points, speed_mps, t):
        """
        Args:
            points: output of process_frame
            speed_mps: ego speed
            t: simulation time in seconds
        Returns:
            dict with distance (None if the path is clear), closing_speed, ttc, level and brake (0 to 1)
        """
        distance = self._target_distance(points)
        if distance is None:
            self.history = []
            self.lost_ticks += 1
            if self.emergency and self.lost_ticks <= 2:
                # Do not let go of the brake because the radar missed the target for a moment
                return {'distance': None, 'closing_speed': 0.0, 'ttc': float('inf'), 'level': 'emergency', 'brake': 1.0}
            self.emergency = False
            return {'distance': None, 'closing_speed': 0.0, 'ttc': float('inf'), 'level': 'none', 'brake': 0.0}

        self.lost_ticks = 0

        if self.history:
            dt = t - self.history[-1][0]
            change = distance - self.history[-1][1]
            # A bigger jump than any real motion means that this is a different object
            if change < -((speed_mps + 25.0) * dt + 1.0) or change > 25.0 * dt + 1.0:
                self.history = []
        self.history = (self.history + [(t, distance)])[-3:]

        closing = self._closing_speed()
        if closing > 0.5:
            ttc = distance / closing
            needed_decel = closing ** 2 / (2.0 * max(distance - 2.0, 0.1))  # to stop closing in 2 m before the target
            if ttc <= self.ttc_full or needed_decel >= self.full_brake_decel:
                self.emergency = True
        else:
            ttc = float('inf')
            if len(self.history) > 1:
                self.emergency = False

        # Once full braking has started it is held until the gap stops shrinking
        if self.emergency:
            level, brake = 'emergency', 1.0
        elif ttc <= self.ttc_partial or distance <= self.min_distance:
            level, brake = 'partial', self.partial_brake
        else:
            level, brake = 'none', 0.0
        return {'distance': distance, 'closing_speed': closing, 'ttc': ttc, 'level': level, 'brake': brake}


def convert_to_xyz(points):
    converted_points = []
    for point in points:
        try:
            range_dist = float(point[0])
            doppler_vel = float(point[1])
            azimuth_angle = float(point[2])
            elevation_angle = float(point[3])
            rcs = float(point[4])
            
            if len(point) > 6:
                metric = float(point[6])
            else:
                metric = float(point[5])

            azimuth_rad = np.deg2rad(azimuth_angle)
            elevation_rad = np.deg2rad(elevation_angle)

            x = range_dist * cos(elevation_rad) * cos(azimuth_rad)
            y = range_dist * cos(elevation_rad) * sin(azimuth_rad)
            z = range_dist * sin(elevation_rad)

            converted_points.append((x, y, z, doppler_vel, rcs, metric))
        except (ValueError, TypeError, IndexError):
            continue

    return converted_points


def filter_radar(raw_points, radar_cfg):

    filtered_points = []
    filtering_cfg = radar_cfg.get('radar_filtering', {})
    # parameters for filtering
    max_dist = filtering_cfg.get('max_range', 100.0)
    min_dist = filtering_cfg.get('min_range', 0.5)
    min_snr  = filtering_cfg.get('min_snr', 5.0)
    max_el   = filtering_cfg.get('max_elevation', 5.0)
    min_el   = filtering_cfg.get('min_elevation', -5.0)
    max_az   = filtering_cfg.get('max_azumith', 45.0)
    min_az   = filtering_cfg.get('min_azumith', -45.0)

    for point in raw_points:

        try:
            # extract point data
            range_dist = float(point[0])
            doppler_vel = float(point[1])
            azimuth_angle = float(point[2])
            elevation_angle = float(point[3])
            rcs = float(point[4])
            
            if len(point) > 6:
                quality = float(point[6])
                strong_signal = (quality >= 0.5)
            else:
                snr = float(point[5])
                strong_signal = (snr >= min_snr)

            within_range = (min_dist <= range_dist <= max_dist)
            elevation = (min_el <= elevation_angle <= max_el)
            azimuth = (min_az <= azimuth_angle <= max_az)

            if within_range and strong_signal and elevation and azimuth:
                # keep original point format
                filtered_points.append(point)
        except (ValueError, TypeError, IndexError):
            continue

    return filtered_points

def process_bsd_frame(radar_sensor, radar_cfg):
    """
    Process radar data for Blind Spot Detection (BSD).
    Returns True if an object is detected in the blind spot zone.
    """
    if radar_sensor is None:
        return False
        
    try:
        radar_data = radar_sensor.poll()
        raw_points = get_raw_points(radar_data)
    except Exception as e:
        print(f"[BSD] Error polling BSD radar: {e}")
        return False
        
    filtered_points = filter_radar(raw_points, radar_cfg)
    converted_points = convert_to_xyz(filtered_points)

    return calculate_bsd(converted_points, radar_cfg)

def calculate_bsd(converted_points, radar_cfg):
    """
    Returns True if an object is present in the blindspot.
    """
    # min and max distance for bsd zone
    bsd_cfg = radar_cfg.get('bsd', {})
    bsd_min_dist = bsd_cfg.get('min_distance', 0.5)
    bsd_max_dist = bsd_cfg.get('max_distance', 8.0)
    
    for point in converted_points:
        x, y, z, doppler_vel, _, _ = point
        distance = np.sqrt(x**2 + y**2)
        if bsd_min_dist < distance < bsd_max_dist:
            return True
            
    return False