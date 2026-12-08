import math

import numpy as np

from src.perception.lane_detection.slots import SLOT_EGO_LEFT, SLOT_EGO_RIGHT


class GroundCamera:
    """
    Pinhole camera above a flat road. Square pixels and a centered principal point, so the intrinsics
    follow from the vertical field of view and the image size of each frame.
    """

    def __init__(self, height_m, fov_y_deg, pitch_rad=0.0):
        """
        Args:
            height_m: camera height above the road, meters
            fov_y_deg: vertical field of view, degrees
            pitch_rad: downward pitch of the optical axis, radians (positive = looking down)
        """
        self.height_m = float(height_m)
        self.fov_y_rad = math.radians(float(fov_y_deg))
        self.pitch_rad = float(pitch_rad)

    @classmethod
    def from_sensor_cfg(cls, cam_cfg, height_override_m=None):
        """
        Build from a camera entry of config/sensors.yaml.
        The height is the camera z position (this assumes the vehicle origin is at road level) unless overridden.
        BeamNG vehicle frame: -y forward, z up, so the pitch follows from the dir vector.
        """
        dx, dy, dz = (float(c) for c in cam_cfg.get('dir', [0.0, -1.0, 0.0]))
        pitch = math.atan2(-dz, math.hypot(dx, dy))
        height = height_override_m if height_override_m is not None else float(cam_cfg['pos'][2])
        return cls(height, cam_cfg['field_of_view_y'], pitch)

    def intrinsics(self, img_shape):
        """(fx, fy, cx, cy) in pixels for an image of shape (H, W, ...)."""
        h, w = img_shape[0], img_shape[1]
        f = (h / 2.0) / math.tan(self.fov_y_rad / 2.0)
        return f, f, w / 2.0, h / 2.0

    def image_to_ground(self, uv, img_shape):
        """
        Intersect the rays through image points with the road.

        Args:
            uv: array (N, 2) of (u, v) pixels
        Returns:
            (x, y, valid): forward and left distances in meters, and a mask of points below the horizon
        """
        fx, fy, cx, cy = self.intrinsics(img_shape)
        uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        xc = (uv[:, 0] - cx) / fx  # right
        yc = (uv[:, 1] - cy) / fy  # down
        cp, sp = math.cos(self.pitch_rad), math.sin(self.pitch_rad)
        # Rotate the camera ray (xc, yc, 1) into a level frame
        down = yc * cp + sp
        fwd = -yc * sp + cp
        valid = down > 1e-6
        t = np.where(valid, self.height_m / np.where(valid, down, 1.0), np.nan)
        return t * fwd, -t * xc, valid

    def ground_to_image(self, x, y, img_shape):
        """Project road points (x forward, y left, meters) into the image. Returns (u, v, valid)."""
        fx, fy, cx, cy = self.intrinsics(img_shape)
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        cp, sp = math.cos(self.pitch_rad), math.sin(self.pitch_rad)
        right, down = -y, self.height_m
        zc = x * cp + down * sp
        yc = -x * sp + down * cp
        valid = zc > 1e-6
        zc_safe = np.where(valid, zc, 1.0)
        return fx * right / zc_safe + cx, fy * yc / zc_safe + cy, valid


class LaneFitter:
    """Fits each UFLD lane line on the road and derives the ego lane center polynomial."""

    def __init__(self, camera, cfg=None):
        cfg = cfg or {}
        self.camera = camera
        self.min_x_m = float(cfg.get('min_x_m', 3.0))
        self.max_x_m = float(cfg.get('max_x_m', 50.0))
        self.min_points = int(cfg.get('min_points', 6))
        self.min_span_m = float(cfg.get('min_span_m', 10.0))
        self.poly_degree = int(cfg.get('poly_degree', 2))
        self.lane_width_min_m = float(cfg.get('lane_width_min_m', 2.8))
        self.lane_width_max_m = float(cfg.get('lane_width_max_m', 4.5))
        self.max_heading_diff_rad = float(cfg.get('max_heading_diff_rad', 0.08))
        self.lane_width_alpha = float(cfg.get('lane_width_alpha', 0.2))
        # Lane width used when only one ego line is visible, updated from frames that see both
        self.lane_width_m = float(cfg.get('nominal_lane_width_m', 3.5))

    def fit_line(self, uv, img_shape):
        """
        Fit one lane line y(x) = c0 + c1 x + c2 x^2 (...) in the ego frame.
        Returns dict with ascending 'coeffs', 'n' points used and the 'x_min'/'x_max' range, or None.
        """
        if uv is None or len(uv) == 0:
            return None
        x, y, valid = self.camera.image_to_ground(uv, img_shape)
        keep = valid & (x >= self.min_x_m) & (x <= self.max_x_m)
        x, y = x[keep], y[keep]
        if len(x) < max(self.min_points, self.poly_degree + 1) or np.ptp(x) < self.min_span_m:
            return None
        # One pixel of image noise moves a point sideways by about x / f meters, so weight by 1 / x
        coeffs = np.polyfit(x, y, self.poly_degree, w=1.0 / x)[::-1]
        return {'coeffs': coeffs, 'n': int(len(x)), 'x_min': float(x.min()), 'x_max': float(x.max())}

    def measure(self, lanes, max_points, img_shape):
        """
        Args:
            lanes: slot -> (N, 2) image points, from UFLDv2Inference.infer
            max_points: slot -> anchors per slot, from UFLDv2Inference.infer
            img_shape: shape of the frame the points belong to
        Returns:
            dict:
                center_coeffs: [c0, c1, c2, c3] lane center in the ego frame, or None
                lines: slot -> fit_line result, for every slot that could be fitted
                lane_width_m: lane width from both ego lines this frame, or None
                quality: 0..1, share of ego line anchors that went into the fit
                source: 'both', 'left', 'right' or None
                reason: why there is no center, '' otherwise
        """
        lines = {}
        for slot, uv in (lanes or {}).items():
            fit = self.fit_line(uv, img_shape)
            if fit is not None:
                lines[slot] = fit

        left = lines.get(SLOT_EGO_LEFT)
        right = lines.get(SLOT_EGO_RIGHT)
        n_max = max_points.get(SLOT_EGO_LEFT, 0) + max_points.get(SLOT_EGO_RIGHT, 0)
        n_used = (left['n'] if left else 0) + (right['n'] if right else 0)
        result = {
            'center_coeffs': None,
            'lines': lines,
            'lane_width_m': None,
            'quality': n_used / n_max if n_max else 0.0,
            'source': None,
            'reason': '',
        }

        if left and right:
            width = float(left['coeffs'][0] - right['coeffs'][0])
            heading_diff = abs(float(left['coeffs'][1] - right['coeffs'][1]))
            if not (self.lane_width_min_m <= width <= self.lane_width_max_m):
                result['reason'] = f"lane width {width:.2f} m out of range"
                return result
            if heading_diff > self.max_heading_diff_rad:
                result['reason'] = f"ego lines not parallel ({heading_diff:.3f} rad)"
                return result
            center = (left['coeffs'] + right['coeffs']) / 2.0
            self.lane_width_m += self.lane_width_alpha * (width - self.lane_width_m)
            result['lane_width_m'] = width
            result['source'] = 'both'
        elif left:
            center = left['coeffs'].copy()
            center[0] -= self.lane_width_m / 2.0
            result['source'] = 'left'
        elif right:
            center = right['coeffs'].copy()
            center[0] += self.lane_width_m / 2.0
            result['source'] = 'right'
        else:
            result['reason'] = 'no ego lane line'
            return result

        padded = np.zeros(4)
        padded[:min(len(center), 4)] = center[:4]
        result['center_coeffs'] = padded.tolist()
        return result


def draw_lane_overlay(img_bgr, ufld_result, measurement, camera):
    """
    Debug view: raw UFLD points per slot, the fitted lines and the lane center projected back into the image.
    Returns a new BGR image.
    """
    import cv2

    out = img_bgr.copy()
    slot_colors = {0: (255, 128, 0), 1: (0, 255, 0), 2: (0, 255, 0), 3: (255, 128, 0)}

    if ufld_result:
        for slot, uv in ufld_result['lanes'].items():
            for u, v in np.asarray(uv):
                cv2.circle(out, (int(u), int(v)), 4, slot_colors.get(slot, (255, 255, 255)), -1)

    def draw_poly(coeffs, x_min, x_max, color, thickness):
        xs = np.linspace(x_min, x_max, 40)
        ys = np.polyval(np.asarray(coeffs)[::-1], xs)
        u, v, valid = camera.ground_to_image(xs, ys, out.shape)
        pts = np.stack([u[valid], v[valid]], axis=1).astype(np.int32)
        if len(pts) > 1:
            cv2.polylines(out, [pts.reshape(-1, 1, 2)], False, color, thickness)

    if measurement:
        for fit in measurement['lines'].values():
            draw_poly(fit['coeffs'], fit['x_min'], fit['x_max'], (255, 255, 255), 2)
        center = measurement.get('center_coeffs')
        if center is not None:
            ego = [measurement['lines'][s] for s in (SLOT_EGO_LEFT, SLOT_EGO_RIGHT) if s in measurement['lines']]
            x_min = min(f['x_min'] for f in ego)
            x_max = max(f['x_max'] for f in ego)
            draw_poly(center, x_min, x_max, (0, 0, 255), 3)
            label = f"c0={center[0]:+.2f} m  c1={center[1]:+.3f} rad  {measurement['source']}  q={measurement['quality']:.2f}"
        else:
            label = f"no lane: {measurement.get('reason', '')}"
        cv2.putText(out, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return out
