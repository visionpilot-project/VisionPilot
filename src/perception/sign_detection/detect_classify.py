import math
import sys

import numpy as np
from ultralytics import YOLO

from config.config import SIGN_MODEL

# Size of the sign camera image the model was trained on (height, width)
IMG_SIZE = (640, 1920)


def get_model(model=None):
    """The model passed in, else the one loaded by the main module, else load it from disk."""
    if model is not None:
        return model
    models = getattr(sys.modules['__main__'], 'MODELS', None) or {}
    if 'sign' in models:
        return models['sign']
    print("Warning: Loading sign model from scratch - slower!")
    return YOLO(str(SIGN_MODEL))


def sign_label(name):
    """Class name of the model as shown to the user: 'kmh_50' -> '50 km/h', 'give_way' -> 'Give way'."""
    unit, _, value = name.partition('_')
    if unit in ('kmh', 'mph'):
        return f"{value} {'km/h' if unit == 'kmh' else 'mph'}"
    return name.replace('_', ' ').capitalize()


def detect_signs(frame, model=None, confidence_threshold=0.4):
    """
    Find traffic signs and read them in one step.

    Args:
        frame: BGR image of the sign camera
        model: YOLO sign model (optional)
        confidence_threshold: minimum confidence of a detection
    Returns:
        list of dicts with 'bbox' (x1, y1, x2, y2), 'class' (e.g. 'kmh_50', 'stop'), 'label' (for display) and 'confidence'.
        A sign that is too far away to read is 'speed_sign' or 'other_sign'.
    """
    model = get_model(model)
    # agnostic_nms: a sign has one meaning, so keep only the most confident box even if two classes match
    result = model.predict(frame, imgsz=IMG_SIZE, conf=confidence_threshold, agnostic_nms=True, verbose=False)[0]
    detections = []
    for box in result.boxes:
        name = model.names[int(box.cls[0])]
        detections.append({
            'bbox': tuple(box.xyxy[0].cpu().numpy().astype(int).tolist()),
            'class': name,
            'label': sign_label(name),
            'confidence': float(box.conf[0]),
        })
    return detections


def _pixel_to_ray(cam_cfg):
    """Matrix that turns a pixel (u, v, 1) of a camera from config/sensors.yaml into a ray in the vehicle frame."""
    w, h = cam_cfg['resolution']
    f = h / 2.0 / math.tan(math.radians(cam_cfg['field_of_view_y']) / 2.0)
    forward = np.array(cam_cfg['dir'], dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return np.column_stack([right, down, forward]) @ np.array([[1 / f, 0, -w / 2 / f], [0, 1 / f, -h / 2 / f], [0, 0, 1]])


def camera_to_camera(src_cfg, dst_cfg):
    """Homography from the pixels of one camera to another one at the same position (sign camera -> front camera)."""
    return np.linalg.inv(_pixel_to_ray(dst_cfg)) @ _pixel_to_ray(src_cfg)


def move_boxes(detections, homography):
    """The same detections with their boxes in the pixels of the other camera."""
    moved = []
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        p = homography @ np.array([[x1, x2, x2, x1], [y1, y1, y2, y2], [1, 1, 1, 1]], dtype=float)
        u, v = p[0] / p[2], p[1] / p[2]
        moved.append({**det, 'bbox': tuple(int(round(c)) for c in (u.min(), v.min(), u.max(), v.max()))})
    return moved
