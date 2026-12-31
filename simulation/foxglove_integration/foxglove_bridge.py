"""
Foxglove bridge for the BeamNG simulation.

Streams the camera image with 2D annotations, the LiDAR point cloud, the ego car model, the lane lines and the
planned path to Foxglove over a WebSocket. The server lives in the process that calls start(), so it has to be
started by the simulation itself: messages logged in one process never reach a server running in another.

Frames:
    map           BeamNG world, z up
    base_link     ego vehicle, x forward, y left, z up, origin on the road
    lane_ground   the road point below the front camera, the frame of the lane fits and of the MPC
    camera_front  optical frame, x right, y down, z forward
    lidar_top     LiDAR mount, axes like base_link
    wheel_*       wheel centers, turning with the speed and the steering
"""

import functools
import json
import math
import struct
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from foxglove import Channel, start_server
from foxglove.channels import (
    CompressedImageChannel,
    FrameTransformsChannel,
    ImageAnnotationsChannel,
    PointCloudChannel,
    SceneUpdateChannel,
)
from foxglove.schemas import (
    Color,
    CompressedImage,
    FrameTransform,
    FrameTransforms,
    ImageAnnotations,
    ModelPrimitive,
    PackedElementField,
    PackedElementFieldNumericType,
    Point2,
    Point3,
    PointCloud,
    PointsAnnotation,
    PointsAnnotationType,
    Pose,
    Quaternion,
    SceneEntity,
    SceneEntityDeletion,
    SceneEntityDeletionType,
    SceneUpdate,
    TextAnnotation,
    Timestamp,
    TriangleListPrimitive,
    Vector3,
)
from foxglove.websocket import ServerListener
from scipy.spatial.transform import Rotation

from simulation.foxglove_integration.text_shapes import text_quads
from src.perception.lane_detection.slots import SLOT_EGO_LEFT, SLOT_EGO_RIGHT

MESH_DIR = Path(__file__).parent / "3d_model" / "bmw_x5" / "meshes"
BODY_MESH = "car_body"
WHEEL_MESHES = ("wheel_front_left", "wheel_front_right", "wheel_rear_left", "wheel_rear_right")

# The meshes share one origin, so body and wheels all use the same pose. They were exported with a node scale of
# 0.01 on vertices that are already close to meters, which makes the car 5 cm long. This brings it back to 4.94 m.
MODEL_SCALE = 90.5
# The mesh origin is on the road, 10 cm off the point between the axles along the car
MODEL_OFFSET_X_M = -0.10

# The rims repeat every 72 degrees. At a few frames per second the real rotation would look random or even backwards,
# so a single frame never turns the wheels further than this.
MAX_WHEEL_STEP_RAD = 0.45

# Foxglove does not replay old messages. A panel that is rebuilt mid-drive (layout import) misses the car otherwise.
# Viewers cache the meshes by checksum, so a repeat costs them little.
MODEL_RESEND_S = 3.0

PATH_COLOR = (0.01, 0.09, 0.5)
PATH_WIDTH_M = 1.7
PATH_MIN_LENGTH_M = 35.0  # the plan is extended along the lane center up to here
PATH_EDGE_M = 0.12  # soft edge, avoids jagged borders
# Braking makes the path shorter and lets arrows glide along it towards the car, accelerating lets them glide away
BRAKE_SHORTENING = 0.65  # share of the path that is gone at full braking
SHORTEST_PATH_M = 6.0
FLOW_COLOR = (0.22, 0.5, 0.98)
FLOW_SPACING_M = 6.0
FLOW_SPEED_MPS = 9.0
FLOW_DEADBAND = 0.08  # smoothed brake pedal, or share of FULL_ACCEL_MPS2, from which the arrows show
FULL_ACCEL_MPS2 = 2.0
# The simulation only sends a few updates per second. The path and the wheels are animated in between.
ANIMATION_FPS = 25
PEDAL_SMOOTHING_S = 0.35
SHAPE_SMOOTHING_S = 0.12
IDLE_AFTER_S = 2.0  # without updates the animation stops, for example when the simulation is paused

HUD_TEXT_COLOR = (1.0, 1.0, 1.0)
HUD_DIM_COLOR = (0.8, 0.82, 0.85)
HUD_ALERT_COLOR = (1.0, 0.32, 0.27)
# The text stands on an invisible board that faces the camera of the drive view in the layout: camera angle from the
# vertical (phi), and the point of base_link in the middle of the board, 26 m from the camera on its line of sight.
HUD_CAMERA_PHI_DEG = 66.0
HUD_BOARD_CENTER = (13.4, 0.0, -2.8)
# Name -> (meters right, meters up on the board, text size, centered)
HUD_LINES = {
    "speed": (-14.5, 7.6, 2.6, False),
    "target": (-14.5, 6.2, 0.95, False),
    "message": (0.0, 9.2, 1.3, True),
    "detail": (0.0, 8.0, 0.85, True),
}
MESSAGE_HOLD_S = 1.0  # short events stay readable

EGO_LINE_COLOR = (1.0, 1.0, 1.0)
OUTER_LINE_COLOR = (0.6, 0.65, 0.72)
LANE_LINE_WIDTH_M = 0.15
DETECTION_COLORS = {
    "vehicle": (0.1, 0.9, 0.3),
    "sign": (0.25, 0.55, 1.0),
    "traffic_light": (1.0, 0.65, 0.0),
}

VEHICLE_CONTROL_SCHEMA = {
    "type": "object",
    "properties": {
        "timestamp": {"type": "integer"},
        "speed_kph": {"type": "number"},
        "target_speed_kph": {"type": "number"},
        "steering": {"type": "number"},
        "throttle": {"type": "number"},
        "brake": {"type": "number"},
    },
}


def _reports_errors(method):
    """Visualization must never stop the drive: skip the message, but say why the first time it happens."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        if not self.running:
            return
        try:
            method(self, *args, **kwargs)
        except Exception as e:
            if method.__name__ not in self._reported:
                self._reported.add(method.__name__)
                print(f"[Foxglove] {method.__name__} failed (reported once): {type(e).__name__}: {e}")

    return wrapper


def _stamp(timestamp_ns):
    return Timestamp(sec=timestamp_ns // 1_000_000_000, nsec=timestamp_ns % 1_000_000_000)


def _vector(v):
    return Vector3(x=float(v[0]), y=float(v[1]), z=float(v[2]))


def _quaternion(matrix):
    x, y, z, w = Rotation.from_matrix(matrix).as_quat()
    return Quaternion(x=float(x), y=float(y), z=float(z), w=float(w))


def _color(rgb, a=1.0):
    return Color(r=float(rgb[0]), g=float(rgb[1]), b=float(rgb[2]), a=float(a))


def vehicle_axes(direction, up=(0.0, 0.0, 1.0)):
    """Rotation matrix with the forward, left and up axes of the vehicle as columns."""
    forward = np.asarray(direction, dtype=np.float64)
    forward = forward / np.linalg.norm(forward)
    left = np.cross(np.asarray(up, dtype=np.float64), forward)
    left = left / np.linalg.norm(left)
    return np.column_stack([forward, left, np.cross(forward, left)])


def beamng_to_base_link(v):
    """Sensor positions and directions in sensors.yaml use the BeamNG vehicle frame: -y forward, x left, z up."""
    return np.array([-float(v[1]), float(v[0]), float(v[2])])


def ribbon_edges(xs, ys, width):
    """Left and right edge, (N, 2) each, of a band with the given width around a centerline."""
    pts = np.column_stack([xs, ys]).astype(np.float64)
    tangent = np.gradient(pts, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    return pts + normal * width / 2.0, pts - normal * width / 2.0


def ribbon(xs, ys, width, z, rgb, alphas):
    """Flat band on the road as a triangle list, with one alpha per centerline point."""
    left, right = ribbon_edges(xs, ys, width)
    points, colors, indices = [], [], []
    for (lx, ly), (rx, ry), a in zip(left, right, alphas):
        points += [Point3(x=float(lx), y=float(ly), z=z), Point3(x=float(rx), y=float(ry), z=z)]
        colors += [_color(rgb, a)] * 2
    for i in range(0, len(points) - 2, 2):
        # counter-clockwise seen from above
        indices += [i, i + 1, i + 2, i + 1, i + 3, i + 2]
    return TriangleListPrimitive(pose=_identity_pose(), points=points, colors=colors, indices=indices)


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def path_mesh(xs, ys, alphas, flow, phase_m):
    """
    Path with soft edges and arrows of light that blend into it, as one triangle list.

    Args:
        xs, ys, alphas: centerline and its opacity
        flow: -1 to 1, strength of the arrows. Negative points at the car, positive away from it
        phase_m: how far the arrows have moved along the path
    """
    half = PATH_WIDTH_M / 2.0
    inner = half - PATH_EDGE_M
    across = np.array([-half, -inner, -0.4, -0.15, 0.0, 0.15, 0.4, inner, half])
    # The rows of the mesh have the shape of the arrows, a V with a round tip, so the light follows it without steps
    bend = 1.3 * (np.sqrt(across ** 2 + 0.04) - 0.2) * (1.0 if flow < 0 else -1.0)
    margin = np.abs(bend).max()
    along = np.arange(xs[0] - margin, xs[-1] + margin + 0.35, 0.35)
    x = np.clip(along[:, None] + bend, xs[0], xs[-1])
    y = np.interp(x, xs, ys) + across
    alpha = np.interp(x, xs, alphas) * (np.abs(across) <= inner)

    # A quick rise at the front of an arrow and a long tail behind it
    p = ((along - phase_m) / FLOW_SPACING_M) % 1.0
    if flow > 0:
        p = 1.0 - p
    light = _smoothstep(p / 0.12) * (1.0 - _smoothstep((p - 0.12) / 0.6)) * abs(flow)
    rgb = np.array(PATH_COLOR) + light[:, None] * (np.array(FLOW_COLOR) - PATH_COLOR)

    rows, cols = x.shape
    points = [Point3(x=a, y=b, z=0.03) for a, b in zip(x.ravel().tolist(), y.ravel().tolist())]
    colors = [
        Color(r=red, g=green, b=blue, a=a)
        for (red, green, blue), row in zip(rgb.tolist(), alpha.tolist()) for a in row
    ]
    corner = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)).ravel()
    # counter-clockwise seen from above
    quads = np.stack([corner, corner + cols, corner + 1, corner + 1, corner + cols, corner + cols + 1], axis=1)
    return TriangleListPrimitive(pose=_identity_pose(), points=points, colors=colors, indices=quads.ravel().tolist())


@functools.lru_cache(maxsize=256)
def hud_text(name, text, rgb):
    """A line of text on the board of the drive view, as a triangle list in base_link."""
    right, up, size, centered = HUD_LINES[name]
    phi = math.radians(HUD_CAMERA_PHI_DEG)
    view = np.array([math.sin(phi), 0.0, -math.cos(phi)])
    board = np.column_stack([(0.0, -1.0, 0.0), (math.cos(phi), 0.0, math.sin(phi)), -view])
    position = np.array(HUD_BOARD_CENTER) + board @ (right, up, 0.0)
    quads = text_quads(text, size, centered)
    return TriangleListPrimitive(
        pose=Pose(position=_vector(position), orientation=_quaternion(board)),
        points=[Point3(x=float(x), y=float(y), z=0.0) for x, y in quads.reshape(-1, 2)],
        color=_color(rgb),
        indices=[4 * i + k for i in range(len(quads)) for k in (0, 1, 2, 0, 2, 3)],
    )


def _glb_center(data):
    """Center of the bounding box of a single-node GLB, in the axes the viewer shows it in (z up)."""
    length = struct.unpack("<I", data[12:16])[0]
    doc = json.loads(data[20:20 + length])
    node = doc["nodes"][0]
    bounds = [doc["accessors"][p["attributes"]["POSITION"]] for m in doc["meshes"] for p in m["primitives"]]
    center = (np.min([b["min"] for b in bounds], axis=0) + np.max([b["max"] for b in bounds], axis=0)) / 2.0
    center = Rotation.from_quat(node["rotation"]).apply(center * node["scale"]) + node["translation"]
    return Rotation.from_euler("x", 90, degrees=True).apply(center)


def _identity_pose():
    return Pose(position=Vector3(x=0.0, y=0.0, z=0.0), orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0))


def build_path(center_coeffs, plan=None, lane_end_m=PATH_MIN_LENGTH_M):
    """
    Centerline of the path to draw, in the lane_ground frame.

    Args:
        center_coeffs: lane center [c0, c1, c2, c3], or None
        plan: predicted MPC states, 5 x (N+1) with x and y in the first two rows, or None
        lane_end_m: how far ahead the lane center is known
    Returns:
        (xs, ys, planned_m), planned_m is where the MPC plan ends (0 without a plan), or None if there is no path

    Past the plan the path follows the lane center. The gap between the two fades out over 10 m to avoid a step.
    """
    xs, ys, planned_m = np.empty(0), np.empty(0), 0.0
    if plan is not None:
        px, py = np.asarray(plan[0], dtype=np.float64), np.asarray(plan[1], dtype=np.float64)
        keep = np.concatenate([[True], np.diff(np.maximum.accumulate(px)) > 0.05])
        px, py = px[keep], py[keep]
        if len(px) > 1 and px[-1] - px[0] > 1.0:
            planned_m = float(px[-1])
            xs = np.linspace(px[0], px[-1], max(int((px[-1] - px[0]) / 0.75), 2))
            ys = np.interp(xs, px, py)

    end_m = min(PATH_MIN_LENGTH_M, lane_end_m)
    if center_coeffs is not None and end_m > planned_m + 1.0:
        ext = np.arange(planned_m + 0.75 if planned_m else 0.0, end_m, 0.75)
        center = np.polyval(np.asarray(center_coeffs)[::-1], ext)
        if planned_m:
            gap = ys[-1] - np.polyval(np.asarray(center_coeffs)[::-1], planned_m)
            center = center + gap * np.clip(1.0 - (ext - planned_m) / 10.0, 0.0, 1.0)
        xs, ys = np.concatenate([xs, ext]), np.concatenate([ys, center])

    return (xs, ys, planned_m) if len(xs) > 1 else None


class _SubscribeListener(ServerListener):
    """Remembers when a new viewer needs the car model, so it does not have to wait for the next repeat."""

    def __init__(self, topic, needs_send):
        self.topic = topic
        self.needs_send = needs_send

    def on_subscribe(self, client, channel):
        if channel.topic == self.topic:
            self.needs_send.set()


class FoxgloveBridge:
    """Sends simulation data to Foxglove. Every send_* method is a no-op until start() succeeded."""

    MODEL_TOPIC = "/ego/model"

    def __init__(self, host="127.0.0.1", port=8765):
        self.host = host
        self.port = port
        self.server = None
        self.channels = {}
        self._static_transforms = []
        self._model = None
        self._model_needed = threading.Event()
        self._model_sent_at = 0.0
        self._shown = {}  # entity ids currently visible, per channel
        self._reported = set()
        self._wheel_centers = {}  # frame -> position in base_link, empty without the car model
        self._last_position = None  # and when it was sent
        # Written by the send methods, read by the animation thread
        self._wheel_target = (0.0, 0.0)  # turning rate in rad/s, steering angle
        self._path_target = None  # path, brake, acceleration, stop distance and time of the update
        # Only used by the animation thread
        self._wheel_angle = 0.0
        self._brake = 0.0
        self._accel = 0.0
        self._flow_phase = 0.0
        self._drawn_path = None
        self._animation = None
        self._animation_stop = threading.Event()
        self._message = (None, False)
        self._message_ns = 0

    @property
    def running(self):
        return self.server is not None

    def start(self, sensors_cfg=None, camera=None):
        """
        Start the server and create the channels.

        Args:
            sensors_cfg: the vehicle entry of config/sensors.yaml, for the sensor mounts
            camera: GroundCamera of the lane fit, gives the height of the lane_ground frame
        Returns:
            True if the server is running. A failure is printed and leaves the bridge switched off.
        """
        if self.running:
            return True
        try:
            self.server = start_server(
                name="VisionPilot",
                host=self.host,
                port=self.port,
                server_listener=_SubscribeListener(self.MODEL_TOPIC, self._model_needed),
            )
        except Exception as e:
            print(f"[Foxglove] Server could not start on port {self.port}, visualization is off: {e}")
            return False

        self.channels = {
            "control": Channel("/vehicle_control", message_encoding="json", schema=VEHICLE_CONTROL_SCHEMA),
            "tf": FrameTransformsChannel("/tf"),
            "model": SceneUpdateChannel(self.MODEL_TOPIC),
            "lanes": SceneUpdateChannel("/lanes"),
            "path": SceneUpdateChannel("/path"),
            "hud": SceneUpdateChannel("/hud"),
            "lidar": PointCloudChannel("/lidar"),
            "image": CompressedImageChannel("/camera/image"),
            "detections": ImageAnnotationsChannel("/camera/detections"),
            "lane_overlay": ImageAnnotationsChannel("/camera/lanes"),
        }
        self._static_transforms = self._sensor_mounts(sensors_cfg or {}, camera)
        self._load_model()
        self._animation_stop.clear()
        self._animation = threading.Thread(target=self._animate, name="foxglove-animation", daemon=True)
        self._animation.start()
        print(f"[Foxglove] Server running, open ws://localhost:{self.port} in Lichtblick or Foxglove")
        return True

    def stop(self):
        if self.running:
            self._animation_stop.set()
            self._animation.join(timeout=2.0)
            self.server.stop()
            self.server = None

    @staticmethod
    def _sensor_mounts(sensors_cfg, camera):
        """(child frame, translation, rotation matrix) of the fixed frames below base_link."""
        mounts = []
        cam_cfg = sensors_cfg.get("camera_front")
        if cam_cfg:
            pos = beamng_to_base_link(cam_cfg["pos"])
            axes = vehicle_axes(beamng_to_base_link(cam_cfg.get("dir", [0, -1, 0])))
            optical = np.column_stack([-axes[:, 1], -axes[:, 2], axes[:, 0]])
            mounts.append(("camera_front", pos, optical))
            height = camera.height_m if camera is not None else pos[2]
            mounts.append(("lane_ground", pos - [0.0, 0.0, height], np.eye(3)))
        else:
            mounts.append(("lane_ground", np.zeros(3), np.eye(3)))
        lidar_cfg = sensors_cfg.get("lidar_top")
        if lidar_cfg:
            mounts.append(("lidar_top", beamng_to_base_link(lidar_cfg["pos"]), np.eye(3)))
        return mounts

    def _load_model(self):
        names = (BODY_MESH, *WHEEL_MESHES)
        missing = [name for name in names if not (MESH_DIR / f"{name}.glb").is_file()]
        if missing:
            print(f"[Foxglove] Car model is off, missing meshes in {MESH_DIR}: {', '.join(missing)}")
            return
        # Model axes (x left, -y forward) to base_link (x forward, y left): a quarter turn around z
        turn = Rotation.from_euler("z", 90, degrees=True)
        origin = np.array([MODEL_OFFSET_X_M, 0.0, 0.0])
        scale = Vector3(x=MODEL_SCALE, y=MODEL_SCALE, z=MODEL_SCALE)
        self._model = []
        for name in names:
            data = (MESH_DIR / f"{name}.glb").read_bytes()
            frame_id, position = "base_link", origin
            if name in WHEEL_MESHES:
                # A wheel gets a frame in its center, so rotating the frame turns the wheel on its axle
                center = turn.apply(_glb_center(data) * MODEL_SCALE) + origin
                self._wheel_centers[name] = center
                frame_id, position = name, origin - center
            pose = Pose(position=_vector(position), orientation=_quaternion(turn.as_matrix()))
            self._model.append((name, frame_id, ModelPrimitive(
                pose=pose, scale=scale, data=data, media_type="model/gltf-binary")))
        self._model_needed.set()

    def _animate(self):
        """Animation thread: frames at a steady rate, however fast the simulation is."""
        last = time.monotonic()
        while not self._animation_stop.wait(max(0.0, last + 1.0 / ANIMATION_FPS - time.monotonic())):
            now = time.monotonic()
            dt, last = min(now - last, 0.2), now
            target = self._path_target
            if target is not None and now - target[-1] < IDLE_AFTER_S:
                timestamp_ns = time.time_ns()
                self._animate_wheels(timestamp_ns, dt)
                self._animate_path(timestamp_ns, dt, *target[:-1])

    @_reports_errors
    def _animate_wheels(self, timestamp_ns, dt):
        if not self._wheel_centers:
            return
        rate, steering = self._wheel_target
        self._wheel_angle += MAX_WHEEL_STEP_RAD * math.tanh(rate * dt / MAX_WHEEL_STEP_RAD)
        self._wheel_angle %= 2 * math.pi
        self._send_transforms(timestamp_ns, [
            ("base_link", name, center,
             Rotation.from_euler("ZY", [steering if "front" in name else 0.0, self._wheel_angle]).as_matrix())
            for name, center in self._wheel_centers.items()
        ])

    @_reports_errors
    def _animate_path(self, timestamp_ns, dt, path, brake, accel, stop_at_m):
        follow = 1.0 - math.exp(-dt / PEDAL_SMOOTHING_S)
        self._brake += (min(max(brake, 0.0), 1.0) - self._brake) * follow
        self._accel += (min(max(accel / FULL_ACCEL_MPS2, 0.0), 1.0) - self._accel) * follow
        # Braking wins, and the arrows are gone for a moment when the direction changes
        flow = -self._brake if self._brake > FLOW_DEADBAND else self._accel
        flow = math.copysign(min(max(abs(flow) - FLOW_DEADBAND, 0.0) / 0.25, 1.0), flow)
        self._flow_phase = (self._flow_phase + math.copysign(FLOW_SPEED_MPS * dt, flow)) % FLOW_SPACING_M
        if path is None:
            self._drawn_path = None
            self._show("path", [], timestamp_ns)
            return

        xs, ys, planned_m = path
        end = max(xs[-1] * (1.0 - BRAKE_SHORTENING * self._brake), SHORTEST_PATH_M)
        if stop_at_m is not None:
            camera_x = next(pos[0] for name, pos, _ in self._static_transforms if name == "lane_ground")
            end = min(end, max(stop_at_m - camera_x - 1.0, 3.0))
        end = min(end, xs[-1])
        grid = np.linspace(xs[0], xs[-1], 48)
        shape = np.interp(grid, xs, ys)
        if self._drawn_path is not None:
            # Glide to the new shape and length instead of jumping there
            old_grid, old_shape, old_end = self._drawn_path
            follow = 1.0 - math.exp(-dt / SHAPE_SMOOTHING_S)
            old = np.interp(grid, old_grid, old_shape)
            shape, end = old + (shape - old) * follow, min(old_end + (end - old_end) * follow, xs[-1])
        self._drawn_path = (grid, shape, end)

        x = np.linspace(xs[0], end, 48)
        solid = 1.0 - np.clip((x - planned_m) / max(xs[-1] - planned_m, 1e-6), 0.0, 1.0)
        tip = _smoothstep((end - x) / 4.0)  # soft end, wherever the path was cut
        mesh = path_mesh(x, np.interp(x, grid, shape), 0.95 * np.minimum(solid, tip), flow, self._flow_phase)
        self._show("path", [("path", [mesh])], timestamp_ns)

    def _send_transforms(self, timestamp_ns, poses):
        """poses: (parent frame, child frame, translation, rotation matrix) each."""
        self.channels["tf"].log(FrameTransforms(transforms=[
            FrameTransform(timestamp=_stamp(timestamp_ns), parent_frame_id=parent, child_frame_id=child,
                           translation=_vector(pos), rotation=_quaternion(rot))
            for parent, child, pos, rot in poses
        ]), log_time=timestamp_ns)

    def _show(self, channel, entities, timestamp_ns, frame_id="lane_ground"):
        """Replace what a scene channel shows: entities that are not in the new set are removed."""
        ids = {entity_id for entity_id, _ in entities}
        gone = self._shown.get(channel, set()) - ids
        self._shown[channel] = ids
        if not entities and not gone:
            return
        stamp = _stamp(timestamp_ns)
        self.channels[channel].log(SceneUpdate(
            deletions=[SceneEntityDeletion(timestamp=stamp, type=SceneEntityDeletionType.MatchingId, id=i) for i in gone],
            entities=[
                SceneEntity(timestamp=stamp, frame_id=frame_id, frame_locked=True, id=i, triangles=triangles)
                for i, triangles in entities
            ],
        ), log_time=timestamp_ns)

    @_reports_errors
    def send_vehicle_control(self, timestamp_ns, speed_kph, steering, throttle, brake, target_speed_kph):
        self.channels["control"].log({
            "timestamp": timestamp_ns,
            "speed_kph": float(speed_kph),
            "target_speed_kph": float(target_speed_kph),
            "steering": float(steering),
            "throttle": float(throttle),
            "brake": float(brake),
        }, log_time=timestamp_ns)

    @_reports_errors
    def send_ego(self, timestamp_ns, position, direction, up=(0.0, 0.0, 1.0), wheel_angle_rad=0.0):
        """
        Vehicle pose in the map as transforms, plus the car model from time to time.
        wheel_angle_rad is the angle of the front wheels, positive to the left.
        """
        stamp = _stamp(timestamp_ns)
        axes = vehicle_axes(direction, up)
        poses = [("map", "base_link", position, axes)]
        poses += [("base_link", child, pos, rot) for child, pos, rot in self._static_transforms]
        self._send_transforms(timestamp_ns, poses)

        now = time.monotonic()
        position = np.asarray(position, dtype=np.float64)
        rate = 0.0
        if self._last_position is not None and self._wheel_centers:
            before, sent_at = self._last_position
            moved = float(np.dot(position - before, axes[:, 0]))
            if abs(moved) < 20.0:  # anything further is a reset of the car, not driving
                rate = moved / next(iter(self._wheel_centers.values()))[2] / max(now - sent_at, 0.01)
        self._last_position = (position, now)
        self._wheel_target = (rate, float(wheel_angle_rad))

        if self._model and (self._model_needed.is_set() or now - self._model_sent_at > MODEL_RESEND_S):
            self._model_needed.clear()
            self._model_sent_at = now
            # Locked to their frames, so the parts follow the transforms between two messages
            self.channels["model"].log(SceneUpdate(entities=[
                SceneEntity(timestamp=stamp, frame_id=frame_id, frame_locked=True, id=name, models=[model])
                for name, frame_id, model in self._model
            ]), log_time=timestamp_ns)

    @_reports_errors
    def send_lanes(self, timestamp_ns, lines):
        """
        Lane lines painted on the road.

        Args:
            lines: slot -> LaneFitter.fit_line result, empty or None clears them
        """
        entities = []
        for slot, fit in (lines or {}).items():
            ego = slot in (SLOT_EGO_LEFT, SLOT_EGO_RIGHT)
            # The ego lines also run alongside the car, outer lines only where they were seen
            xs = np.linspace(0.0 if ego else fit["x_min"], fit["x_max"], 40)
            ys = np.polyval(np.asarray(fit["coeffs"])[::-1], xs)
            alphas = (1.0 if ego else 0.7) * _smoothstep((xs[-1] - xs) / 15.0)
            color = EGO_LINE_COLOR if ego else OUTER_LINE_COLOR
            entities.append((f"lane_{slot}", [ribbon(xs, ys, LANE_LINE_WIDTH_M, 0.04, color, alphas)]))
        self._show("lanes", entities, timestamp_ns)

    @_reports_errors
    def send_path(self, path, brake=0.0, accel=0.0, stop_at_m=None):
        """
        Path of the car: solid over the MPC plan, fading out along the lane center. The animation thread draws it.

        Args:
            path: from build_path, or None
            brake: brake pedal, 0 to 1. Shortens the path and lets arrows run towards the car
            accel: acceleration of the car in m/s^2. Lets arrows run away from the car
            stop_at_m: distance of an obstacle the car brakes for, in base_link. The path ends there
        """
        self._path_target = (path, float(brake), float(accel), stop_at_m, time.monotonic())

    @_reports_errors
    def send_hud(self, timestamp_ns, speed_kph, target_speed_kph=None, message=None, alert=False):
        """
        Text in the 3D view: current speed, target speed and one message.

        Args:
            message: what the car is doing, such as "Emergency braking" or "Lane change left". None for nothing special.
                A second line, after a line break, is drawn smaller below it
            alert: draw the message in the warning color
        """
        if message is not None:
            self._message, self._message_ns = (message, alert), timestamp_ns
        elif timestamp_ns - self._message_ns > MESSAGE_HOLD_S * 1e9:
            self._message = (None, False)

        unit = "km/h" if target_speed_kph is None else f"km/h   Target {target_speed_kph:.0f}"
        shown, is_alert = self._message
        title, _, detail = (shown or "").partition("\n")
        lines = [
            ("speed", f"{speed_kph:.0f}", HUD_TEXT_COLOR),
            ("target", unit, HUD_DIM_COLOR),
            ("message", title, HUD_ALERT_COLOR if is_alert else HUD_TEXT_COLOR),
            ("detail", detail, HUD_TEXT_COLOR),
        ]
        self._show("hud", [(name, [hud_text(name, text, rgb)]) for name, text, rgb in lines if text], timestamp_ns, "base_link")

    @_reports_errors
    def send_lidar(self, timestamp_ns, points, frame_id="map"):
        """Point cloud, (N, 3). BeamNG returns world coordinates, hence the map frame."""
        points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        points = points[np.isfinite(points).all(axis=1)]
        f32 = PackedElementFieldNumericType.Float32
        self.channels["lidar"].log(PointCloud(
            timestamp=_stamp(timestamp_ns),
            frame_id=frame_id,
            pose=_identity_pose(),
            point_stride=12,
            fields=[PackedElementField(name=n, offset=4 * i, type=f32) for i, n in enumerate("xyz")],
            data=points.tobytes(),
        ), log_time=timestamp_ns)

    @_reports_errors
    def send_camera_image(self, timestamp_ns, img_bgr):
        ok, jpeg = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        self.channels["image"].log(CompressedImage(
            timestamp=_stamp(timestamp_ns), frame_id="camera_front", data=jpeg.tobytes(), format="jpeg",
        ), log_time=timestamp_ns)

    @_reports_errors
    def send_2d_detections(self, timestamp_ns, detections):
        """
        2D boxes on the camera image. An empty list clears the boxes of the previous frame.

        Args:
            detections: dicts with 'bbox' (x1, y1, x2, y2) in pixels, 'class', 'confidence' and
                'type' ('vehicle', 'sign' or 'traffic_light')
        """
        stamp = _stamp(timestamp_ns)
        boxes, labels = [], []
        for det in detections:
            x1, y1, x2, y2 = (float(c) for c in det["bbox"])
            rgb = DETECTION_COLORS.get(det["type"], (1.0, 1.0, 1.0))
            boxes.append(PointsAnnotation(
                timestamp=stamp,
                type=PointsAnnotationType.LineLoop,
                points=[Point2(x=x1, y=y1), Point2(x=x2, y=y1), Point2(x=x2, y=y2), Point2(x=x1, y=y2)],
                outline_color=_color(rgb),
                fill_color=_color(rgb, 0.12),
                thickness=4.0,
            ))
            labels.append(TextAnnotation(
                timestamp=stamp,
                position=Point2(x=x1, y=max(y1 - 6.0, 30.0)),
                text=f"{det['class']} {float(det['confidence']):.2f}",
                font_size=28.0,
                text_color=_color((1.0, 1.0, 1.0)),
                background_color=_color(rgb, 0.65),
            ))
        self.channels["detections"].log(ImageAnnotations(points=boxes, texts=labels), log_time=timestamp_ns)

    @_reports_errors
    def send_lane_overlay(self, timestamp_ns, lines, path, camera, img_shape):
        """The same lanes and path projected into the camera image. Nothing to draw clears the overlay."""
        stamp = _stamp(timestamp_ns)
        shapes = []

        def project(xs, ys):
            u, v, valid = camera.ground_to_image(xs, ys, img_shape)
            return [Point2(x=float(a), y=float(b)) for a, b in zip(u[valid], v[valid])]

        if path is not None:
            xs, ys, _ = path
            near = xs >= 3.0  # closer road is below the image
            if near.sum() > 1:
                left, right = ribbon_edges(xs[near], ys[near], PATH_WIDTH_M)
                outline = project(*left.T) + project(*right.T)[::-1]
                shapes.append(PointsAnnotation(
                    timestamp=stamp, type=PointsAnnotationType.LineLoop, points=outline,
                    outline_color=_color(PATH_COLOR, 0.9), fill_color=_color(PATH_COLOR, 0.5), thickness=2.0,
                ))
        for slot, fit in (lines or {}).items():
            ego = slot in (SLOT_EGO_LEFT, SLOT_EGO_RIGHT)
            xs = np.linspace(fit["x_min"], fit["x_max"], 40)
            shapes.append(PointsAnnotation(
                timestamp=stamp, type=PointsAnnotationType.LineStrip,
                points=project(xs, np.polyval(np.asarray(fit["coeffs"])[::-1], xs)),
                outline_color=_color(EGO_LINE_COLOR if ego else OUTER_LINE_COLOR), thickness=5.0 if ego else 3.0,
            ))
        self.channels["lane_overlay"].log(ImageAnnotations(points=shapes), log_time=timestamp_ns)
