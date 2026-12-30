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
"""

import functools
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

from src.perception.lane_detection.slots import SLOT_EGO_LEFT, SLOT_EGO_RIGHT

MESH_DIR = Path(__file__).parent / "3d_model" / "bmw_x5" / "meshes"
MESH_FILES = ("car_body.glb", "wheel_front_left.glb", "wheel_front_right.glb", "wheel_rear_left.glb", "wheel_rear_right.glb")

# The meshes share one origin, so body and wheels all use the same pose. They were exported with a node scale of
# 0.01 on vertices that are already close to meters, which makes the car 5 cm long. This brings it back to 4.94 m.
MODEL_SCALE = 90.5
# The mesh origin is on the road, 10 cm off the point between the axles along the car
MODEL_OFFSET_X_M = -0.10

# Foxglove does not replay old messages. A panel that is rebuilt mid-drive (layout import) misses the car otherwise.
# Viewers cache the meshes by checksum, so a repeat costs them little.
MODEL_RESEND_S = 3.0

PATH_COLOR = (0.01, 0.09, 0.5)
PATH_WIDTH_M = 1.7
PATH_MIN_LENGTH_M = 35.0  # the plan is extended along the lane center up to here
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
            "lidar": PointCloudChannel("/lidar"),
            "image": CompressedImageChannel("/camera/image"),
            "detections": ImageAnnotationsChannel("/camera/detections"),
            "lane_overlay": ImageAnnotationsChannel("/camera/lanes"),
        }
        self._static_transforms = self._sensor_mounts(sensors_cfg or {}, camera)
        self._load_model()
        print(f"[Foxglove] Server running, open ws://localhost:{self.port} in Lichtblick or Foxglove")
        return True

    def stop(self):
        if self.running:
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
        missing = [name for name in MESH_FILES if not (MESH_DIR / name).is_file()]
        if missing:
            print(f"[Foxglove] Car model is off, missing meshes in {MESH_DIR}: {', '.join(missing)}")
            return
        # Model axes (x left, -y forward) to base_link (x forward, y left): a quarter turn around z
        turn = Rotation.from_euler("z", 90, degrees=True)
        pose = Pose(position=Vector3(x=MODEL_OFFSET_X_M, y=0.0, z=0.0), orientation=_quaternion(turn.as_matrix()))
        scale = Vector3(x=MODEL_SCALE, y=MODEL_SCALE, z=MODEL_SCALE)
        self._model = [
            ModelPrimitive(pose=pose, scale=scale, data=(MESH_DIR / name).read_bytes(), media_type="model/gltf-binary")
            for name in MESH_FILES
        ]
        self._model_needed.set()

    def _show(self, channel, entities, timestamp_ns):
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
                SceneEntity(timestamp=stamp, frame_id="lane_ground", frame_locked=True, id=i, triangles=triangles)
                for i, triangles in entities
            ],
        ), log_time=timestamp_ns)

    @_reports_errors
    def send_vehicle_control(self, timestamp_ns, speed_kph, steering, throttle, brake):
        self.channels["control"].log({
            "timestamp": timestamp_ns,
            "speed_kph": float(speed_kph),
            "steering": float(steering),
            "throttle": float(throttle),
            "brake": float(brake),
        }, log_time=timestamp_ns)

    @_reports_errors
    def send_ego(self, timestamp_ns, position, direction, up=(0.0, 0.0, 1.0)):
        """Vehicle pose in the map as transforms, plus the car model from time to time."""
        stamp = _stamp(timestamp_ns)
        poses = [("map", "base_link", position, vehicle_axes(direction, up))]
        poses += [("base_link", child, pos, rot) for child, pos, rot in self._static_transforms]
        self.channels["tf"].log(FrameTransforms(transforms=[
            FrameTransform(timestamp=stamp, parent_frame_id=parent, child_frame_id=child,
                           translation=_vector(pos), rotation=_quaternion(rot))
            for parent, child, pos, rot in poses
        ]), log_time=timestamp_ns)

        now = time.monotonic()
        if self._model and (self._model_needed.is_set() or now - self._model_sent_at > MODEL_RESEND_S):
            self._model_needed.clear()
            self._model_sent_at = now
            # Locked to base_link, so the car follows the transforms between two messages
            self.channels["model"].log(SceneUpdate(entities=[
                SceneEntity(timestamp=stamp, frame_id="base_link", frame_locked=True, id="ego", models=self._model)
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
            alphas = np.full(len(xs), 1.0 if ego else 0.7)
            color = EGO_LINE_COLOR if ego else OUTER_LINE_COLOR
            entities.append((f"lane_{slot}", [ribbon(xs, ys, LANE_LINE_WIDTH_M, 0.04, color, alphas)]))
        self._show("lanes", entities, timestamp_ns)

    @_reports_errors
    def send_path(self, timestamp_ns, path):
        """Path ribbon: solid over the MPC plan, fading out along the lane center. path is from build_path, or None."""
        entities = []
        if path is not None:
            xs, ys, planned_m = path
            fade = np.clip((xs - planned_m) / max(xs[-1] - planned_m, 1e-6), 0.0, 1.0)
            entities.append(("path", [ribbon(xs, ys, PATH_WIDTH_M, 0.03, PATH_COLOR, 0.9 * (1.0 - fade) + 0.05)]))
        self._show("path", entities, timestamp_ns)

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
