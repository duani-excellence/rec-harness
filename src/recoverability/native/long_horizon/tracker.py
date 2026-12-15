"""Track cubes from public, calibrated RGB-D surfaces across three views."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite, sqrt
from numbers import Real
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from recoverability.native.perception import Frame

VIEWS = ("overhead", "front", "side")
COLORS = frozenset(("red", "green", "blue", "yellow", "purple", "orange"))

type Vec = NDArray[np.float64]


class CameraFrames(Protocol):
    def frame(self, name: str) -> Frame: ...


@dataclass(frozen=True, slots=True)
class _Detection:
    position: Vec
    confidence: float
    views: tuple[str, ...]


@dataclass(slots=True)
class _Track:
    track_id: str
    color: str
    last_position: Vec
    last_seen: float
    detection: _Detection | None
    predicted_delta: Vec = field(default_factory=lambda: np.zeros(3))


class MultiObjectTracker:
    """Fuse visible colored surfaces and keep same-color identities across frames.

    A missing or ambiguous match stays UNKNOWN. The latest spatial anchor is
    private association state and is never presented as a current observation.
    An optional, explicitly identified public grasp can propagate that anchor
    using the observed TCP displacement during consecutive held frames.
    """

    def __init__(
        self, cameras: CameraFrames, palette: Mapping[str, Sequence[float]], cube_size: float
    ) -> None:
        if not isfinite(cube_size) or cube_size <= 0:
            raise ValueError("cube_size must be finite and positive.")
        if not palette or any(color not in COLORS for color in palette):
            raise ValueError("palette must use public cube color names.")
        self._cameras = cameras
        self._cube_size = cube_size
        self._palette: dict[str, NDArray[np.int16]] = {}
        for color, rgba in sorted(palette.items()):
            value = np.asarray(rgba, dtype=float)
            if (
                value.shape != (4,)
                or not np.isfinite(value).all()
                or not ((value >= 0) & (value <= 1)).all()
            ):
                raise ValueError(f"Expected normalized RGBA for {color!r}.")
            self._palette[color] = np.floor(value[:3] * 255).astype(np.int16)
        values = list(self._palette.values())
        if any(np.abs(a - b).max() <= 16 for i, a in enumerate(values) for b in values[i + 1 :]):
            raise ValueError("Palette colors must be distinct at camera RGB precision.")

        self._tracks: list[_Track] = []
        self._timestamp = -1.0
        self._held_track_id: str | None = None
        self._tcp: Vec | None = None

    def observe(
        self,
        timestamp: float,
        *,
        robot_state: Mapping[str, object] | None = None,
        held_track_id: str | None = None,
    ) -> list[dict[str, object]]:
        """Return observations in stable track ID order at the supplied simulation time."""
        if (
            not isinstance(timestamp, Real)
            or isinstance(timestamp, bool)
            or not isfinite(timestamp)
            or timestamp < 0
            or timestamp < self._timestamp
        ):
            raise ValueError("Expected a finite and nondecreasing simulation timestamp.")
        timestamp = float(timestamp)
        tcp = None
        if held_track_id is not None:
            if robot_state is None or "tcp_xyz" not in robot_state:
                raise ValueError("A held-track hint requires public tcp_xyz coordinates.")
            tcp = np.array(robot_state["tcp_xyz"], dtype=float, copy=True)
            if tcp.shape != (3,) or not np.isfinite(tcp).all():
                raise ValueError("Expected three finite public tcp_xyz coordinates.")

        visible = self._detect()
        if (
            held_track_id is not None
            and held_track_id == self._held_track_id
            and self._tcp is not None
            and timestamp > self._timestamp
        ):
            for track in self._tracks:
                if track.track_id == held_track_id:
                    track.predicted_delta += tcp - self._tcp
                    break
        self._held_track_id, self._tcp = held_track_id, tcp
        self._timestamp = timestamp
        for track in self._tracks:
            track.detection = None
        for color, detections in visible.items():
            self._associate(color, detections, timestamp)
        return [
            self._observation(track, timestamp)
            for track in sorted(self._tracks, key=lambda item: item.track_id)
        ]

    def _detect(self) -> dict[str, list[_Detection]]:
        clouds: dict[str, list[Vec]] = {color: [] for color in self._palette}
        views: dict[str, list[NDArray[np.intp]]] = {color: [] for color in self._palette}
        labels = tuple(self._palette)
        prototypes = np.stack(tuple(self._palette.values()))
        for index, name in enumerate(VIEWS):
            frame = self._cameras.frame(name)
            rgb = frame.rgb.reshape(-1, 3).astype(np.int16)
            ranges = frame.range_m.reshape(-1)
            rays = frame.rays_world.reshape(-1, 3)
            differences = np.abs(rgb[:, None, :] - prototypes[None, :, :]).max(axis=2)
            nearest = differences.argmin(axis=1)
            valid = np.isfinite(ranges) & (ranges > 0) & (differences.min(axis=1) <= 8)
            for label, color in enumerate(labels):
                mask = valid & (nearest == label)
                if mask.any():
                    points = frame.origin + rays[mask] * ranges[mask, None]
                    points = points[np.isfinite(points).all(axis=1)]
                    if len(points):
                        clouds[color].append(points)
                        views[color].append(np.full(len(points), index, dtype=np.intp))
        return {
            color: self._cluster(np.concatenate(clouds[color]), np.concatenate(views[color]))
            if clouds[color]
            else []
            for color in labels
        }

    def _cluster(self, points: Vec, views: NDArray[np.intp]) -> list[_Detection]:
        side = self._cube_size
        # Voxelize only for graph construction. Estimate pose from the original rays.
        cells = np.floor(points / (side / 12)).astype(np.int64)
        _, representatives, inverse = np.unique(
            cells, axis=0, return_index=True, return_inverse=True
        )
        links = cKDTree(points[representatives]).query_pairs(side * 0.28, output_type="ndarray")
        graph = coo_matrix(
            (np.ones(len(links), dtype=bool), (links[:, 0], links[:, 1])),
            shape=(len(representatives), len(representatives)),
        )
        count, groups = connected_components(graph, directed=False, return_labels=True)
        groups = groups[inverse]
        detections = []
        for group in range(count):
            mask = groups == group
            if mask.sum() < 6:
                continue
            lo, hi = np.quantile(points[mask], [0.01, 0.99], axis=0)
            spans = hi - lo
            # A merged same-color silhouette cannot justify one cube at its midpoint.
            if spans.max() > side * (sqrt(3) + 0.04) or max(spans[:2]) < side * 0.30:
                continue
            if min(spans[:2]) < side * 0.24:
                continue
            position = (lo + hi) / 2
            if spans[2] < side:
                position[2] = hi[2] - side / 2
            cameras = tuple(VIEWS[i] for i in np.unique(views[mask]))
            confidence = min(1.0, 0.35 + 0.14 * len(cameras) + 0.22 * min(spans[:2]) / side)
            detections.append(_Detection(position, float(confidence), cameras))
        detections.sort(key=lambda detection: tuple(detection.position))
        return detections

    def _associate(self, color: str, detections: list[_Detection], timestamp: float) -> None:
        if not detections:
            return
        tracks = [track for track in self._tracks if track.color == color]
        matched: dict[int, int] = {}
        ambiguous: set[int] = set()
        if tracks:
            anchors = np.stack([track.last_position + track.predicted_delta for track in tracks])
            observations = np.stack([item.position for item in detections])
            distances = np.linalg.norm(anchors[:, None] - observations, axis=2)
            limits = np.array(
                [
                    self._cube_size * 2.25
                    + min(self._cube_size * 4, (timestamp - track.last_seen) * 0.20)
                    for track in tracks
                ]
            )
            gate = distances <= limits[:, None]
            candidates = np.where(gate, distances, 1e6)
            rows, cols = linear_sum_assignment(candidates)
            for row, col in zip(rows, cols, strict=True):
                if not gate[row, col]:
                    continue
                alternatives = np.delete(candidates[:, col], row)
                if np.any(np.abs(alternatives - distances[row, col]) < self._cube_size * 0.15):
                    ambiguous.add(col)
                    continue
                track = tracks[row]
                detection = detections[col]
                track.last_position = detection.position
                track.predicted_delta.fill(0)
                track.last_seen = timestamp
                track.detection = detection
                matched[col] = row
        else:
            gate = np.zeros((0, len(detections)), dtype=bool)

        unpaired_tracks = np.ones(len(tracks), dtype=bool)
        if matched:
            unpaired_tracks[list(matched.values())] = False
        for col, detection in enumerate(detections):
            if col in matched or col in ambiguous or gate[unpaired_tracks, col].any():
                continue
            new_id = f"cube-{len(self._tracks) + 1:04d}"
            self._tracks.append(_Track(new_id, color, detection.position, timestamp, detection))

    @staticmethod
    def _observation(track: _Track, timestamp: float) -> dict[str, object]:
        detection = track.detection
        return {
            "track_id": track.track_id,
            "color": track.color,
            "class_label": "cube",
            "position": detection.position.tolist() if detection else None,
            "confidence": detection.confidence if detection else 0.0,
            "visibility": "VISIBLE" if detection else "UNKNOWN",
            "timestamp": timestamp,
            "observation_source": f"rgbd:{','.join(detection.views)}" if detection else "rgbd:none",
            "orientation": None,
        }
