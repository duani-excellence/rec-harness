"""A CPU pinhole RGB-D camera built from MuJoCo's visible-surface ray queries."""

import struct
import zlib
from dataclasses import dataclass

import mujoco
import numpy as np
from numpy.typing import NDArray


def png(rgb: NDArray[np.uint8]) -> bytes:
    """Encode an 8-bit RGB frame without a display or image dependencies."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    h, w, channels = rgb.shape
    if channels != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected an 8-bit RGB frame")
    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    lines = b"".join(b"\x00" + line.tobytes() for line in rgb)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(lines))
        + chunk(b"IEND", b"")
    )


@dataclass(frozen=True)
class Frame:
    rgb: NDArray[np.uint8]
    range_m: NDArray[np.float64]
    rays_world: NDArray[np.float64]
    origin: NDArray[np.float64]


class Cameras:
    """The only sensors for object localization. Cube body IDs and poses are never queried."""

    names = ("overhead", "front", "side")

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, config: dict, cube_size: float):
        cfg = config.get("camera", {})
        self.model, self.data = model, data
        self.size = int(cfg.get("resolution", 128))
        if not 32 <= self.size <= 512:
            raise ValueError("Camera resolution must be 32 to 512")
        self.cutoff = float(cfg.get("max_range_m", 2.5))
        self.min_pixels = int(cfg.get("min_pixels", 3))
        self.cube_size = cube_size
        self._cache: dict[str, Frame] = {}
        self._time = -1.0
        self._cam_rays = {}
        rows, cols = np.indices((self.size, self.size))
        for name in self.names:
            cam = model.camera(name)
            f = 0.5 * self.size / np.tan(np.radians(float(cam.fovy[0])) / 2)
            x = (cols + 0.5 - self.size / 2) / f
            y = (self.size / 2 - rows - 0.5) / f
            rays = np.stack([x, y, -np.ones_like(x)], axis=-1).reshape(-1, 3)
            self._cam_rays[name] = rays / np.linalg.norm(rays, axis=1, keepdims=True)
        colors = model.geom_rgba[:, :3].copy()
        assigned = model.geom_matid >= 0
        colors[assigned] = model.mat_rgba[model.geom_matid[assigned], :3]
        self._palette = (np.clip(colors, 0, 1) * 255).astype(np.uint8)

    def frame(self, name: str) -> Frame:
        if self._time != self.data.time:
            self._cache.clear()
            self._time = float(self.data.time)
        if name not in self._cache:
            cid = self.model.camera(name).id
            origin = self.data.cam_xpos[cid].copy()
            rotation = self.data.cam_xmat[cid].reshape(3, 3)
            rays = np.ascontiguousarray(self._cam_rays[name] @ rotation.T)
            ids = np.empty(len(rays), dtype=np.int32)
            ranges = np.empty(len(rays))
            groups = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
            mujoco.mj_multiRay(
                self.model,
                self.data,
                origin,
                rays.ravel(),
                groups,
                True,
                -1,
                ids,
                ranges,
                None,
                len(rays),
                self.cutoff,
            )
            rgb = np.full((len(rays), 3), [31, 34, 39], dtype=np.uint8)
            seen = ids >= 0
            rgb[seen] = self._palette[ids[seen]]
            self._cache[name] = Frame(rgb.reshape(self.size, self.size, 3), ranges, rays, origin)
        return self._cache[name]

    def locate(self, color: str) -> list[float] | None:
        if color not in ("red", "green"):
            raise ValueError("color must be red or green")
        clouds = []
        channel = 0 if color == "red" else 1
        for name in self.names:
            frame = self.frame(name)
            rgb = frame.rgb.reshape(-1, 3).astype(np.int16)
            primary = rgb[:, channel]
            others = np.maximum(rgb[:, 1 - channel], rgb[:, 2])
            mask = (primary > 80) & (primary > 2 * others) & (frame.range_m > 0)
            if mask.any():
                clouds.append(frame.origin + frame.rays_world[mask] * frame.range_m[mask, None])
        if sum(len(cloud) for cloud in clouds) < self.min_pixels:
            return None
        points = np.concatenate(clouds)
        lo, hi = np.quantile(points, [0.01, 0.99], axis=0)
        center = (lo + hi) / 2
        # At least part of the top or upper side is normally visible on this tabletop.
        center[2] = hi[2] - self.cube_size / 2
        return center.tolist()
