"""Parameterized tabletop scenes; all motion uses the original Panda servo and gripper."""

from collections.abc import Callable

import mujoco
import numpy as np

from ..physics import NativeWorld


class TabletopWorld(NativeWorld):
    def __init__(self, task: str, seed: int, config: dict, layout: dict, palette: dict):
        self.layout = layout
        self.palette = palette
        self.task_names = (task,)
        self.sampler: Callable[[], None] | None = None
        self._sample_period = float(config.get("sample_period_s", 0.05))
        self._next_sample = 0.0
        super().__init__(task, seed, config)
        self._names_by_body = {body: name for name, body in self._cube_ids.items()}

    def _initial_positions(self, task: str, seed: int, jitter: float) -> dict:
        return {key: obj["position"] for key, obj in self.layout["objects"].items()}

    def _rgba(self, name: str) -> tuple:
        return tuple(self.palette[self.layout["objects"][name]["color"]])

    def _scene(self, spec: mujoco.MjSpec, positions: dict[str, list[float]]) -> None:
        super()._scene(spec, positions)
        for name, zone in self.layout["zones"].items():
            x, y = zone["center"]
            hx, hy = zone["half_extents"]
            for i, (cx, cy, sx, sy) in enumerate(
                (
                    (x - hx, y, 0.001, hy),
                    (x + hx, y, 0.001, hy),
                    (x, y - hy, hx, 0.001),
                    (x, y + hy, hx, 0.001),
                )
            ):
                spec.worldbody.add_geom(
                    name=f"marker_{name}_{i}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[sx, sy, 0.0001],
                    pos=[cx, cy, self.table_height + 0.00015],
                    group=1,
                    contype=0,
                    conaffinity=0,
                    rgba=[0.23, 0.25, 0.28, 1],
                )

    def _step(self) -> None:
        super()._step()
        if self.sampler is not None and self.data.time + 1e-9 >= self._next_sample:
            self._next_sample = float(self.data.time) + self._sample_period
            self.sampler()

    def oracle(self) -> dict:
        snapshot = super().oracle()
        snapshot["contacts"].pop("red_green")
        for name, obj in snapshot["objects"].items():
            obj["color"] = self.layout["objects"][name]["color"]
        supports = set()
        force = np.zeros(6)
        for i, contact in enumerate(self.data.contact):
            if contact.efc_address < 0:
                continue
            nz = float(contact.frame[2])
            if abs(nz) < 0.7:
                continue
            a, b = (self._names_by_body.get(int(self.model.geom_bodyid[g])) for g in contact.geom)
            if a is None or b is None or a == b:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, force)
            lower, upper = (a, b) if nz > 0 else (b, a)
            if force[0] > 1e-6 and snapshot["cubes"][lower][2] < snapshot["cubes"][upper][2]:
                supports.add((lower, upper))
        snapshot["contacts"]["supports"] = [list(edge) for edge in sorted(supports)]
        return snapshot
