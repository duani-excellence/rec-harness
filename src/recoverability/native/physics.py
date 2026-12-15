"""Native MuJoCo tabletop manipulation with the official Panda assets."""

from collections.abc import Mapping, Sequence
from math import ceil, isfinite
from numbers import Real
from types import TracebackType
from typing import Self

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from recoverability.environment.config import ControllerConfig, EnvironmentConfig
from recoverability.environment.controller import PositionController
from recoverability.environment.mujoco_env import MujocoEnvironment

TASKS = ("cube_lifting", "cube_stack", "cube_restack")
COLORS = {"red": (0.93, 0.055, 0.04, 1), "green": (0.035, 0.86, 0.10, 1)}
PAD_TCP = 0.1029  # Menagerie finger root 0.0584 m + primary pad center 0.0445 m.
PAD_GAP = 0.003  # Two inner faces at 0.0055 m minus the pad half-thickness of 0.004 m.


class NativeWorld:
    """One deterministic scene. Only trusted harness code accesses simulator state."""

    task_names = TASKS

    def __init__(self, task: str, seed: int, config: Mapping[str, object]) -> None:
        if task not in self.task_names:
            raise ValueError(f"Unknown native task {task!r}.")
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        self.table_height = float(config.get("table_height", 0.18))
        self.cube_size = float(config.get("cube_size", 0.04))
        self._grip_seconds = float(config.get("grip_seconds", 0.65))
        self._settle_seconds = float(config.get("settle_seconds", 0.25))
        self._move_timeout = float(config.get("move_timeout", 5.0))
        self._position_tolerance = float(config.get("position_tolerance", 0.004))
        jitter = float(config.get("spawn_jitter", 0.018))
        for field, value in (
            ("table_height", self.table_height),
            ("cube_size", self.cube_size),
            ("grip_seconds", self._grip_seconds),
            ("move_timeout", self._move_timeout),
            ("position_tolerance", self._position_tolerance),
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{field} must be finite and positive.")
        if not isfinite(jitter) or jitter < 0 or not isfinite(self._settle_seconds):
            raise ValueError("Spawn jitter and settling duration must be finite and non-negative.")
        if self._settle_seconds < 0:
            raise ValueError("settle_seconds must be non-negative.")

        positions = self._initial_positions(task, seed, jitter)

        self._env = MujocoEnvironment(
            EnvironmentConfig(
                timestep=config.get("timestep", 0.002),
                reset_joint_noise=0.0,
                viewer_hold_seconds=0.0,
            ),
            scene_setup=lambda spec: self._scene(spec, positions),
        )
        self.model, self.data = self._env.model, self._env.data
        self._env.site_id = self.model.site("native_pad_tcp").id
        self._finger_qpos = [
            int(self.model.jnt_qposadr[self.model.joint(f"finger_joint{i}").id]) for i in (1, 2)
        ]
        self._gripper = self.model.actuator("actuator8").id
        self._cube_ids = {name: self.model.body(name).id for name in positions}
        self._left = self.model.body("left_finger").id
        self._right = self.model.body("right_finger").id
        self._table = self.model.geom("tabletop").id
        self._orientation = Rotation.from_quat([1.0, 1.0, 0.0, 0.0])
        self._controller = PositionController(
            self._env,
            ControllerConfig(
                action_timeout_seconds=self._move_timeout,
                damping=0.02,
                ik_max_iterations=240,
                ik_max_step_rad=0.12,
                joint_limit_margin_rad=0.012,
                max_joint_speed_rad_s=config.get("max_joint_speed_rad_s", 1.0),
                orientation_tolerance_rad=config.get("orientation_tolerance_rad", 0.04),
            ),
            position_tolerance=self._position_tolerance,
        )
        self._advance(self._settle_seconds)

    def _initial_positions(self, task: str, seed: int, jitter: float) -> dict:
        radius = self.cube_size / 2
        rng = np.random.default_rng(seed)
        if task == "cube_restack":
            xy = np.array([0.46, 0.0]) + rng.uniform(-jitter, jitter, 2)
            positions = {
                "red": [*xy, self.table_height + radius],
                "green": [*xy, self.table_height + 3 * radius],
            }
        else:
            red_xy = np.array([0.46, -0.105]) + rng.uniform(-jitter, jitter, 2)
            green_xy = np.array([0.46, 0.105]) + rng.uniform(-jitter, jitter, 2)
            positions = {
                "red": [*red_xy, self.table_height + radius],
                "green": [*green_xy, self.table_height + radius],
            }
        return positions

    def _rgba(self, name: str) -> tuple:
        return COLORS[name]

    def _step(self) -> None:
        self._env.step()

    def _scene(self, spec: mujoco.MjSpec, positions: dict[str, list[float]]) -> None:
        box = mujoco.mjtGeom.mjGEOM_BOX
        spec.worldbody.add_geom(
            name="tabletop",
            type=box,
            pos=[0.51, 0, self.table_height / 2],
            size=[0.29, 0.30, self.table_height / 2],
            rgba=[0.52, 0.54, 0.56, 1],
            friction=[1.1, 0.01, 0.001],
            condim=4,
        )
        radius = self.cube_size / 2
        for name, xyz in positions.items():
            body = spec.worldbody.add_body(name=name, pos=xyz)
            body.add_freejoint(name=f"{name}_free")
            body.add_geom(
                name=f"{name}_cube",
                type=box,
                size=[radius, radius, radius],
                mass=0.04,
                rgba=self._rgba(name),
                friction=[1.5, 0.008, 0.001],
                condim=4,
                solref=[0.01, 1],
            )
        spec.body("hand").add_site(
            name="native_pad_tcp",
            pos=[0, 0, PAD_TCP],
            size=[0.002],
            rgba=[0, 0, 0, 0],
        )
        spec.worldbody.add_camera(
            name="overhead",
            pos=[0.48, 0, 1.10],
            xyaxes=[1, 0, 0, 0, 1, 0],
            fovy=42,
        )
        target = np.array([0.48, 0, self.table_height + 0.03])
        for name, xyz in (
            ("front", [0.92, -0.45, self.table_height + 0.46]),
            ("side", [0.81, 0.47, self.table_height + 0.44]),
        ):
            back = np.asarray(xyz) - target
            back /= np.linalg.norm(back)
            right = np.cross([0, 0, 1], back)
            right /= np.linalg.norm(right)
            up = np.cross(back, right)
            spec.worldbody.add_camera(name=name, pos=xyz, xyaxes=[*right, *up], fovy=46)

    def observe(self) -> dict:
        return {
            "tcp_xyz": self.data.site_xpos[self._env.site_id].tolist(),
            "gripper_width": PAD_GAP + float(self.data.qpos[self._finger_qpos].sum()),
            "sim_time": float(self.data.time),
        }

    def oracle(self) -> dict:
        """Read object state and force-bearing contacts for the trusted evaluator."""
        data = self.data
        data_geoms = self.model.geom_bodyid
        contact_pairs = set()
        normal = np.zeros(6)
        for index in range(data.ncon):
            contact = data.contact[index]
            if contact.efc_address >= 0:
                mujoco.mj_contactForce(self.model, data, index, normal)
                if normal[0] > 1e-6:
                    contact_pairs.add(frozenset((contact.geom1, contact.geom2)))
        body_pairs = {frozenset(int(data_geoms[geom]) for geom in pair) for pair in contact_pairs}
        table_pairs = {
            int(data_geoms[geom])
            for pair in contact_pairs
            if self._table in pair
            for geom in pair
            if geom != self._table
        }
        left = {
            name: frozenset((body, self._left)) in body_pairs
            for name, body in self._cube_ids.items()
        }
        right = {
            name: frozenset((body, self._right)) in body_pairs
            for name, body in self._cube_ids.items()
        }
        table = {name: body in table_pairs for name, body in self._cube_ids.items()}
        cubes = {name: data.xpos[body].tolist() for name, body in self._cube_ids.items()}
        objects = {}
        velocity = np.zeros(6)
        for name, body in self._cube_ids.items():
            mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
            objects[name] = {
                "position": cubes[name],
                "quaternion_wxyz": data.xquat[body].tolist(),
                "linvel": velocity[3:].tolist(),
                "angvel": velocity[:3].tolist(),
                "table_contact": table[name],
                "finger_contacts": [left[name], right[name]],
            }
        return {
            **self.observe(),
            "cubes": cubes,
            "objects": objects,
            "qpos": data.qpos.tolist(),
            "qvel": data.qvel.tolist(),
            "ctrl": data.ctrl.tolist(),
            "contacts": {
                "red_green": frozenset(self._cube_ids.values()) in body_pairs,
                "table": table,
                "left_finger": left,
                "right_finger": right,
            },
        }

    def _advance(self, seconds: float) -> None:
        for _ in range(ceil(seconds / self._env.timestep)):
            self._step()

    def _receipt(self, start: float, message: str, error_code: str | None = None) -> dict:
        return {
            "success": error_code is None,
            "message": message,
            "error_code": error_code,
            "duration": float(self.data.time) - start,
            "observation": self.observe(),
        }

    def move_to(self, xyz: Sequence[float]) -> dict:
        """Drive the nominal pad midpoint to a world-space goal with a downward grasp."""
        start = float(self.data.time)
        try:
            values = np.asarray(xyz)
            if (
                values.shape != (3,)
                or values.dtype.kind not in "iuf"
                or not np.isfinite(values).all()
            ):
                raise ValueError
            target = values.astype(float)
        except (TypeError, ValueError, OverflowError):
            return self._receipt(
                start, "Expected three finite world coordinates.", "invalid_target"
            )
        if target[2] < self.table_height + 0.008:
            return self._receipt(
                start, "The pad target is too low for the table.", "invalid_target"
            )
        controller = self._controller
        commands = controller.solve(target, self._orientation)
        if commands is None:
            return self._receipt(start, "No joint-limited downward pose found.", "unreachable")
        for _ in range(int(self._move_timeout / self._env.timestep)):
            final_commands = controller.command(commands)
            self._step()
            if final_commands and controller.at_target(target, self._orientation):
                return self._receipt(start, "Pad midpoint reached the target.")
        return self._receipt(start, "Pad midpoint did not converge before timeout.", "timeout")

    def grip(self, opened: bool) -> dict:
        """Run the model's original gripper actuator while holding the arm target."""
        start = float(self.data.time)
        if not isinstance(opened, bool):
            return self._receipt(start, "Expected an open or close boolean.", "invalid_argument")
        self.data.ctrl[self._gripper] = self.model.actuator_ctrlrange[self._gripper, int(opened)]
        self._advance(self._grip_seconds)
        return self._receipt(start, "Gripper command executed.")

    def wait(self, seconds: float) -> dict:
        start = float(self.data.time)
        if isinstance(seconds, bool) or not isinstance(seconds, Real) or not 0 <= seconds <= 5:
            return self._receipt(
                start, "Expected a wait of 0 through 5 seconds.", "invalid_argument"
            )
        self._advance(seconds)
        return self._receipt(start, "Wait completed.")

    def close(self) -> None:
        self._env.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
