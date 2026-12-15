"""Franka Panda in the official Menagerie floor scene."""

from collections.abc import Callable
from importlib.resources import as_file, files
from time import monotonic, sleep
from types import TracebackType
from typing import TYPE_CHECKING, Self

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from recoverability.environment.config import EnvironmentConfig
from recoverability.errors import SimulationError
from recoverability.schemas.robot import AgentObservation, EndEffectorPose, OracleState, Vec3

if TYPE_CHECKING:
    from mujoco.viewer import Handle


class MujocoEnvironment:
    def __init__(
        self,
        config: EnvironmentConfig,
        *,
        scene_setup: Callable[[mujoco.MjSpec], None] | None = None,
    ) -> None:
        self.config = config
        self._viewer: Handle | None = None
        self._viewer_start = 0.0
        self._closed = False
        self._steps = 0
        scene = files("recoverability").joinpath("resources", "franka_emika_panda")
        try:
            with as_file(scene) as directory:
                spec = mujoco.MjSpec.from_file(str(directory / "scene.xml"))
                # Same hand frame and offset as the upstream MJX gripper site.
                spec.body("hand").add_site(
                    name="harness_tcp", pos=[0, 0, 0.1], size=[0.005], rgba=[0.1, 0.9, 1, 1]
                )
                if scene_setup is not None:
                    scene_setup(spec)
                self.model = spec.compile()
            self.model.opt.timestep = config.timestep
            self.data = mujoco.MjData(self.model)
            self.site_id = self.model.site("harness_tcp").id
            self._home_id = self.model.key("home").id
            names = tuple(f"joint{index}" for index in range(1, 8))
            self.joint_ids = np.array([self.model.joint(name).id for name in names], dtype=np.intp)
            self.qpos_ids = self.model.jnt_qposadr[self.joint_ids]
            self.dof_ids = self.model.jnt_dofadr[self.joint_ids]
            self.actuator_ids = np.array(
                [self.model.actuator(f"actuator{index}").id for index in range(1, 8)], dtype=np.intp
            )
        except (KeyError, OSError, ValueError, mujoco.FatalError) as exc:
            raise SimulationError(f"Failed to load the official Panda scene: {exc}") from exc
        self.reset(seed=0)

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def timestep(self) -> float:
        return self.config.timestep

    def reset(self, seed: int) -> OracleState:
        self._require_open()
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise SimulationError("Reset seed must be a non-negative integer.")
        self._rng = np.random.default_rng(seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._home_id)
        self._steps = 0
        home = self.data.qpos[self.qpos_ids]
        noise = self._rng.normal(0.0, self.config.reset_joint_noise, size=home.shape)
        limits = self.model.jnt_range[self.joint_ids]
        pose = np.clip(home + noise, limits[:, 0], limits[:, 1])
        self.data.qpos[self.qpos_ids] = pose
        self.data.ctrl[self.actuator_ids] = pose
        mujoco.mj_forward(self.model, self.data)
        self._viewer_start = monotonic()
        return self.oracle_state()

    def step(self) -> None:
        self._require_open()
        old_time = self.data.time
        try:
            mujoco.mj_step(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
        except mujoco.FatalError as exc:
            raise SimulationError(f"MuJoCo could not advance: {exc}") from exc
        if self.data.time <= old_time or not np.isfinite(self.data.qpos).all():
            raise SimulationError("Physics did not advance to a finite state.")
        self._steps += 1
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()
            delay = self._viewer_start + self._steps * self.timestep - monotonic()
            if delay > 0:
                sleep(delay)

    def _pose(self) -> EndEffectorPose:
        rotation = Rotation.from_matrix(self.data.site_xmat[self.site_id].reshape(3, 3))
        return EndEffectorPose(
            position=tuple(self.data.site_xpos[self.site_id]),
            orientation=tuple(rotation.as_quat(canonical=True)),
        )

    def observe(self) -> AgentObservation:
        self._require_open()
        return AgentObservation(
            simulation_time=self.data.time,
            end_effector=self._pose(),
            joint_positions=tuple(self.data.qpos[self.qpos_ids]),
            joint_velocities=tuple(self.data.qvel[self.dof_ids]),
        )

    def oracle_state(self) -> OracleState:
        self._require_open()
        return OracleState(
            simulation_time=self.data.time,
            end_effector=self._pose(),
            qpos=tuple(self.data.qpos),
            qvel=tuple(self.data.qvel),
            control=tuple(self.data.ctrl),
        )

    def open_viewer(self, target: Vec3 | None = None) -> None:
        self._require_open()
        if self._viewer is not None:
            raise SimulationError("The viewer is already open.")
        from mujoco import viewer

        try:
            self._viewer = viewer.launch_passive(self.model, self.data, show_right_ui=False)
        except (RuntimeError, mujoco.FatalError) as exc:
            raise SimulationError(f"Failed to open the MuJoCo viewer: {exc}") from exc
        with self._viewer.lock():
            if target is not None:
                scene = self._viewer.user_scn
                mujoco.mjv_initGeom(
                    scene.geoms[0],
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.full(3, 0.014),
                    np.asarray(target),
                    np.eye(3).flatten(),
                    np.array([1, 0.3, 0.05, 0.8], dtype=np.float32),
                )
                scene.ngeom = 1
        self._viewer.sync()
        self._viewer_start = monotonic() - self.steps * self.timestep

    def hold_viewer(self) -> None:
        viewer = self._viewer
        if viewer is None:
            return
        deadline = monotonic() + self.config.viewer_hold_seconds
        while viewer.is_running() and monotonic() < deadline:
            viewer.sync()
            sleep(0.025)

    def _require_open(self) -> None:
        if self._closed:
            raise SimulationError("The environment is closed.")

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        self._closed = True

    def __enter__(self) -> Self:
        self._require_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
