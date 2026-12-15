"""Joint-limited DLS inverse kinematics and Panda position-servo commands."""

from math import dist

import mujoco
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from recoverability.environment.config import ControllerConfig
from recoverability.environment.mujoco_env import MujocoEnvironment
from recoverability.errors import ConfigurationError

type Vector = NDArray[np.float64]


class PositionController:
    def __init__(
        self, env: MujocoEnvironment, config: ControllerConfig, position_tolerance: float
    ) -> None:
        self._env = env
        self._config = config
        self._position_tolerance = position_tolerance
        model = env.model
        joint_limits = model.jnt_range[env.joint_ids]
        control_limits = model.actuator_ctrlrange[env.actuator_ids]
        self._lower = np.maximum(joint_limits[:, 0], control_limits[:, 0])
        self._lower += config.joint_limit_margin_rad
        self._upper = np.minimum(joint_limits[:, 1], control_limits[:, 1])
        self._upper -= config.joint_limit_margin_rad
        if np.any(self._lower >= self._upper):
            raise ConfigurationError("The joint limit margin leaves an empty joint range.")

        # The Panda arm is fixed to the world, and each joint is a hinge. The sum
        # of local offsets gives a conservative bound on the TCP's distance from
        # the origin, including any displacement from rotating around a hinge.
        body = model.site_bodyid[env.site_id]
        self._reach_bound = float(np.linalg.norm(model.site_pos[env.site_id]))
        while body:
            self._reach_bound += float(np.linalg.norm(model.body_pos[body]))
            body = model.body_parentid[body]
        self._reach_bound += 2 * float(np.linalg.norm(model.jnt_pos[env.joint_ids], axis=1).sum())

        self._scratch = mujoco.MjData(model)
        self._jacobian_position = np.empty((3, model.nv))
        self._jacobian_rotation = np.empty((3, model.nv))
        self._command_step = config.max_joint_speed_rad_s * env.timestep
        self._servo_gain = (
            model.actuator_gainprm[env.actuator_ids, 0] * model.actuator_gear[env.actuator_ids, 0]
        )

    def at_target(self, position: Vector, orientation: Rotation | None) -> bool:
        return self._matches(self._env.data, position, orientation)

    def _matches(
        self,
        data: mujoco.MjData,
        position: Vector,
        orientation: Rotation | None,
        *,
        tolerance_scale: float = 1.0,
    ) -> bool:
        if dist(data.site_xpos[self._env.site_id], position) > (
            self._position_tolerance * tolerance_scale
        ):
            return False
        if orientation is None:
            return True
        return float(np.linalg.norm(self._rotation_error(data, orientation))) <= (
            self._config.orientation_tolerance_rad * tolerance_scale
        )

    def _rotation_error(self, data: mujoco.MjData, orientation: Rotation) -> Vector:
        current = Rotation.from_matrix(data.site_xmat[self._env.site_id].reshape(3, 3))
        return (orientation * current.inv()).as_rotvec()

    def _hold_commands(self) -> Vector:
        env = self._env
        scratch = self._scratch
        # Menagerie's affine position servos generate torque proportional to
        # the command's offset from the joint position at zero velocity.
        mujoco.mj_fwdVelocity(env.model, scratch)
        holding_torque = scratch.qfrc_bias[env.dof_ids] - scratch.qfrc_passive[env.dof_ids]
        commands = scratch.qpos[env.qpos_ids] + holding_torque / self._servo_gain
        return np.clip(commands, self._lower, self._upper)

    def solve(self, position: Vector, orientation: Rotation | None) -> Vector | None:
        """Find position-servo targets using scratch data and static holding torque."""
        if dist(position, (0.0, 0.0, 0.0)) > self._reach_bound + self._position_tolerance:
            return None
        env = self._env
        scratch = self._scratch
        scratch.qpos[:] = env.data.qpos
        scratch.qpos[env.qpos_ids] = np.clip(scratch.qpos[env.qpos_ids], self._lower, self._upper)
        damping = self._config.damping**2 * np.eye(3 if orientation is None else 6)

        for _ in range(self._config.ik_max_iterations):
            mujoco.mj_fwdPosition(env.model, scratch)
            # Leave room for the position servos' residual tracking error.
            if self._matches(scratch, position, orientation, tolerance_scale=0.25):
                return self._hold_commands()

            mujoco.mj_jacSite(
                env.model, scratch, self._jacobian_position, self._jacobian_rotation, env.site_id
            )
            jacobian = self._jacobian_position[:, env.dof_ids]
            error = position - scratch.site_xpos[env.site_id]
            if orientation is not None:
                jacobian = np.vstack((jacobian, self._jacobian_rotation[:, env.dof_ids]))
                error = np.concatenate((error, self._rotation_error(scratch, orientation)))

            update = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping, error)
            scale = max(1.0, float(np.abs(update).max()) / self._config.ik_max_step_rad)
            current = scratch.qpos[env.qpos_ids]
            scratch.qpos[env.qpos_ids] = np.clip(current + update / scale, self._lower, self._upper)

        mujoco.mj_fwdPosition(env.model, scratch)
        if self._matches(scratch, position, orientation):
            return self._hold_commands()
        return None

    def command(self, control_target: Vector) -> bool:
        """Slew-limit the actuator positions and report when the final targets are set."""
        controls = self._env.data.ctrl[self._env.actuator_ids]
        commands = np.clip(
            control_target, controls - self._command_step, controls + self._command_step
        )
        self._env.data.ctrl[self._env.actuator_ids] = commands
        return np.array_equal(commands, control_target)
