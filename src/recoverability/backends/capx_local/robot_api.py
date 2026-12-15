"""Policy access to the archived Panda joint controller and proprioception."""

from collections.abc import Callable, Sequence
from math import ceil, isfinite
from numbers import Real
from typing import Any

import numpy as np

PUBLIC_METHODS = ("observe", "move_to_joints", "open_gripper", "close_gripper", "wait")


class LocalRobot:
    __slots__ = ("_joint_limits", "_low", "_solver")

    def __init__(self, low: Any) -> None:
        self._low = low
        self._solver: Callable[..., list[float]] | None = None
        env = low.robosuite_env
        if len(env.robots) != 1 or env.action_dim != 8:
            raise RuntimeError("Expected the archived 7-joint Panda plus one gripper command.")
        joints = env.robots[0].arm_joint_indexes
        self._joint_limits = np.array(env.sim.model.jnt_range[joints], dtype=float)
        if self._joint_limits.shape != (7, 2) or not np.isfinite(self._joint_limits).all():
            raise RuntimeError("Invalid Panda joint limits in the archived MuJoCo model.")

    def enable_ik(self, solver: Callable[..., list[float]]) -> None:
        self._solver = solver

    def solve_ik(
        self, target_pose_wxyz_xyz: Sequence[float], prev_cfg: Sequence[float] | None = None
    ) -> list[float]:
        """Use the archived Panda solver in its native base and hand frame."""
        if self._solver is None:
            raise RuntimeError("Local PyRoKi has not been enabled")
        return self._solver(target_pose_wxyz_xyz, prev_cfg)

    def _sensor(self, observations: dict[str, Any], key: str, size: int) -> list[float]:
        if key not in observations:
            raise RuntimeError(f"CaP-X public robot signal is missing: {key}.")
        value = np.asarray(observations[key], dtype=float)
        if value.shape != (size,) or not np.isfinite(value).all():
            raise RuntimeError(f"CaP-X public robot signal is invalid: {key}.")
        return value.tolist()

    def observe(self) -> dict[str, object]:
        """Read simulated encoders and site pose in the MuJoCo world frame."""
        env = self._low.robosuite_env
        raw = env._get_observations(force_update=True)
        simulation_time = float(env.sim.data.time)
        if not isfinite(simulation_time):
            raise RuntimeError("CaP-X returned a non-finite simulation time.")
        sensors: dict[str, object] = {
            "joint_positions": self._sensor(raw, "robot0_joint_pos", 7),
            "joint_velocities": self._sensor(raw, "robot0_joint_vel", 7),
            "gripper_joint_positions": self._sensor(raw, "robot0_gripper_qpos", 2),
            "eef_position": self._sensor(raw, "robot0_eef_pos", 3),
            "eef_quaternion_xyzw": self._sensor(raw, "robot0_eef_quat_site", 4),
            "frame": "world",
            "sim_time": simulation_time,
        }

        if self._solver is not None:
            from recoverability.backends.capx_local.native_ik import hand_pose

            sensors["hand_pose_base_wxyz_xyz"] = hand_pose(self._low)
        return sensors

    def _remaining(self) -> int:
        low = self._low
        env = low.robosuite_env
        if env.done:
            return 0
        return max(
            0,
            min(
                int(low.max_steps - low._sim_step_count),
                int(env.horizon - env.timestep),
            ),
        )

    def _receipt(
        self, start: int, error_code: str | None = None, **details: object
    ) -> dict[str, object]:
        return {
            "success": error_code is None,
            "error_code": error_code,
            "steps": int(self._low.robosuite_env.timestep) - start,
            "observation": self.observe(),
            **details,
        }

    def move_to_joints(
        self, joints: Sequence[float], *, tolerance: float = 0.02, max_steps: int = 100
    ) -> dict[str, object]:
        """Command seven absolute Panda joint angles in radians through native servos."""
        target = np.asarray(joints)
        if target.shape != (7,) or target.dtype.kind not in "iuf" or not np.isfinite(target).all():
            raise ValueError("joints must contain seven finite numeric values in radians.")
        if (target < self._joint_limits[:, 0]).any() or (target > self._joint_limits[:, 1]).any():
            raise ValueError("Requested joint angles exceed the archived Panda's joint limits.")
        if (
            not isinstance(tolerance, Real)
            or isinstance(tolerance, bool)
            or not isfinite(tolerance)
            or tolerance <= 0
        ):
            raise ValueError("tolerance must be finite and positive.")
        if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps <= 0:
            raise ValueError("max_steps must be a positive integer.")

        low = self._low
        start = int(low.robosuite_env.timestep)
        remaining = self._remaining()
        if not remaining:
            return self._receipt(start, "episode_timeout")
        low.move_to_joints_blocking(
            target.astype(float),
            tolerance=tolerance,
            max_steps=min(max_steps, remaining),
        )
        signals = low.robosuite_env._get_observations(force_update=True)
        current = self._sensor(signals, "robot0_joint_pos", 7)
        error = float(np.linalg.norm(np.asarray(current) - target))
        code = None
        if error >= tolerance:
            code = "episode_timeout" if self._remaining() == 0 else "action_timeout"
        return self._receipt(start, code, joint_error_rad=error)

    def _hold(self, steps: int, gripper_fraction: float | None = None) -> dict[str, object]:
        low = self._low
        start = int(low.robosuite_env.timestep)
        allowed = min(steps, self._remaining())
        if allowed and gripper_fraction is not None:
            low._set_gripper(gripper_fraction)
        for _ in range(allowed):
            low._step_once()
        return self._receipt(start, "episode_timeout" if allowed != steps else None)

    def open_gripper(self) -> dict[str, object]:
        """Open the Panda gripper using the archive's 30-control-step hold."""
        return self._hold(30, gripper_fraction=1.0)

    def close_gripper(self) -> dict[str, object]:
        """Close the Panda gripper using the archive's 30-control-step hold."""
        return self._hold(30, gripper_fraction=0.0)

    def wait(self, seconds: float) -> dict[str, object]:
        """Hold the current command for up to one simulated second."""
        if not isinstance(seconds, Real) or isinstance(seconds, bool) or not 0 < seconds <= 1:
            raise ValueError("wait requires 0 < seconds <= 1.")
        return self._hold(ceil(seconds * self._low.robosuite_env.control_freq))
