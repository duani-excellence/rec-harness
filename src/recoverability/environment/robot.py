"""Policy-facing robot interface and its MuJoCo implementation."""

from collections.abc import Sequence
from math import ceil, floor, inf, isfinite, nextafter
from numbers import Real
from typing import Protocol
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

from recoverability.environment.config import ControllerConfig
from recoverability.environment.controller import PositionController, Vector
from recoverability.environment.mujoco_env import MujocoEnvironment
from recoverability.errors import ConfigurationError, ErrorCode, SimulationError
from recoverability.schemas.robot import ActionResult, AgentObservation


class Robot(Protocol):
    def observe(self) -> ActionResult:
        """Read the public robot observation without advancing simulation."""

    def move_to(
        self, position: Sequence[float], orientation: Sequence[float] | None = None
    ) -> ActionResult:
        """Move the TCP to a world-space position in meters and optional XYZW orientation."""

    def wait(self, seconds: float) -> ActionResult:
        """Advance the simulation while maintaining the current actuator targets."""


def _vector(value: Sequence[float], size: int) -> Vector | None:
    try:
        vector = np.asarray(value)
        if vector.shape != (size,) or vector.dtype.kind not in "iuf":
            return None
        vector = vector.astype(np.float64)
    except (OverflowError, TypeError, ValueError):
        return None
    return vector if np.isfinite(vector).all() else None


class MujocoRobot:
    def __init__(
        self,
        env: MujocoEnvironment,
        config: ControllerConfig,
        *,
        position_tolerance: float,
        episode_max_steps: int | None = None,
    ) -> None:
        if not isfinite(position_tolerance) or position_tolerance <= 0:
            raise ConfigurationError("The position tolerance must be finite and positive.")
        if episode_max_steps is not None and episode_max_steps < 0:
            raise ConfigurationError("The episode step limit must be non-negative.")
        self._env = env
        self._controller = PositionController(env, config, position_tolerance)
        self._episode_max_steps = episode_max_steps
        action_steps = nextafter(config.action_timeout_seconds / env.timestep, inf)
        if not isfinite(action_steps):
            raise ConfigurationError("The action timeout is too large for the simulation timestep.")
        self._action_max_steps = floor(action_steps)

    def observe(self) -> ActionResult:
        return self._finish(self._env.steps, self._env.observe(), "Observation captured.")

    def _budget(self, start: int) -> tuple[int, ErrorCode]:
        if self._episode_max_steps is not None:
            remaining = self._episode_max_steps - start
            if remaining <= self._action_max_steps:
                return max(0, remaining), ErrorCode.EPISODE_TIMEOUT
        return self._action_max_steps, ErrorCode.ACTION_TIMEOUT

    def _finish(
        self,
        start: int,
        previous: AgentObservation,
        message: str,
        code: ErrorCode | None = None,
    ) -> ActionResult:
        observation = previous
        if self._env.steps != start or code == ErrorCode.SIMULATION_ERROR:
            try:
                observation = self._env.observe()
            except (SimulationError, ValueError) as exc:
                code = ErrorCode.SIMULATION_ERROR
                message = f"{message} A new observation was unavailable: {exc}"
        return ActionResult(
            action_id=uuid4().hex,
            success=code is None,
            error_code=code,
            message=message,
            duration=(self._env.steps - start) * self._env.timestep,
            observation=observation,
        )

    def move_to(
        self, position: Sequence[float], orientation: Sequence[float] | None = None
    ) -> ActionResult:
        start = self._env.steps
        previous = self._env.observe()
        target = _vector(position, 3)
        if target is None:
            return self._finish(
                start,
                previous,
                "Position must contain three finite numbers.",
                ErrorCode.INVALID_ARGUMENT,
            )
        rotation = None
        if orientation is not None:
            quaternion = _vector(orientation, 4)
            if quaternion is None or not np.any(quaternion):
                return self._finish(
                    start,
                    previous,
                    "Orientation must be a finite, nonzero XYZW quaternion.",
                    ErrorCode.INVALID_ARGUMENT,
                )
            rotation = Rotation.from_quat(quaternion / np.abs(quaternion).max())

        budget, timeout = self._budget(start)
        controller = self._controller
        try:
            if controller.at_target(target, rotation):
                return self._finish(start, previous, "TCP reached the target.")
            if budget > 0:
                control_target = controller.solve(target, rotation)
                if control_target is None:
                    return self._finish(
                        start,
                        previous,
                        "DLS found no joint-limited IK solution for the target.",
                        ErrorCode.UNREACHABLE_TARGET,
                    )
                for _ in range(budget):
                    command_reached = controller.command(control_target)
                    self._env.step()
                    if command_reached and controller.at_target(target, rotation):
                        return self._finish(start, previous, "TCP reached the target.")
        except (SimulationError, np.linalg.LinAlgError) as exc:
            return self._finish(start, previous, str(exc), ErrorCode.SIMULATION_ERROR)
        return self._finish(
            start, previous, "TCP did not reach the target before the deadline.", timeout
        )

    def wait(self, seconds: float) -> ActionResult:
        start = self._env.steps
        previous = self._env.observe()
        try:
            valid = (
                isinstance(seconds, Real)
                and not isinstance(seconds, bool)
                and isfinite(seconds)
                and seconds >= 0
            )
        except OverflowError:
            valid = False
        if not valid:
            return self._finish(
                start,
                previous,
                "Wait time must be a finite, non-negative number of seconds.",
                ErrorCode.INVALID_ARGUMENT,
            )

        budget, timeout = self._budget(start)
        requested = ceil(nextafter(min(seconds / self._env.timestep, budget + 1), -inf))
        try:
            for _ in range(min(budget, requested)):
                self._env.step()
        except SimulationError as exc:
            return self._finish(start, previous, str(exc), ErrorCode.SIMULATION_ERROR)
        if requested > budget:
            return self._finish(start, previous, "The deadline expired during the wait.", timeout)
        return self._finish(start, previous, "Wait completed.")
