"""The contract for a registered task."""

from typing import Protocol

from recoverability.agent.policy import Policy, PolicyContext
from recoverability.environment.config import EnvironmentConfig
from recoverability.environment.mujoco_env import MujocoEnvironment
from recoverability.evaluation.base import Evaluator
from recoverability.schemas.robot import Vec3


class Task(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def timeout_seconds(self) -> float: ...

    @property
    def motion_tolerance(self) -> float: ...

    @property
    def viewer_target(self) -> Vec3 | None: ...

    def build_environment(self, config: EnvironmentConfig) -> MujocoEnvironment: ...

    def policy_context(self) -> PolicyContext: ...

    def baseline(self) -> Policy: ...

    def evaluator(self) -> Evaluator: ...
