"""Reach Target and its deterministic baseline."""

from dataclasses import dataclass

from pydantic import Field, JsonValue

from recoverability.agent.policy import PolicyContext
from recoverability.environment.config import EnvironmentConfig, Settings
from recoverability.environment.mujoco_env import MujocoEnvironment
from recoverability.environment.robot import Robot
from recoverability.evaluation.reach import ReachEvaluator
from recoverability.schemas.robot import Vec3


class ReachConfig(Settings):
    target: Vec3
    position_tolerance_m: float = Field(gt=0)
    timeout_seconds: float = Field(gt=0)


@dataclass(frozen=True, slots=True)
class ReachBaseline:
    target: Vec3
    name: str = "deterministic_reach"

    def run(self, robot: Robot, context: PolicyContext) -> None:
        robot.move_to(self.target)


@dataclass(frozen=True, slots=True)
class ReachTarget:
    config: ReachConfig
    name: str = "reach_target"

    @classmethod
    def from_parameters(cls, parameters: dict[str, JsonValue]) -> "ReachTarget":
        return cls(ReachConfig.model_validate(parameters))

    @property
    def timeout_seconds(self) -> float:
        return self.config.timeout_seconds

    @property
    def motion_tolerance(self) -> float:
        return self.config.position_tolerance_m

    @property
    def viewer_target(self) -> Vec3:
        return self.config.target

    def build_environment(self, config: EnvironmentConfig) -> MujocoEnvironment:
        return MujocoEnvironment(config)

    def policy_context(self) -> PolicyContext:
        return PolicyContext(task_name=self.name, goal={"target": list(self.config.target)})

    def baseline(self) -> ReachBaseline:
        return ReachBaseline(self.config.target)

    def evaluator(self) -> ReachEvaluator:
        return ReachEvaluator(self.config.target, self.config.position_tolerance_m)
