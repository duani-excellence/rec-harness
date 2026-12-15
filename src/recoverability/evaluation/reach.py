"""Reach succeeds when the true TCP is within tolerance of the target."""

from dataclasses import dataclass
from math import dist

from recoverability.evaluation.base import EvaluationResult
from recoverability.schemas.robot import OracleState, Vec3


@dataclass(frozen=True, slots=True)
class ReachEvaluator:
    target: Vec3
    tolerance: float

    def evaluate(self, state: OracleState) -> EvaluationResult:
        error = dist(state.end_effector.position, self.target)
        return EvaluationResult(
            success=error <= self.tolerance,
            metrics={"position_error_m": error, "position_tolerance_m": self.tolerance},
        )
