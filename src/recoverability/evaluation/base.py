"""An evaluator consumes an Oracle snapshot after the policy returns."""

from typing import Protocol

from recoverability.schemas.robot import OracleState, Snapshot


class EvaluationResult(Snapshot):
    success: bool
    metrics: dict[str, float]


class Evaluator(Protocol):
    def evaluate(self, state: OracleState) -> EvaluationResult: ...
