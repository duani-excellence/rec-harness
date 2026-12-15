"""Evidence collected at each public action and at episode completion."""

from uuid import UUID

from pydantic import Field, JsonValue, model_validator

from recoverability.errors import ErrorCode
from recoverability.evaluation.base import EvaluationResult
from recoverability.schemas.robot import ActionResult, OracleState, Snapshot


class ActionRecord(Snapshot):
    action_id: str
    action_name: str
    arguments: dict[str, JsonValue]
    pre_state: OracleState
    post_state: OracleState
    result: ActionResult
    duration: float = Field(ge=0)

    @model_validator(mode="after")
    def check_result(self) -> "ActionRecord":
        if self.result.action_id != self.action_id or self.result.duration != self.duration:
            raise ValueError("Action ID and duration must match the result.")
        return self


class EpisodeRecord(Snapshot):
    episode_id: UUID
    task_name: str
    seed: int
    initial_state: OracleState
    policy: str
    parameters: dict[str, JsonValue]
    action_trace: tuple[ActionRecord, ...]
    state_trace: tuple[OracleState, ...]
    success: bool
    failure_reason: ErrorCode | None
    failure_message: str | None
    execution_time: float = Field(ge=0)
    simulation_time: float = Field(ge=0)
    evaluation: EvaluationResult

    @model_validator(mode="after")
    def check_evidence(self) -> "EpisodeRecord":
        if len(self.state_trace) != len(self.action_trace) + 1:
            raise ValueError("State trace must contain the initial state and every action result.")
        if self.state_trace[0] != self.initial_state:
            raise ValueError("First trace state must match the initial state.")
        for before, action, after in zip(
            self.state_trace[:-1], self.action_trace, self.state_trace[1:], strict=True
        ):
            if before != action.pre_state or after != action.post_state:
                raise ValueError("Action states must match their adjacent trace states.")
        if self.success != (self.failure_reason is None):
            raise ValueError("Episode success and failure reason disagree.")
        if self.success and not self.evaluation.success:
            raise ValueError("A successful episode requires a passing evaluation.")
        return self
