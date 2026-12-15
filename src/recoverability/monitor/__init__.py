"""Runtime monitor contracts for public robot checkpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol

from recoverability.schemas.robot import ActionResult, AgentObservation, Snapshot

if TYPE_CHECKING:
    from recoverability.agent.policy import PolicyContext


class MonitorAssessment(Snapshot):
    decision: Literal["continue", "request_recovery", "abort"]
    reason: str


class RuntimeMonitor(Protocol):
    def assess(
        self,
        context: PolicyContext,
        observation: AgentObservation,
        last_action: ActionResult | None,
    ) -> MonitorAssessment:
        """Assess the current public observation and latest recorded action, if any."""
        ...
