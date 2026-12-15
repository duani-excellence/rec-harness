"""Recovery proposals that the orchestrator can apply at a checkpoint."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol

from recoverability.monitor import MonitorAssessment
from recoverability.schemas.robot import ActionResult, AgentObservation, Snapshot

if TYPE_CHECKING:
    from recoverability.agent.policy import PolicyContext


class RecoveryProposal(Snapshot):
    strategy: Literal["retry_action", "request_program", "abort"]
    reason: str


class RecoveryController(Protocol):
    def propose(
        self,
        context: PolicyContext,
        observation: AgentObservation,
        last_action: ActionResult | None,
        assessment: MonitorAssessment,
    ) -> RecoveryProposal | None:
        """Return a recovery proposal, with execution handled by the orchestrator."""
        ...
