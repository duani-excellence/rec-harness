"""Program generation from public task context."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from recoverability.schemas.program import ProgramSource

if TYPE_CHECKING:
    from recoverability.agent.policy import PolicyContext


class ProgramGenerator(Protocol):
    def generate(self, context: PolicyContext) -> ProgramSource:
        """Build the prompt and return Python source with generation provenance."""
        ...
