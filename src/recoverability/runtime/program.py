"""Validation and execution contracts for generated policy programs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from recoverability.errors import HarnessError
from recoverability.schemas.program import ProgramSource, ValidatedProgram

if TYPE_CHECKING:
    from recoverability.agent.policy import PolicyContext
    from recoverability.environment.robot import Robot


class ProgramValidationError(HarnessError):
    """A program failed validation before execution."""


class ProgramExecutionError(HarnessError):
    """A program failed within its runtime execution boundary."""


class ProgramValidator(Protocol):
    def validate(self, program: ProgramSource) -> ValidatedProgram:
        """Check the program and return its validated artifact or raise ProgramValidationError."""
        ...


class ProgramRunner(Protocol):
    def run(self, program: ValidatedProgram, robot: Robot, context: PolicyContext) -> None:
        """Execute within an isolated, bounded runtime using the public robot interface."""
        ...
