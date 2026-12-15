"""Inputs shared by trusted policies and future program runners."""

from typing import Protocol

from pydantic import JsonValue

from recoverability.environment.robot import Robot
from recoverability.schemas.robot import Snapshot


class PolicyContext(Snapshot):
    task_name: str
    goal: dict[str, JsonValue]


class Policy(Protocol):
    @property
    def name(self) -> str: ...

    def run(self, robot: Robot, context: PolicyContext) -> None: ...
