"""An isolated registry maps task names to parameter-aware constructors."""

from collections.abc import Callable

from pydantic import JsonValue, ValidationError

from recoverability.errors import ConfigurationError
from recoverability.tasks.base import Task
from recoverability.tasks.reach import ReachTarget

type TaskFactory = Callable[[dict[str, JsonValue]], Task]


class TaskRegistry:
    def __init__(self) -> None:
        self._factories: dict[str, TaskFactory] = {}

    def register(self, name: str, factory: TaskFactory) -> None:
        if name in self._factories:
            raise ConfigurationError(f"Task is already registered: {name}")
        self._factories[name] = factory

    def create(self, name: str, parameters: dict[str, JsonValue]) -> Task:
        try:
            factory = self._factories[name]
        except KeyError as exc:
            raise ConfigurationError(f"Unknown task: {name}") from exc
        try:
            return factory(parameters)
        except ValidationError as exc:
            raise ConfigurationError(f"Invalid parameters for task {name}: {exc}") from exc


def default_registry() -> TaskRegistry:
    registry = TaskRegistry()
    registry.register("reach_target", ReachTarget.from_parameters)
    return registry
