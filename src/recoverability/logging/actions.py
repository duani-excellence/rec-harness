"""Attach evidence to a robot without expanding its public interface."""

from collections.abc import Callable, Sequence
from math import isfinite

from pydantic import JsonValue

from recoverability.environment.robot import Robot
from recoverability.schemas.episode import ActionRecord
from recoverability.schemas.robot import ActionResult, OracleState


def record_actions(
    robot: Robot,
    read_state: Callable[[], OracleState],
    records: list[ActionRecord],
) -> Robot:
    def record(
        name: str, arguments: dict[str, JsonValue], action: Callable[[], ActionResult]
    ) -> ActionResult:
        before = read_state()
        result = action()
        records.append(
            ActionRecord(
                action_id=result.action_id,
                action_name=name,
                arguments=arguments,
                pre_state=before,
                post_state=read_state(),
                result=result,
                duration=result.duration,
            )
        )
        return result

    class PublicRobot:
        __slots__ = ()

        def observe(self) -> ActionResult:
            return record("observe", {}, robot.observe)

        def move_to(
            self, position: Sequence[float], orientation: Sequence[float] | None = None
        ) -> ActionResult:
            return record(
                "move_to",
                {"position": _json_argument(position), "orientation": _json_argument(orientation)},
                lambda: robot.move_to(position, orientation),
            )

        def wait(self, seconds: float) -> ActionResult:
            return record("wait", {"seconds": _json_argument(seconds)}, lambda: robot.wait(seconds))

    return PublicRobot()


def _json_argument(value: object) -> JsonValue:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if isfinite(value) else repr(value)
    if isinstance(value, Sequence):
        return [_json_argument(item) for item in value]
    if hasattr(value, "tolist"):
        return _json_argument(value.tolist())
    return repr(value)
