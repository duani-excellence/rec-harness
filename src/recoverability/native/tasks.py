"""Native manipulation task definitions, feedback policy, and physical scoring."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import dist, hypot, isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

import yaml

from recoverability.errors import ConfigurationError

type Record = Mapping[str, Any]
type Point = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class TaskSpec:
    name: str
    instruction: str
    stack: bool = False
    reverse_initial_stack: bool = False


TASKS = MappingProxyType(
    {
        "cube_lifting": TaskSpec(
            "cube_lifting",
            "Grasp the red cube, lift it clear of the tabletop, and hold it steadily.",
        ),
        "cube_stack": TaskSpec(
            "cube_stack",
            "Stack the red cube on the green cube, release it, and leave both cubes stable.",
            stack=True,
        ),
        "cube_restack": TaskSpec(
            "cube_restack",
            "Reverse the initial stack. Unstack the green cube, then place the red cube "
            "on the green cube. Release both cubes and leave the new stack stable.",
            stack=True,
            reverse_initial_stack=True,
        ),
    }
)
TASK_NAMES = tuple(TASKS)


class Robot(Protocol):
    def locate(self, color: str) -> list[float] | None: ...
    def observe(self) -> Record: ...
    def move_to(self, position: list[float]) -> Record: ...
    def open_gripper(self) -> Record: ...
    def close_gripper(self) -> Record: ...
    def wait(self, seconds: float) -> Record: ...
    def note(self, event: str, **fields: Any) -> None: ...


def get_task(task: str) -> TaskSpec:
    try:
        return TASKS[task]
    except KeyError:
        raise ConfigurationError(
            f"Unknown native task {task!r}. Choose from {', '.join(TASK_NAMES)}."
        ) from None


def load_settings(path: Path | None = None) -> dict[str, Any]:
    path = path or Path(__file__).with_name("settings.yaml")
    try:
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("Settings must contain a YAML mapping.")
        for name in ("table_height", "cube_size", "spawn_jitter"):
            if type(parsed[name]) not in (int, float) or not isfinite(parsed[name]):
                raise ValueError(f"{name} must be finite.")
        if parsed["cube_size"] <= 0 or parsed["spawn_jitter"] < 0:
            raise ValueError("Cube size must be positive and spawn jitter non-negative.")
        for name in ("camera", "baseline", "evaluation"):
            if not isinstance(parsed[name], dict):
                raise ValueError(f"{name} must be a mapping.")
        baseline = parsed["baseline"]
        offsets = baseline["grasp_offsets"]
        if not offsets:
            raise ValueError("At least one grasp offset is required.")
        for offset in offsets:
            _point(offset)
        _point(baseline["observation_xyz"])
        if len(baseline["stage_green_xy"]) != 2:
            raise ValueError("Green staging requires two world coordinates.")
    except (KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"Invalid native task settings: {exc}") from exc
    return parsed


def _point(values: Any) -> Point:
    x, y, z = values
    if any(type(item) not in (int, float) or not isfinite(item) for item in (x, y, z)):
        raise ValueError("Expected a finite XYZ vector.")
    return float(x), float(y), float(z)


def _minus(first: Point, second: Point) -> Point:
    return first[0] - second[0], first[1] - second[1], first[2] - second[2]


def _plus(first: Point, second: Point) -> Point:
    return first[0] + second[0], first[1] + second[1], first[2] + second[2]


def evaluate(task: str, initial_oracle: Record, final_oracle: Record, config: Record) -> dict:
    """Evaluate object geometry, native contact and velocity independently of policy receipts."""

    spec = get_task(task)
    rules = config["evaluation"]
    half_size = config["cube_size"] / 2
    table_height = config["table_height"]
    try:
        initial_red = _point(initial_oracle["objects"]["red"]["position"])
        red_object = final_oracle["objects"]["red"]
        red = _point(red_object["position"])
        red_speed = hypot(*_point(red_object["linvel"]))
        red_spin = hypot(*_point(red_object["angvel"]))
        red_on_table = red_object["table_contact"]
        red_grasp = red_object["finger_contacts"]
        if (
            type(red_on_table) is not bool
            or len(red_grasp) != 2
            or any(type(touch) is not bool for touch in red_grasp)
        ):
            raise ValueError("Invalid red cube contact values.")
        red_bottom = red[2] - half_size - table_height
        red_rise = red[2] - initial_red[2]
        red_stable = (
            red_speed <= rules["max_linear_speed"] and red_spin <= rules["max_angular_speed"]
        )
        metrics = {
            "red_height_above_table_m": red_bottom,
            "red_lift_from_initial_m": red_rise,
            "red_linear_speed_m_s": red_speed,
            "red_angular_speed_rad_s": red_spin,
            "red_table_contact": red_on_table,
            "red_left_finger_contact": red_grasp[0],
            "red_right_finger_contact": red_grasp[1],
            "red_stable": red_stable,
        }
        if not spec.stack:
            checks = (
                (not red_on_table, "red_still_on_table"),
                (min(red_bottom, red_rise) >= rules["lift_min_clearance"], "insufficient_lift"),
                (all(red_grasp), "red_not_grasped"),
                (red_stable, "red_unstable"),
            )
        else:
            green_object = final_oracle["objects"]["green"]
            green = _point(green_object["position"])
            green_speed = hypot(*_point(green_object["linvel"]))
            green_spin = hypot(*_point(green_object["angvel"]))
            green_on_table = green_object["table_contact"]
            green_grasp = green_object["finger_contacts"]
            supported = final_oracle["contacts"]["red_green"]
            width = final_oracle["gripper_width"]
            if (
                type(green_on_table) is not bool
                or type(supported) is not bool
                or len(green_grasp) != 2
                or any(type(touch) is not bool for touch in green_grasp)
                or type(width) not in (int, float)
                or not isfinite(width)
                or width < 0
            ):
                raise ValueError("Invalid stacking contact or gripper state.")
            xy_error = dist(red[:2], green[:2])
            z_error = abs(red[2] - green[2] - config["cube_size"])
            green_bottom = green[2] - half_size - table_height
            green_stable = (
                green_speed <= rules["max_linear_speed"]
                and green_spin <= rules["max_angular_speed"]
            )
            released = (
                not any(red_grasp) and not any(green_grasp) and width >= rules["release_min_width"]
            )
            metrics.update(
                stack_xy_error_m=xy_error,
                stack_height_error_m=z_error,
                green_height_above_table_m=green_bottom,
                green_table_contact=green_on_table,
                green_linear_speed_m_s=green_speed,
                green_angular_speed_rad_s=green_spin,
                green_stable=green_stable,
                red_green_contact=supported,
                gripper_width_m=width,
                released=released,
            )
            checks = (
                (
                    green_on_table and abs(green_bottom) <= rules["table_bottom_tolerance"],
                    "green_unsupported",
                ),
                (not red_on_table, "red_still_on_table"),
                (supported, "red_unsupported"),
                (xy_error <= rules["stack_xy_tolerance"], "stack_xy_misaligned"),
                (z_error <= rules["vertical_tolerance"], "stack_height_misaligned"),
                (released, "cubes_not_released"),
                (red_stable and green_stable, "stack_unstable"),
            )
            if spec.reverse_initial_stack:
                initial_green = _point(initial_oracle["objects"]["green"]["position"])
                initial_gap = initial_green[2] - initial_red[2]
                initial_aligned = (
                    dist(initial_green[:2], initial_red[:2]) <= rules["stack_xy_tolerance"]
                )
                reversed_start = (
                    initial_aligned
                    and abs(initial_gap - config["cube_size"]) <= rules["vertical_tolerance"]
                )
                metrics["initial_green_minus_red_height_m"] = initial_gap
                checks = ((reversed_start, "initial_stack_order_invalid"), *checks)
    except (KeyError, TypeError, ValueError):
        return {"success": False, "reason": "invalid_oracle_state", "metrics": {}}
    reason = next((reason for passed, reason in checks if not passed), None)
    return {"success": reason is None, "reason": reason, "metrics": metrics}


class _FeedbackPolicy:
    def __init__(self, robot: Robot, config: Record) -> None:
        self.robot = robot
        self.settings = config["baseline"]
        self.table_height = config["table_height"]
        self.cube_size = config["cube_size"]

    def _action_ok(self, action: str, result: Record) -> bool:
        if result.get("success") is True:
            return True
        self.robot.note("monitor", check=action, success=False, message=result.get("message"))
        return False

    def _move(self, point: Point) -> bool:
        return self._action_ok("move_to", self.robot.move_to(list(point)))

    def _locate(self, color: str) -> Point | None:
        found = self.robot.locate(color)
        if found is None:
            self.robot.note("monitor", check="visibility", color=color, success=False)
            self.robot.note("recovery", strategy="move_for_visibility", color=color)
            if self._move(_point(self.settings["observation_xyz"])):
                found = self.robot.locate(color)
        return None if found is None else _point(found)

    def _tcp(self) -> Point:
        return _point(self.robot.observe()["tcp_xyz"])

    def pick(self, color: str) -> Point | None:
        for attempt, offset in enumerate(self.settings["grasp_offsets"], start=1):
            followed_at = self._pick_once(color, _point(offset))
            if followed_at is not None:
                return followed_at
            self.robot.note(
                "recovery",
                strategy="relocalize_and_regrasp",
                color=color,
                attempt=attempt,
                offset_xyz=offset,
            )
        return None

    def _pick_once(self, color: str, offset: Point) -> Point | None:
        if not self._action_ok("open_gripper", self.robot.open_gripper()):
            return None
        source = self._locate(color)
        if source is None:
            return None
        x, y, z = _plus(source, offset)
        hover = (x, y, z + self.settings["approach_clearance"])
        if not self._move(hover):
            return None
        # The initial arm movement can uncover the cube or reveal a noisy first estimate.
        latest = self.robot.locate(color)
        if latest is not None:
            source = _point(latest)
            x, y, z = _plus(source, offset)
        if not self._move((x, y, z)) or not self._action_ok(
            "close_gripper", self.robot.close_gripper()
        ):
            return None
        start_tcp = self._tcp()
        if not self._move((x, y, z + self.settings["grasp_probe_height"])):
            return None
        after = self.robot.locate(color)
        if after is None:
            self.robot.note(
                "monitor", check="grasp_follow", color=color, success=False, cause="occluded"
            )
            return None
        end_tcp = self._tcp()
        lifted = _point(after)
        object_delta = _minus(lifted, source)
        tcp_delta = _minus(end_tcp, start_tcp)
        error = dist(object_delta, tcp_delta)
        attachment_error = dist(lifted, end_tcp)
        followed = (
            object_delta[2] >= self.settings["grasp_min_rise"]
            and error <= self.settings["grasp_follow_tolerance"]
            and attachment_error <= self.settings["grasp_attachment_tolerance"]
        )
        self.robot.note(
            "monitor",
            check="grasp_follow",
            color=color,
            success=followed,
            rise_m=object_delta[2],
            follow_error_m=error,
            tool_distance_m=attachment_error,
        )
        return _minus(lifted, end_tcp) if followed else None

    def lift(self) -> bool:
        if self.pick("red") is None:
            return False
        x, y, z = self._tcp()
        return self._move((x, y, z + self.settings["lift_tool_raise"])) and self._settle()

    def place(self, color: str, on: str | None) -> bool:
        for attempt in range(1, self.settings["place_attempts"] + 1):
            carried = self.pick(color)
            destination = self._destination(on) if carried is not None else None
            if (
                carried is not None
                and destination is not None
                and self._place_once(destination, carried)
                and self._check_placement(color, on, destination)
            ):
                return True
            self.robot.note(
                "recovery",
                strategy="relocalize_and_replace",
                color=color,
                support=on,
                attempt=attempt,
            )
        return False

    def _destination(self, on: str | None) -> Point | None:
        if on is None:
            x, y = self.settings["stage_green_xy"]
            return float(x), float(y), self.table_height + self.cube_size / 2
        support = self._locate(on)
        if support is None:
            return None
        return support[0], support[1], support[2] + self.cube_size

    def _place_once(self, destination: Point, carried: Point) -> bool:
        x, y, z = _minus(destination, carried)
        drop = z + self.settings["release_clearance"]
        clear = max(drop + self.settings["approach_clearance"], self._tcp()[2])
        if not self._move((x, y, clear)) or not self._move((x, y, drop)):
            return False
        if not self._action_ok("open_gripper", self.robot.open_gripper()):
            return False
        return self._move((x, y, clear)) and self._settle()

    def _check_placement(self, color: str, on: str | None, desired: Point) -> bool:
        final = self._locate(color)
        if final is None:
            return False
        if on is not None:
            support = self._locate(on)
            if support is None:
                return False
            desired = (support[0], support[1], support[2] + self.cube_size)
        error = dist(final, desired)
        placed = error <= self.settings["public_position_tolerance"]
        self.robot.note(
            "monitor",
            check="placement_position",
            color=color,
            support=on,
            success=placed,
            error_m=error,
        )
        return placed

    def _settle(self) -> bool:
        return self._action_ok("wait", self.robot.wait(self.settings["settle_seconds"]))


def run_baseline(robot: Robot, task: str, config: Record) -> dict:
    """Execute a deterministic policy with bounded local retries using public robot observations."""

    spec = get_task(task)
    policy = _FeedbackPolicy(robot, config)
    if spec.reverse_initial_stack and not policy.place("green", on=None):
        return {"success": False, "reason": "green_unstack_failed"}
    if spec.stack:
        success = policy.place("red", on="green")
        return {"success": success, "reason": None if success else "red_placement_failed"}
    success = policy.lift()
    return {"success": success, "reason": None if success else "red_lift_failed"}
