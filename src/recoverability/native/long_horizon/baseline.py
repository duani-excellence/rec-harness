"""Deterministic long-horizon policies over the public Robot API."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import dist
from typing import Any, Protocol

type Point = tuple[float, float, float]
type Record = dict[str, Any]


class Robot(Protocol):
    def observe(self) -> Record: ...

    def move_to(self, xyz: list[float]) -> Record: ...

    def open_gripper(self) -> Record: ...

    def close_gripper(self) -> Record: ...

    def wait(self, seconds: float) -> Record: ...

    def phase(self, name: str, **fields: Any) -> None: ...


@dataclass(frozen=True, slots=True)
class Transfer:
    track_id: str
    color: str
    stage: str
    index: int

    def fields(self) -> Record:
        return dict(track_id=self.track_id, color=self.color, stage=self.stage, index=self.index)


class PolicyBlocked(Exception):
    def __init__(self, reason: str, **details: Any):
        super().__init__(reason)
        self.reason = reason
        self.details = details


def _point(values: Sequence[float]) -> Point:
    x, y, z = values
    return float(x), float(y), float(z)


def _tracks(observation: Record, **attributes: Any) -> list[Record]:
    return [
        item
        for item in observation["objects"]
        if item["visibility"] == "VISIBLE"
        and item["position"] is not None
        and all(item[key] == value for key, value in attributes.items())
    ]


class _Baseline:
    def __init__(self, robot: Robot, goal: Record):
        self.robot = robot
        self.goal = goal
        self.side = goal["cube_size"]
        self.table_z = goal["table_height"] + self.side / 2
        self.safe_z = goal["table"]["safe_transfer_height"]
        self.settings = goal.get("baseline", {})
        self.operations = 0
        self.stage = "initial_observation"
        self.active: Transfer | None = None

    def _phase(self, label: str, **detail: Any) -> None:
        fields = self.active.fields() if self.active else {"stage": self.stage}
        self.robot.phase(label, **fields, **detail)

    def _check(self, receipt: Record, step: str) -> Record:
        if receipt["success"] is not True:
            raise PolicyBlocked(
                "action_failed",
                step=step,
                error_code=receipt["error_code"],
                message=receipt["message"],
            )
        return receipt["observation"]

    def _move(self, target: Point, step: str) -> Record:
        return self._check(self.robot.move_to(list(target)), step)

    def _safe_at(self, xyz: Point, step: str) -> Record:
        return self._move((xyz[0], xyz[1], self.safe_z), step)

    def _read(self, home_if_empty: bool = False, **attributes: Any) -> Record:
        observation = self.robot.observe()
        found = _tracks(observation, **attributes)
        if not found and home_if_empty:
            view = _point(self.settings.get("observation_xyz", [0.40, 0.0, self.safe_z]))
            observation = self._move(view, "observation_posture")
            found = _tracks(observation, **attributes)
        if len(found) != 1:
            raise PolicyBlocked(
                "object_not_uniquely_visible", **attributes, visible_matches=len(found)
            )
        return found[0]

    def _released(self, observation: Record) -> bool:
        return observation["gripper_width"] >= self.side * 1.38

    def _grasp(self, source: Point, track_id: str, offset: Point) -> None:
        grasp = _point(
            [coordinate + delta for coordinate, delta in zip(source, offset, strict=True)]
        )
        self._move((grasp[0], grasp[1], grasp[2] + self.side * 2), "pregrasp_hover")
        close_target = self._move(grasp, "grasp_descent")
        grasped = self._check(self.robot.close_gripper(), "close_gripper")
        lifted = self._move((grasp[0], grasp[1], grasp[2] + self.side * 1.35), "lift_probe")
        estimated = _tracks(lifted, track_id=track_id)
        width = grasped["gripper_width"]
        carried = bool(self.side * 0.55 <= width <= self.side * 1.55)
        if not estimated:
            if carried:
                return  # Placement still requires same-ID visual verification.
        else:
            position = _point(estimated[0]["position"])
            tcp = _point(lifted["tcp_xyz"])
            start_tcp = _point(close_target["tcp_xyz"])
            displacement = tuple(end - start for end, start in zip(tcp, start_tcp, strict=True))
            expected = _point([p + d for p, d in zip(source, displacement, strict=True)])
            if (
                carried
                and position[2] - source[2] >= self.side * 0.55
                and dist(position, expected) <= self.side * 0.75
                and dist(position, tcp) <= self.side * 0.95
            ):
                return
        raise PolicyBlocked(
            "grasp_not_confirmed", step="lift_probe", track_id=track_id, gripper_width_m=width
        )

    def _pick(self, track_id: str) -> None:
        self._check(self.robot.open_gripper(), "pregrasp_open")
        observation = self.robot.observe()
        self._safe_at(_point(observation["tcp_xyz"]), "source_vertical_clearance")
        source = _point(self._read(True, track_id=track_id)["position"])
        self._safe_at(source, "source_horizontal_transit")
        seen = _tracks(self.robot.observe(), track_id=track_id)
        if seen:
            source = _point(seen[0]["position"])
        offsets = self.settings.get(
            "grasp_offsets", [[0, 0, 0], [0.005, 0, -0.003], [-0.005, 0, -0.003]]
        )
        for index, offset in enumerate(offsets):
            if index:
                self._check(self.robot.open_gripper(), "regrasp_open")
                self._safe_at(source, "regrasp_retreat")
                source = _point(self._read(True, track_id=track_id)["position"])
                self._safe_at(source, "regrasp_horizontal_transit")
                self._phase("regrasp", attempt=index + 1)
            try:
                self._grasp(source, track_id, _point(offset))
            except PolicyBlocked as exc:
                if exc.reason != "grasp_not_confirmed" or index + 1 == len(offsets):
                    raise
                continue
            tcp = _point(self.robot.observe()["tcp_xyz"])
            self._safe_at(tcp, "loaded_vertical_clearance")
            return
        raise PolicyBlocked("grasp_not_confirmed", track_id=track_id)

    def _place(self, destination: Point) -> Record:
        x, y, z = destination
        release = float(
            self.settings.get(
                "release_clearance", 0.008 if self.stage == "tower_transfer" else 0.005
            )
        )
        tool = (x, y, z + release)
        self._safe_at(tool, "destination_horizontal_transit")
        self._move(tool, "placement_descent")
        self._check(self.robot.open_gripper(), "release_gripper")
        self._safe_at(tool, "destination_vertical_retreat")
        return self._check(self.robot.wait(self.settings.get("settle_seconds", 0.55)), "settle")

    def _move_object(
        self,
        item: Record,
        destination: Point,
        stage: str,
        *,
        verify: float | None = None,
    ) -> None:
        self.stage = stage
        self.active = Transfer(item["track_id"], item["color"], stage, self.operations + 1)
        self._phase("pick", destination=list(destination))
        self._pick(item["track_id"])
        observation = self._place(destination)
        if not self._released(observation):
            raise PolicyBlocked(
                "release_not_confirmed",
                step="verify_placement",
                gripper_width_m=observation["gripper_width"],
            )
        final = _point(self._read(True, track_id=item["track_id"])["position"])
        tolerance = self.side * 0.56 if verify is None else verify
        error = dist(final, destination)
        if error > tolerance:
            raise PolicyBlocked(
                "placement_not_confirmed",
                step="verify_placement",
                target=list(destination),
                observed=list(final),
                error_m=error,
            )
        self.operations += 1
        self._phase("placed", destination=list(destination), observed=list(final), error_m=error)
        self.active = None

    def sorting(self) -> None:
        observation = self.robot.observe()
        for color, zone in self.goal["bins"].items():
            items = sorted(_tracks(observation, color=color), key=lambda item: item["track_id"])
            slots = sorted(zone["slots"], reverse=True)
            if len(items) != len(slots):
                raise PolicyBlocked(
                    "wrong_visible_instance_count",
                    color=color,
                    visible_matches=len(items),
                    expected=len(slots),
                )
            for item, (x, y) in zip(items, slots, strict=True):
                self._move_object(item, (x, y, self.table_z), "sorting_transfer")

    def build_stacks(self, by_color: Mapping[str, str] | None, stage: str) -> None:
        self.stage = stage
        for stack in self.goal["stacks"].values():
            axis = stack["xy"]
            lower = None
            for level, color in enumerate(stack["bottom_to_top"]):
                if by_color is None:
                    item = self._read(True, color=color)
                else:
                    item = self._read(True, track_id=by_color[color])
                z = self.table_z + level * self.side
                target = (axis[0], axis[1], z)
                if lower is not None:
                    support = _point(self._read(True, track_id=lower)["position"])
                    if dist(support, (axis[0], axis[1], z - self.side)) > self.side * 0.54:
                        raise PolicyBlocked(
                            "support_not_at_expected_layer",
                            color=color,
                            support_track_id=lower,
                            observed=list(support),
                        )
                    target = (axis[0], axis[1], support[2] + self.side)
                self._move_object(item, target, stage)
                lower = item["track_id"]

    def _buffered(self, observation: Record, by_color: Mapping[str, str]) -> None:
        if not self._released(observation):
            raise PolicyBlocked("gripper_not_released_at_barrier")
        for color, zone in self.goal["buffers"].items():
            seen = _tracks(observation, track_id=by_color[color])
            if len(seen) != 1:
                raise PolicyBlocked("buffered_object_not_visible", color=color)
            position = _point(seen[0]["position"])
            x, y = zone["slots"][0]
            if dist(position, (x, y, self.table_z)) > self.side * 0.43:
                raise PolicyBlocked(
                    "buffered_object_outside_slot", color=color, observed=list(position)
                )

    def rearrangement(self) -> None:
        self.stage = "buffer_transfer"
        by_color: dict[str, str] = {}
        for stack in self.goal["stacks"].values():
            axis = stack["xy"]
            for level in reversed(range(len(stack["bottom_to_top"]))):
                expected = (axis[0], axis[1], self.table_z + level * self.side)
                candidates = [
                    item
                    for item in _tracks(self.robot.observe())
                    if item["color"] not in by_color
                    and dist(item["position"], expected) <= self.side * 0.65
                ]
                if len(candidates) != 1:
                    raise PolicyBlocked(
                        "top_cube_not_uniquely_visible",
                        predicted=list(expected),
                        visible_matches=len(candidates),
                    )
                item = candidates[0]
                color = item["color"]
                by_color[color] = item["track_id"]
                x, y = self.goal["buffers"][color]["slots"][0]
                self._move_object(
                    item, (x, y, self.table_z), "buffer_transfer", verify=self.side * 0.43
                )
        self.stage = "buffer_barrier"
        self._phase("buffer_barrier", buffered_count=len(by_color))
        self._buffered(self.robot.observe(), by_color)
        stable = self._check(self.robot.wait(0.45), "buffer_dwell")
        self._buffered(stable, by_color)
        self._phase("buffers_confirmed", buffered_count=len(by_color))
        self.build_stacks(by_color, "final_transfer")


def run_baseline(robot: Robot, task: str, goal: Record) -> Record:
    """Run the deterministic policy. The recorded Oracle verdict is authoritative."""
    policy = _Baseline(robot, goal)
    try:
        if task == "multi_object_sorting":
            policy.sorting()
        elif task == "ordered_tower":
            policy.build_stacks(None, "tower_transfer")
        elif task == "multi_object_rearrangement":
            policy.rearrangement()
        else:
            raise ValueError(f"Unsupported long-horizon baseline: {task!r}")
    except PolicyBlocked as exc:
        fields = {"reason": exc.reason, "detail": exc.details}
        policy._phase("failed", **fields)
        return dict(
            success=False, completed_operations=policy.operations, stage=policy.stage, **fields
        )
    policy.stage = "final_validation"
    policy._phase("policy_completed", completed_operations=policy.operations)
    return dict(success=True, reason=None, completed_operations=policy.operations)
