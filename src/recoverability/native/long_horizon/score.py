"""Independent long-horizon evaluation over timestamped physical Oracle samples."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from math import dist, hypot, isfinite, sqrt
from typing import Any

from . import rearrangement, sorting, tower
from .specs import Config

_EPSILON = 1e-9


@dataclass(frozen=True, slots=True)
class ObjectState:
    color: str
    xyz: tuple[float, float, float]
    linear_speed: float
    angular_speed: float
    table_contact: bool
    fingers: tuple[bool, bool]

    @property
    def released(self) -> bool:
        return not any(self.fingers)


@dataclass(frozen=True, slots=True)
class Sample:
    time: float
    gripper_width: float
    objects: dict[str, ObjectState]
    supports: frozenset[tuple[str, str]]

    def support(self, label: str) -> bool:
        return self.objects[label].table_contact or any(
            upper == label for _, upper in self.supports
        )


def _number(value: Any) -> float:
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError("Oracle samples require finite numbers.")
    return float(value)


def _xyz(values: Sequence[float]) -> tuple[float, float, float]:
    x, y, z = values
    return _number(x), _number(y), _number(z)


def _object(raw: Config) -> ObjectState:
    left, right = raw["finger_contacts"]
    table = raw["table_contact"]
    if any(type(contact) is not bool for contact in (left, right, table)):
        raise ValueError("Oracle samples require explicit boolean physical contacts.")
    return ObjectState(
        color=raw["color"],
        xyz=_xyz(raw["position"]),
        linear_speed=hypot(*_xyz(raw["linvel"])),
        angular_speed=hypot(*_xyz(raw["angvel"])),
        table_contact=table,
        fingers=(left, right),
    )


def _samples(config: Config, history: Sequence[Config]) -> list[Sample]:
    result: list[Sample] = []
    expected = config["objects"]
    for raw in history:
        time = _number(raw["sim_time"])
        width = _number(raw["gripper_width"])
        if time < 0 or width < 0 or raw["objects"].keys() != expected.keys():
            raise ValueError("Oracle snapshot disagrees with the task layout.")
        objects = {label: _object(item) for label, item in raw["objects"].items()}
        if any(item.color != expected[label]["color"] for label, item in objects.items()):
            raise ValueError("Oracle object identity changed.")
        edges = set()
        for lower, upper in raw["contacts"]["supports"]:
            if lower not in (*objects, "table") or upper not in objects or lower == upper:
                raise ValueError("Malformed load-bearing support edge.")
            edges.add((lower, upper))
        sample = Sample(time, width, objects, frozenset(edges))
        if result and time <= result[-1].time:
            if sample == result[-1]:
                continue
            raise ValueError("Oracle history has conflicting or reversed timestamps.")
        result.append(sample)
    if not result:
        raise ValueError("Oracle history is empty.")
    return result


@dataclass(slots=True)
class Window:
    start: float | None = None
    last: float | None = None
    count: int = 0

    def update(self, time: float, passed: bool, max_gap: float) -> None:
        if not passed:
            self.start = self.last = None
            self.count = 0
            return
        if self.last is None or time - self.last > max_gap + _EPSILON:
            self.start = time
            self.count = 0
        self.last = time
        self.count += 1

    @property
    def duration(self) -> float:
        if self.start is None or self.last is None:
            return 0.0
        return self.last - self.start

    def qualified(self, duration: float, minimum: int) -> bool:
        return self.count >= minimum and self.duration + _EPSILON >= duration

    def metrics(self) -> dict[str, float | int | None]:
        return {
            "stable_duration_s": self.duration,
            "stable_samples": self.count,
            "stable_start_sim_time": self.start,
            "stable_end_sim_time": self.last,
        }


def _quiet(obj: ObjectState, rules: Config) -> bool:
    return (
        obj.linear_speed <= rules["max_linear_speed_m_s"]
        and obj.angular_speed <= rules["max_angular_speed_rad_s"]
    )


def _in_table_zone(obj: ObjectState, zone: Config, cfg: Config) -> bool:
    center_x, center_y = zone["center"]
    half_x, half_y = zone["half_extents"]
    x, y, z = obj.xyz
    size = cfg["cube_size"]
    nominal_bottom_error = abs(z - size / 2 - cfg["table_height"])
    # A horizontal corner radius gives a conservative footprint for any upright yaw.
    radius = size / sqrt(2)
    return (
        obj.table_contact
        and nominal_bottom_error <= cfg["scoring"]["table_bottom_tolerance_m"]
        and abs(x - center_x) + radius <= half_x
        and abs(y - center_y) + radius <= half_y
    )


@dataclass(slots=True)
class Transfer:
    supported_z: float | None = None
    lifted_at: float | None = None
    last_lift_at: float | None = None
    placed_at: float | None = None
    pick_count: int = 0
    placement_count: int = 0
    repeat_after_placement_count: int = 0
    window: Window = field(default_factory=Window)

    def update(self, sample: Sample, label: str, destination: bool, rules: Config) -> None:
        obj = sample.objects[label]
        supported = sample.support(label)
        quiet = _quiet(obj, rules)
        if self.lifted_at is None:
            if supported and obj.released:
                self.supported_z = obj.xyz[2]
            if (
                self.supported_z is not None
                and all(obj.fingers)
                and not supported
                and obj.xyz[2] - self.supported_z >= rules["min_lift_m"]
            ):
                self.lifted_at = self.last_lift_at = sample.time
                self.pick_count += 1
                if self.placed_at is not None:
                    self.repeat_after_placement_count += 1
            return
        self.window.update(
            sample.time, destination and obj.released and quiet, rules["max_sample_gap_s"]
        )
        if self.window.qualified(rules["placement_duration_s"], rules["min_placement_samples"]):
            if self.placed_at is None:
                self.placed_at = sample.time
            self.placement_count += 1
            self.lifted_at = None
            self.supported_z = obj.xyz[2]
            self.window.update(sample.time, False, rules["max_sample_gap_s"])
        elif supported and obj.released and quiet and not destination:
            # A settled release onto the wrong support ends this attempted transfer.
            self.lifted_at = None
            self.supported_z = obj.xyz[2]

    def metrics(self) -> dict[str, float | int | None]:
        return {
            "physical_pick_count": self.pick_count,
            "physical_placement_count": self.placement_count,
            "repeat_after_placement_count": self.repeat_after_placement_count,
            "lift_confirmed_at_s": self.last_lift_at,
            "placement_confirmed_at_s": self.placed_at,
        }


def _stable_final(
    samples: Sequence[Sample], rules: Config, physically_final: Callable[[Sample], bool]
) -> Window:
    window = Window()
    for sample in samples:
        window.update(sample.time, physically_final(sample), rules["max_sample_gap_s"])
    return window


def _all_released(sample: Sample, rules: Config) -> bool:
    return sample.gripper_width >= rules["released_width_m"] and all(
        obj.released and _quiet(obj, rules) for obj in sample.objects.values()
    )


def _result(reason: str | None, metrics: dict, stage: str | None = None) -> dict:
    return {
        "success": reason is None,
        "reason": reason,
        "metrics": {**metrics, "failure_stage": stage},
    }


def _score_sorting(cfg: Config, samples: Sequence[Sample]) -> dict:
    rules = cfg["scoring"]
    goals = sorting.destinations(cfg)
    transfers = {label: Transfer() for label in goals}
    for sample in samples:
        for label, transfer in transfers.items():
            transfer.update(
                sample, label, _in_table_zone(sample.objects[label], goals[label], cfg), rules
            )

    def final_geometry(sample: Sample) -> bool:
        return all(
            _in_table_zone(sample.objects[label], zone, cfg) for label, zone in goals.items()
        )

    stable = _stable_final(
        samples, rules, lambda sample: _all_released(sample, rules) and final_geometry(sample)
    )
    last = samples[-1]
    correct = sum(_in_table_zone(last.objects[label], zone, cfg) for label, zone in goals.items())
    picked = sum(transfer.pick_count > 0 for transfer in transfers.values())
    placed = sum(transfer.placed_at is not None for transfer in transfers.values())
    repeats = sum(transfer.repeat_after_placement_count for transfer in transfers.values())
    reason = stage = None
    if repeats:
        reason, stage = "sorting_repeated_transport", "transport"
    elif placed != len(goals):
        reason, stage = "sorting_transfers_incomplete", "transport"
    elif correct != len(goals):
        reason, stage = "sorting_final_bins_incorrect", "final_validation"
    elif not stable.qualified(rules["stable_duration_s"], rules["min_stable_samples"]):
        reason, stage = "sorting_final_not_stably_released", "final_validation"
    return _result(
        reason,
        {
            "required_count": len(goals),
            "physical_pick_count": picked,
            "physical_placement_count": placed,
            "correct_region_count": correct,
            "repeat_after_placement_count": repeats,
            "subgoals_total": len(goals),
            "subgoals_completed": placed,
            "transport_count": sum(transfer.pick_count for transfer in transfers.values()),
            "transport_required": len(goals),
            "dependency_depth": 1,
            "transfers": {label: transfer.metrics() for label, transfer in transfers.items()},
            **stable.metrics(),
        },
        stage,
    )


def _stack_layers(sample: Sample, stacks: Config, cfg: Config) -> dict[str, bool]:
    rules = cfg["scoring"]
    size = cfg["cube_size"]
    table = cfg["table_height"]
    layers: dict[str, bool] = {}
    for stack in stacks.values():
        last = None
        axis = stack["xy"]
        for index, label in enumerate(stack["bottom_to_top"]):
            obj = sample.objects[label]
            z = obj.xyz[2]
            on_axis = dist(obj.xyz[:2], axis) <= rules["stack_axis_tolerance_m"]
            expected_z = table + (index + 0.5) * size
            incoming = {support for support, upper in sample.supports if upper == label}
            if last is None:
                supported = obj.table_contact and incoming <= {"table"}
                height_error = abs(z - expected_z)
                at_height = height_error <= rules["table_bottom_tolerance_m"]
            else:
                lower = sample.objects[last]
                supported = not obj.table_contact and incoming == {last}
                co_aligned = dist(obj.xyz[:2], lower.xyz[:2]) <= rules["stack_xy_tolerance_m"]
                vertical_gap_error = abs(z - lower.xyz[2] - size)
                at_height = (
                    co_aligned
                    and vertical_gap_error <= rules["stack_height_tolerance_m"]
                    and abs(z - expected_z) <= rules["stack_height_tolerance_m"]
                )
            layers[label] = on_axis and at_height and supported
            last = label
    return layers


def _score_tower(cfg: Config, samples: Sequence[Sample]) -> dict:
    rules = cfg["scoring"]
    stacks = tower.ordered_stacks(cfg)
    transfers = {label: Transfer() for label in cfg["objects"]}
    for sample in samples:
        layers = _stack_layers(sample, stacks, cfg)
        for label, transfer in transfers.items():
            transfer.update(sample, label, layers[label], rules)
    stable = _stable_final(
        samples,
        rules,
        lambda sample: (
            _all_released(sample, rules) and all(_stack_layers(sample, stacks, cfg).values())
        ),
    )
    final_layers = _stack_layers(samples[-1], stacks, cfg)
    expected = {
        (lower, upper)
        for stack in stacks.values()
        for lower, upper in pairwise(stack["bottom_to_top"])
    }
    placed = sum(transfer.placed_at is not None for transfer in transfers.values())
    transport_count = sum(transfer.pick_count for transfer in transfers.values())
    complete_layers = sum(final_layers.values())
    reason = stage = None
    if complete_layers != len(transfers):
        reason, stage = "tower_order_or_support_incorrect", "final_validation"
    elif not stable.qualified(rules["stable_duration_s"], rules["min_stable_samples"]):
        reason, stage = "tower_final_not_stably_released", "final_validation"
    elif placed != len(transfers):
        reason, stage = "tower_transfers_incomplete", "transport"
    elif transport_count != len(transfers):
        reason, stage = "tower_repeated_transport", "transport"
    return _result(
        reason,
        {
            "subgoals_total": len(transfers),
            "subgoals_completed": complete_layers,
            "transport_count": transport_count,
            "transport_required": len(transfers),
            "dependency_depth": max(len(stack["bottom_to_top"]) for stack in stacks.values()),
            "physical_placement_count": placed,
            "expected_support_edges": len(expected),
            "confirmed_support_edges": len(expected & samples[-1].supports),
            "final_layers": final_layers,
            "transfers": {label: transfer.metrics() for label, transfer in transfers.items()},
            **stable.metrics(),
        },
        stage,
    )


def _score_rearrangement(cfg: Config, samples: Sequence[Sample]) -> dict:
    rules = cfg["scoring"]
    buffers = rearrangement.buffer_destinations(cfg)
    stacks = tower.ordered_stacks(cfg)
    labels = cfg["objects"]
    buffer_transfers = {label: Transfer() for label in labels}
    final_transfers = {label: Transfer() for label in labels}
    early_transfers = {label: Transfer() for label in labels}
    buffer_window = Window()
    buffer_milestone = None

    starts_correct = all(_stack_layers(samples[0], cfg["initial_stacks"], cfg).values())
    for sample in samples:
        layers = _stack_layers(sample, stacks, cfg)
        if buffer_milestone is None:
            in_buffers = {
                label: _in_table_zone(sample.objects[label], zone, cfg)
                for label, zone in buffers.items()
            }
            for label in labels:
                buffer_transfers[label].update(sample, label, in_buffers[label], rules)
                early_transfers[label].update(sample, label, layers[label], rules)
            placed = all(transfer.placed_at is not None for transfer in buffer_transfers.values())
            fully_buffered = placed and all(in_buffers.values()) and _all_released(sample, rules)
            buffer_window.update(sample.time, fully_buffered, rules["max_sample_gap_s"])
            if not buffer_window.qualified(rules["stable_duration_s"], rules["min_stable_samples"]):
                continue
            buffer_milestone = sample.time
        for stack in stacks.values():
            complete_prefix = True
            for label in stack["bottom_to_top"]:
                transfer = final_transfers[label]
                transfer.update(sample, label, complete_prefix and layers[label], rules)
                complete_prefix = (
                    complete_prefix and layers[label] and transfer.placed_at is not None
                )

    stable = _stable_final(
        samples,
        rules,
        lambda sample: (
            _all_released(sample, rules) and all(_stack_layers(sample, stacks, cfg).values())
        ),
    )
    buffered_count = sum(transfer.placed_at is not None for transfer in buffer_transfers.values())
    final_count = sum(transfer.placed_at is not None for transfer in final_transfers.values())
    early_count = sum(transfer.placed_at is not None for transfer in early_transfers.values())
    fine_layers = sum(_stack_layers(samples[-1], stacks, cfg).values())
    reason = stage = None
    if not starts_correct:
        reason, stage = "rearrangement_initial_towers_incorrect", "initial_validation"
    elif early_count:
        reason, stage = "rearrangement_final_placement_before_buffers", "buffer_barrier"
    elif buffered_count != len(labels):
        reason, stage = "rearrangement_buffer_transfers_incomplete", "buffer_transfer"
    elif buffer_milestone is None:
        reason, stage = "rearrangement_all_buffers_not_stable_together", "buffer_barrier"
    elif final_count != len(labels):
        reason, stage = "rearrangement_final_transfers_incomplete", "final_transfer"
    elif fine_layers != len(labels):
        reason, stage = "rearrangement_final_order_or_support_incorrect", "final_validation"
    elif not stable.qualified(rules["stable_duration_s"], rules["min_stable_samples"]):
        reason, stage = "rearrangement_final_not_stably_released", "final_validation"
    return _result(
        reason,
        {
            "subgoals_total": 2 * len(labels),
            "subgoals_completed": buffered_count + final_count,
            "transport_count": sum(
                transfer.pick_count
                for phase in (buffer_transfers, final_transfers)
                for transfer in phase.values()
            ),
            "transport_required": 2 * len(labels),
            "dependency_depth": 2 * max(len(stack["bottom_to_top"]) for stack in stacks.values()),
            "buffer_placement_count": buffered_count,
            "final_placement_count": final_count,
            "early_final_placement_count": early_count,
            "buffer_milestone_sim_time": buffer_milestone,
            "correct_final_layer_count": fine_layers,
            "buffer_transfers": {label: item.metrics() for label, item in buffer_transfers.items()},
            "final_transfers": {label: item.metrics() for label, item in final_transfers.items()},
            **{f"buffer_{key}": value for key, value in buffer_window.metrics().items()},
            **stable.metrics(),
        },
        stage,
    )


def evaluate(task_cfg: Config, history: Sequence[Config]) -> dict:
    """Score the recorded simulation trajectory without ActionResults or policy claims."""

    try:
        samples = _samples(task_cfg, history)
    except (KeyError, TypeError, ValueError):
        name = task_cfg["task"]
        count = len(task_cfg["objects"])
        if name == "multi_object_rearrangement":
            count *= 2
        return _result(
            "invalid_oracle_history",
            {
                "subgoals_total": count,
                "subgoals_completed": 0,
                "transport_count": 0,
                "transport_required": count,
                "dependency_depth": 1 if name == "multi_object_sorting" else 6,
            },
            "oracle_history",
        )
    if task_cfg["task"] == "multi_object_sorting":
        return _score_sorting(task_cfg, samples)
    if task_cfg["task"] == "ordered_tower":
        return _score_tower(task_cfg, samples)
    if task_cfg["task"] == "multi_object_rearrangement":
        return _score_rearrangement(task_cfg, samples)
    raise ValueError(f"Unsupported long-horizon scorer for {task_cfg['task']!r}.")
