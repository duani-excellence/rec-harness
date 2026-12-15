"""Trajectory scoring contracts for the long-horizon manipulation tasks."""

from copy import deepcopy
from itertools import combinations
from math import dist

from recoverability.native.long_horizon.score import evaluate
from recoverability.native.long_horizon.specs import load_task_config, public_goal, setup

_SORTING = "multi_object_sorting"
_TOWER = "ordered_tower"
_REARRANGEMENT = "multi_object_rearrangement"


def _snapshot(layout, time=0.0):
    return {
        "sim_time": time,
        "gripper_width": 0.08,
        "objects": {
            name: {
                "color": data["color"],
                "position": list(data["position"]),
                "linvel": [0.0, 0.0, 0.0],
                "angvel": [0.0, 0.0, 0.0],
                "table_contact": True,
                "finger_contacts": [False, False],
            }
            for name, data in layout["objects"].items()
        },
        "contacts": {"supports": []},
    }


def _next(history):
    sample = deepcopy(history[-1])
    sample["sim_time"] = round(sample["sim_time"] + 0.05, 12)
    history.append(sample)
    return sample


def _dwell(history, count=11):
    for _ in range(count):
        _next(history)


def _sorting_history(config, *, physical=True):
    history = [_snapshot(setup(config, 42))]
    slots = {
        color: iter(config["zones"][zone]["slots"])
        for color, zone in config["goal"]["bins"].items()
    }
    for label, attributes in config["objects"].items():
        if physical:
            obj = _next(history)["objects"][label]
            obj["position"][2] += 0.05
            obj["table_contact"] = False
            obj["finger_contacts"] = [True, True]
        sample = _next(history)
        x, y = next(slots[attributes["color"]])
        sample["objects"][label].update(
            position=[x, y, 0.20], table_contact=True, finger_contacts=[False, False]
        )
        _dwell(history, 3)
    _dwell(history)
    return history


def test_sorting_shuffles_sources_and_keeps_source_identities_private():
    config = load_task_config(_SORTING)
    first = setup(config, 42)
    assert first == setup(config, 42)
    second = setup(config, 43)
    sources = config["spawn_slots"]

    def slot_order(layout):
        return [
            min(range(len(sources)), key=lambda i: dist(obj["position"][:2], sources[i]))
            for obj in layout["objects"].values()
        ]

    assert len(set(slot_order(first))) == 6
    assert slot_order(first) != slot_order(second)
    assert all(
        dist(a["position"], b["position"]) > config["cube_size"]
        for a, b in combinations(first["objects"].values(), 2)
    )
    goal = public_goal(config)
    assert set(goal["bins"]) == {"red", "green", "blue"}
    assert all(len(region["slots"]) == 2 for region in goal["bins"].values())
    assert all(label not in str(goal) for label in first["objects"])
    assert "spawn_slots" not in goal and "objects" not in goal


def test_sorting_requires_six_physical_pick_and_placement_events():
    config = load_task_config(_SORTING)
    good = evaluate(config, _sorting_history(config))
    assert good["success"]
    assert good["metrics"]["physical_pick_count"] == 6
    assert good["metrics"]["physical_placement_count"] == 6
    assert good["metrics"]["stable_duration_s"] >= config["scoring"]["stable_duration_s"]

    teleported = evaluate(config, _sorting_history(config, physical=False))
    assert not teleported["success"] and teleported["reason"] == "sorting_transfers_incomplete"
    assert teleported["metrics"]["correct_region_count"] == 6
    assert teleported["metrics"]["physical_placement_count"] == 0


def test_sorting_requires_a_continuous_released_final_window():
    config = load_task_config(_SORTING)
    history = _sorting_history(config)
    history[-2]["gripper_width"] = 0.04
    outcome = evaluate(config, history)

    assert not outcome["success"] and outcome["reason"] == "sorting_final_not_stably_released"
    assert outcome["metrics"]["stable_samples"] == 1

    history.extend([deepcopy(history[-1]) for _ in range(10)])
    assert not evaluate(config, history)["success"]


def test_sorting_retains_real_transfers_but_rejects_wrong_final_region():
    config = load_task_config(_SORTING)
    history = _sorting_history(config)
    final = _next(history)
    final["objects"]["red_1"]["position"] = [0.515, 0.0, 0.20]

    result = evaluate(config, history)

    assert result["reason"] == "sorting_final_bins_incorrect"
    assert result["metrics"]["physical_placement_count"] == 6
    assert result["metrics"]["correct_region_count"] == 5


def test_sorting_detects_a_repeated_transport_after_verified_placement():
    config = load_task_config(_SORTING)
    history = _sorting_history(config)
    red = _next(history)["objects"]["red_1"]
    red.update(position=[0.515, -0.16, 0.25], table_contact=False, finger_contacts=[True, True])
    _next(history)["objects"]["red_1"].update(
        position=[0.517, -0.16, 0.20], table_contact=True, finger_contacts=[False, False]
    )
    _dwell(history)

    result = evaluate(config, history)

    assert result["reason"] == "sorting_repeated_transport"
    assert result["metrics"]["transport_count"] == 7
    assert result["metrics"]["repeat_after_placement_count"] == 1


def _tower_history(config, *, physical=True):
    history = [_snapshot(setup(config, 42))]
    tower = config["goal"]["stacks"]["tower"]
    for level, label in enumerate(tower["bottom_to_top"]):
        if physical:
            held = _next(history)["objects"][label]
            held["position"][2] += 0.05
            held.update(table_contact=False, finger_contacts=[True, True])
        sample = _next(history)
        if level:
            sample["contacts"]["supports"].append([tower["bottom_to_top"][level - 1], label])
        sample["objects"][label].update(
            position=[*tower["xy"], config["table_height"] + (level + 0.5) * config["cube_size"]],
            table_contact=level == 0,
            finger_contacts=[False, False],
        )
        _dwell(history, 3)
    _dwell(history)
    return history


def test_ordered_tower_requires_six_layers_and_five_directed_supports():
    config = load_task_config(_TOWER)
    goal = public_goal(config)["stacks"]["tower"]
    assert goal["bottom_to_top"] == ["red", "green", "blue", "yellow", "purple", "orange"]
    history = _tower_history(config)
    scored = evaluate(config, history)
    assert scored["success"]
    assert scored["metrics"]["confirmed_support_edges"] == 5
    assert scored["metrics"]["subgoals_completed"] == 6
    assert scored["metrics"]["transport_count"] == 6

    _next(history)["contacts"]["supports"][-1].reverse()
    scored = evaluate(config, history)
    assert scored["reason"] == "tower_order_or_support_incorrect"
    assert scored["metrics"]["confirmed_support_edges"] == 4


def test_ordered_tower_requires_stable_release_and_true_transfers():
    config = load_task_config(_TOWER)
    teleported = evaluate(config, _tower_history(config, physical=False))
    assert teleported["reason"] == "tower_transfers_incomplete"
    history = _tower_history(config)
    _next(history)["objects"]["tower_o"]["finger_contacts"] = [False, True]
    scored = evaluate(config, history)
    assert scored["reason"] == "tower_final_not_stably_released"
    assert scored["metrics"]["stable_samples"] == 0


def _rearrangement_start(cfg):
    sample = _snapshot(setup(cfg, 42))
    for stack in cfg["initial_stacks"].values():
        order = stack["bottom_to_top"]
        for index, label in enumerate(order):
            if index:
                sample["objects"][label]["table_contact"] = False
                sample["contacts"]["supports"].append([order[index - 1], label])
    return [sample]


def _transport(history, label, destination, *, lower=None, physical=True):
    def remove_current_support(sample):
        sample["contacts"]["supports"] = [
            edge for edge in sample["contacts"]["supports"] if label not in edge
        ]

    if physical:
        lift = _next(history)
        remove_current_support(lift)
        held = lift["objects"][label]
        held["position"][2] += 0.05
        held.update(table_contact=False, finger_contacts=[True, True])
    sample = _next(history)
    remove_current_support(sample)
    if lower is not None:
        sample["contacts"]["supports"].append([lower, label])
    sample["objects"][label].update(
        position=list(destination), table_contact=lower is None, finger_contacts=[False, False]
    )
    _dwell(history, 3)


def _rearrangement_history(cfg, *, final_physical=True):
    history = _rearrangement_start(cfg)
    for stack in cfg["initial_stacks"].values():
        for label in reversed(stack["bottom_to_top"]):
            zone = cfg["zones"][cfg["goal"]["buffers"][label]]
            _transport(history, label, [*zone["center"], 0.20])
    _dwell(history)
    for stack in cfg["goal"]["stacks"].values():
        order = stack["bottom_to_top"]
        for index, label in enumerate(order):
            _transport(
                history,
                label,
                [*stack["xy"], 0.20 + index * 0.04],
                lower=order[index - 1] if index else None,
                physical=final_physical,
            )
    _dwell(history)
    return history


def test_rearrangement_verifies_six_buffer_then_six_final_transfers():
    config = load_task_config(_REARRANGEMENT)
    public = public_goal(config)
    assert public["stacks"]["A"]["bottom_to_top"] == ["blue", "green", "red"]
    assert public["stacks"]["B"]["bottom_to_top"] == ["orange", "purple", "yellow"]
    assert len({tuple(zone["center"]) for zone in public["buffers"].values()}) == 6
    assert all(label not in str(public) for label in config["objects"])

    result = evaluate(config, _rearrangement_history(config))

    assert result["success"]
    metrics = result["metrics"]
    assert metrics["buffer_placement_count"] == metrics["final_placement_count"] == 6
    assert metrics["transport_count"] == metrics["transport_required"] == 12
    assert metrics["subgoals_completed"] == metrics["subgoals_total"] == 12
    boundary = metrics["buffer_milestone_sim_time"]
    assert all(
        item["placement_confirmed_at_s"] < boundary for item in metrics["buffer_transfers"].values()
    )
    assert all(
        item["lift_confirmed_at_s"] > boundary for item in metrics["final_transfers"].values()
    )


def test_rearrangement_rejects_final_placement_before_buffer_phase():
    config = load_task_config(_REARRANGEMENT)
    history = _rearrangement_start(config)
    for label in ("rear_b", "rear_g", "rear_r"):
        _transport(
            history,
            label,
            [*config["zones"]["buffer_" + config["objects"][label]["color"]]["center"], 0.20],
        )
    _transport(history, "rear_b", [0.48, -0.10, 0.20])
    _dwell(history)

    scored = evaluate(config, history)

    assert scored["reason"] == "rearrangement_final_placement_before_buffers"
    assert scored["metrics"]["failure_stage"] == "buffer_barrier"
    assert scored["metrics"]["early_final_placement_count"] == 1


def test_rearrangement_rejects_rebuilt_towers_missing_physical_final_transfers():
    config = load_task_config(_REARRANGEMENT)
    scored = evaluate(config, _rearrangement_history(config, final_physical=False))

    assert scored["reason"] == "rearrangement_final_transfers_incomplete"
    assert scored["metrics"]["buffer_placement_count"] == 6
    assert scored["metrics"]["final_placement_count"] == 0
    assert scored["metrics"]["correct_final_layer_count"] == 6


def test_rearrangement_requires_all_six_verified_buffers_at_the_same_time():
    config = load_task_config(_REARRANGEMENT)
    history = _rearrangement_start(config)
    for stack in config["initial_stacks"].values():
        for label in reversed(stack["bottom_to_top"]):
            zone = config["zones"][config["goal"]["buffers"][label]]
            _transport(history, label, [*zone["center"], 0.20])
            if label == "rear_b":
                _transport(history, label, [0.50, -0.22, 0.20])
    _dwell(history)

    scored = evaluate(config, history)

    assert scored["reason"] == "rearrangement_all_buffers_not_stable_together"
    assert scored["metrics"]["buffer_placement_count"] == 6
    assert scored["metrics"]["buffer_milestone_sim_time"] is None


def test_tower_requires_exactly_six_physical_transports():
    config = load_task_config(_TOWER)
    history = _tower_history(config)
    _transport(history, "tower_o", [0.48, 0.00, 0.40], lower="tower_p")
    _dwell(history)

    scored = evaluate(config, history)

    assert scored["reason"] == "tower_repeated_transport"
    assert scored["metrics"]["transport_count"] == 7
    assert scored["metrics"]["transport_required"] == 6
