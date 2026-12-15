"""Headless acceptance tests for configured Panda long-horizon scenes."""

import json
from collections import Counter
from itertools import combinations
from math import dist

import mujoco
import numpy as np
import pytest

from recoverability.native.long_horizon.observations import Observations
from recoverability.native.long_horizon.score import evaluate
from recoverability.native.long_horizon.specs import load_task_config, public_goal, setup
from recoverability.native.long_horizon.tracker import MultiObjectTracker
from recoverability.native.long_horizon.world import TabletopWorld
from recoverability.native.perception import Cameras

SORTING = "multi_object_sorting"
TOWER = "ordered_tower"
REARRANGEMENT = "multi_object_rearrangement"


def _world(task, seed=42, **overrides):
    config = {**load_task_config(task), **overrides}
    layout = setup(config, seed)
    world = TabletopWorld(task, seed, config, layout, config["palette"])
    return world, config


def _observations(world, config):
    camera = Cameras(world.model, world.data, config, world.cube_size)
    tracker = MultiObjectTracker(camera, config["palette"], world.cube_size)
    return Observations(tracker, world.cube_size)


def _assert_finite_physics(snapshot):
    for key in ("qpos", "qvel", "ctrl", "tcp_xyz"):
        assert np.isfinite(snapshot[key]).all()
    assert np.isfinite(snapshot["sim_time"])
    for obj in snapshot["objects"].values():
        for key in ("position", "quaternion_wxyz", "linvel", "angvel"):
            assert np.isfinite(obj[key]).all()
        assert np.linalg.norm(obj["quaternion_wxyz"]) == pytest.approx(1, abs=1e-6)


def _track_position(world, perception, color):
    tracks = perception.capture(world.observe())["objects"]
    track = next(item for item in tracks if item["color"] == color)
    assert track["visibility"] == "VISIBLE", track
    return track["position"]


def _place_tracked_cube(world, source, destination, *, clearance, settle=0.25):
    x, y, z = source
    tx, ty, tz = destination
    assert world.move_to([x, y, clearance])["success"]
    assert world.move_to([x, y, z + 0.08])["success"]
    assert world.move_to([x, y, z])["success"]
    assert world.grip(False)["success"]
    assert world.move_to([x, y, clearance])["success"]
    assert world.move_to([tx, ty, clearance])["success"]
    assert world.move_to([tx, ty, tz])["success"]
    assert world.grip(True)["success"]
    assert world.move_to([tx, ty, clearance])["success"]
    assert world.wait(settle)["success"]


def test_sorting_layout_has_six_independent_free_cubes_and_seeded_initial_states():
    first, _ = _world(SORTING)
    repeat, _ = _world(SORTING)
    different, _ = _world(SORTING, seed=43)
    with first, repeat, different:
        initial = first.oracle()
        assert initial == repeat.oracle()
        assert initial["cubes"] != different.oracle()["cubes"]
        assert len(initial["objects"]) == 6
        assert np.count_nonzero(first.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE) == 6
        assert all(initial["contacts"]["table"].values())
        assert initial["contacts"]["supports"] == []
        for a, b in combinations(initial["cubes"].values(), 2):
            assert dist(a[:2], b[:2]) > first.cube_size * 1.3
        _assert_finite_physics(initial)


def test_sorting_rgbd_tracks_all_six_instances_without_oracle_fields():
    world, config = _world(SORTING)
    with world:
        public = _observations(world, config).capture(world.observe())
        assert set(public) == {"tcp_xyz", "gripper_width", "sim_time", "objects"}
        assert Counter(track["color"] for track in public["objects"]) == {
            "red": 2,
            "green": 2,
            "blue": 2,
        }
        assert len({track["track_id"] for track in public["objects"]}) == 6
        truth = world.oracle()["objects"]
        oracle_names = set(truth)
        goal = public_goal(config)
        assert set(goal["bins"]) == {"red", "green", "blue"}
        encoded_public_goal = json.dumps(goal, allow_nan=False)
        assert all(name not in encoded_public_goal for name in oracle_names)
        matched_names = set()
        for track in public["objects"]:
            assert set(track) == {
                "track_id",
                "color",
                "class_label",
                "position",
                "confidence",
                "visibility",
                "timestamp",
                "observation_source",
                "orientation",
            }
            assert track["track_id"] not in oracle_names
            assert track["visibility"] == "VISIBLE" and track["orientation"] is None
            assert track["observation_source"].startswith("rgbd:")
            label = min(
                (name for name, obj in truth.items() if obj["color"] == track["color"]),
                key=lambda name: dist(truth[name]["position"], track["position"]),
            )
            assert label not in matched_names
            assert track["position"] == pytest.approx(truth[label]["position"], abs=0.01)
            matched_names.add(label)
        assert matched_names == oracle_names


def test_sorting_invalid_and_unreachable_targets_and_real_deadline_are_distinct():
    world, _ = _world(SORTING, move_timeout=0.002)
    with world:
        initial = world.oracle()
        invalid = world.move_to([float("nan"), 0, 0.4])
        unreachable = world.move_to([5, 0, 1])
        assert not invalid["success"] and invalid["error_code"] == "invalid_target"
        assert not unreachable["success"] and unreachable["error_code"] == "unreachable"
        assert invalid["duration"] == unreachable["duration"] == 0
        assert world.oracle() == initial
        timed_out = world.move_to([0.42, -0.09, 0.34])
        assert not timed_out["success"] and timed_out["error_code"] == "timeout"
        assert timed_out["duration"] == pytest.approx(0.002)


def test_sorting_lifts_the_selected_red_instance_with_both_fingers():
    world, config = _world(SORTING)
    with world:
        initial = world.oracle()
        public = _observations(world, config).capture(world.observe())
        chosen = min(
            (obj for obj in public["objects"] if obj["color"] == "red"),
            key=lambda obj: tuple(obj["position"][:2]),
        )
        x, y, z = chosen["position"]
        assert world.move_to([x, y, z + 0.10])["success"]
        assert world.move_to([x, y, z])["success"]
        assert world.grip(False)["success"]
        assert world.move_to([x, y, z + 0.13])["success"]
        assert world.wait(0.2)["success"]

        names = [name for name, obj in initial["objects"].items() if obj["color"] == "red"]
        target, other = sorted(names, key=lambda name: dist(initial["cubes"][name], [x, y, z]))
        final = world.oracle()
        assert final["objects"][target]["finger_contacts"] == [True, True]
        assert final["cubes"][target][2] - initial["cubes"][target][2] > 0.08
        assert not final["objects"][target]["table_contact"]
        assert final["objects"][other]["finger_contacts"] == [False, False]
        assert final["objects"][other]["table_contact"]
        assert final["cubes"][other] == pytest.approx(initial["cubes"][other], abs=0.001)


@pytest.mark.parametrize(("lower", "upper"), (("red", "green"), ("green", "red")))
def test_ordered_tower_initial_scene_and_actual_support_direction(lower, upper):
    world, config = _world(TOWER)
    with world:
        initial = world.oracle()
        assert len(initial["objects"]) == 6
        assert all(initial["contacts"]["table"].values())
        assert initial["contacts"]["supports"] == []
        _assert_finite_physics(initial)
        perception = _observations(world, config)
        public = perception.capture(world.observe())
        assert {obj["color"] for obj in public["objects"]} == set(config["palette"])
        goal = public_goal(config)["stacks"]["tower"]
        assert goal["bottom_to_top"] == ["red", "green", "blue", "yellow", "purple", "orange"]

        x, y = goal["xy"]
        floor_center = world.table_height + world.cube_size / 2
        clearance = config["safe_transfer_height"]
        _place_tracked_cube(
            world,
            _track_position(world, perception, lower),
            [x, y, floor_center + 0.003],
            clearance=clearance,
        )
        bx, by, bz = _track_position(world, perception, lower)
        _place_tracked_cube(
            world,
            _track_position(world, perception, upper),
            [bx, by, bz + world.cube_size + 0.003],
            clearance=clearance,
        )
        final = world.oracle()
        names = {obj["color"]: name for name, obj in final["objects"].items()}
        bottom, top = names[lower], names[upper]
        assert final["contacts"]["supports"] == [[bottom, top]]
        assert final["objects"][bottom]["table_contact"]
        assert not final["objects"][top]["table_contact"]
        assert final["objects"][top]["finger_contacts"] == [False, False]
        assert final["cubes"][top][2] - final["cubes"][bottom][2] == pytest.approx(
            world.cube_size, abs=0.003
        )
        _assert_finite_physics(final)


def test_ordered_tower_all_six_layers_with_one_physical_transport_per_cube():
    world, config = _world(TOWER)
    with world:
        perception = _observations(world, config)
        history = [world.oracle()]
        world.sampler = lambda: history.append(world.oracle())
        goal = public_goal(config)["stacks"]["tower"]
        dx, dy = goal["xy"]
        floor = world.table_height + world.cube_size / 2
        previous = None
        for color in goal["bottom_to_top"]:
            observations = perception.capture(world.observe())
            centers = {track["color"]: track["position"] for track in observations["objects"]}
            assert centers[color] is not None
            center_z = floor
            if previous is not None:
                lower = centers[previous]
                assert lower is not None
                center_z = lower[2] + world.cube_size
            _place_tracked_cube(
                world,
                centers[color],
                [dx, dy, center_z + 0.008],
                clearance=config["safe_transfer_height"],
                settle=config["final_dwell_s"],
            )
            previous = color
        result = evaluate(config, history)
        assert result["success"], result
        assert result["metrics"]["confirmed_support_edges"] == 5
        assert result["metrics"]["physical_placement_count"] == 6
        assert result["metrics"]["transport_count"] == 6
        _assert_finite_physics(world.oracle())


@pytest.mark.parametrize("tower", ("A", "B"))
def test_rearrangement_two_initial_towers_and_independent_top_cube_removal(tower):
    world, config = _world(REARRANGEMENT)
    with world:
        initial = world.oracle()
        assert len(initial["objects"]) == 6
        assert np.count_nonzero(world.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE) == 6
        expected_edges = set()
        for stack in config["initial_stacks"].values():
            bottom, middle, top = stack["bottom_to_top"]
            expected_edges.update(((bottom, middle), (middle, top)))
            for layer, name in enumerate((bottom, middle, top)):
                obj = initial["objects"][name]
                assert obj["table_contact"] == (layer == 0)
                assert obj["finger_contacts"] == [False, False]
                height = world.table_height + world.cube_size * (layer + 0.5)
                assert obj["position"][2] == pytest.approx(height, abs=0.002)
        assert {tuple(edge) for edge in initial["contacts"]["supports"]} == expected_edges
        _assert_finite_physics(initial)

        perception = _observations(world, config)
        middle, top = config["initial_stacks"][tower]["bottom_to_top"][1:]
        color = initial["objects"][top]["color"]
        goal = public_goal(config)
        assert goal["stacks"][tower]["bottom_to_top"][0] == color
        x, y = goal["buffers"][color]["slots"][0]
        z = world.table_height + world.cube_size / 2
        _place_tracked_cube(
            world,
            _track_position(world, perception, color),
            [x, y, z + 0.005],
            clearance=config["safe_transfer_height"],
        )

        final = world.oracle()
        expected_edges.remove((middle, top))
        assert {tuple(edge) for edge in final["contacts"]["supports"]} == expected_edges
        assert final["objects"][top]["table_contact"]
        assert final["objects"][top]["finger_contacts"] == [False, False]
        assert final["cubes"][top] == pytest.approx([x, y, z], abs=0.008)
        for name in set(initial["objects"]) - {top}:
            assert final["cubes"][name] == pytest.approx(initial["cubes"][name], abs=0.004)
        _assert_finite_physics(final)
