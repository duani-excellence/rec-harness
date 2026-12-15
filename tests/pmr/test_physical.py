"""Physical PMR checks using real headless Panda physics and RGB-D observations."""

import gzip
import json
from pathlib import Path

import pytest

from recoverability.pmr.physical import run_physical

TASK = "multi_object_sorting"


def _first_grasp(robot, goal: dict) -> dict:
    robot.open_gripper()
    tracks = robot.observe()["objects"]
    red = min(
        (t for t in tracks if t["color"] == "red" and t["position"] is not None),
        key=lambda t: t["track_id"],
    )
    x, y, z = red["position"]
    for point in ([x, y, goal["table"]["safe_transfer_height"]], [x, y, z + 0.08], [x, y, z]):
        assert robot.move_to(point)["success"]
    close = robot.close_gripper()
    assert robot.move_to([x, y, z + 0.07])["success"]
    return {
        "close_success": close["success"],
        "closed_width": close["observation"]["gripper_width"],
    }


def _path(root: Path, summary: dict, directory: str, filename: str) -> Path:
    return root / directory / summary["episode_id"] / filename


def test_one_repeatable_wrench_breaks_the_original_grasp_without_changing_actuator_receipt(
    tmp_path,
):
    public_samples = []

    def with_hook(robot, goal):
        robot.set_sample_hook(public_samples.append)
        return _first_grasp(robot, goal)

    natural = run_physical(TASK, 42, tmp_path, _first_grasp, label="natural")
    a = run_physical(TASK, 42, tmp_path, _first_grasp, label="physical", perturb=True)
    b = run_physical(TASK, 42, tmp_path, with_hook, label="shadow", perturb=True)
    assert natural["initial_state_fingerprint"] == a["initial_state_fingerprint"]
    assert natural["runtime"]["close_success"] is a["runtime"]["close_success"] is True
    assert natural["runtime"]["closed_width"] > 0.035
    assert a["runtime"]["closed_width"] < 0.010
    assert a["runtime"] == b["runtime"]
    assert a["disturbance"] == b["disturbance"]
    assert a["disturbance"]["qualified"]
    assert a["disturbance"]["ended"]["displacement_xy_m"] == pytest.approx(0.049, abs=0.001)
    target = a["disturbance"]["target"]
    natural_cube = json.loads(
        _path(tmp_path, natural, "episodes", "final_state.json").read_bytes()
    )["objects"][target]
    pushed_cube = json.loads(_path(tmp_path, a, "episodes", "final_state.json").read_bytes())[
        "objects"
    ][target]
    assert natural_cube["finger_contacts"] == [True, True]
    assert not natural_cube["table_contact"]
    assert pushed_cube["finger_contacts"] == [False, False]
    assert pushed_cube["table_contact"]
    assert len(public_samples) == a["in_action_sample_count"] == b["in_action_sample_count"]
    assert all(
        set(o) == {"tcp_xyz", "gripper_width", "sim_time", "objects"} for o in public_samples
    )
    assert (
        _path(tmp_path, a, "trajectories", "in_action_samples.jsonl").read_bytes()
        == _path(tmp_path, b, "trajectories", "in_action_samples.jsonl").read_bytes()
    )
    assert gzip.decompress(
        _path(tmp_path, a, "trajectories", "physics.jsonl.gz").read_bytes()
    ) == gzip.decompress(_path(tmp_path, b, "trajectories", "physics.jsonl.gz").read_bytes())


def test_sample_hook_cannot_dispatch_an_action_and_current_primitive_is_logged(tmp_path):
    def callback(robot, _goal):
        assert robot.public_rgb_png()[:8] == b"\x89PNG\r\n\x1a\n"
        robot.set_sample_hook(lambda _obs: robot.wait(0.2))
        robot.wait(0.8)
        return {}

    result = run_physical(TASK, 42, tmp_path, callback, label="invalid_hook")
    assert result["status"] == "execution_error"
    assert "sample hook cannot issue Robot actions" in result["failure_reason"]
    assert result["actions"] == 1
    events = [
        json.loads(line)
        for line in _path(tmp_path, result, "trajectories", "actions.jsonl")
        .read_text()
        .splitlines()
    ]
    assert [row["event"] for row in events] == ["action_started", "action_finished"]
    assert events[-1]["result"]["success"]
    assert events[-1]["result"]["duration"] == pytest.approx(0.8)
    assert result["last_physical_verdict"] == "sorting_transfers_incomplete"
    assert result["metrics"]["subgoals_completed"] == 0
