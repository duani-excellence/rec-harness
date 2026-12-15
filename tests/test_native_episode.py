import json
import sqlite3
import sys
from pathlib import Path

import pytest

from recoverability.native.episode import run_episode
from recoverability.native.tasks import TASK_NAMES, load_settings


@pytest.mark.parametrize("task", TASK_NAMES)
def test_native_tasks_with_public_camera_and_physical_scoring(task, tmp_path):
    result = run_episode(task, 42, "baseline", load_settings(), tmp_path)
    assert result["status"] == "success", result
    assert result["model_usage"]["llm_calls"] == 0
    episode = tmp_path / result["episode_id"]
    assert (episode / "initial.png").read_bytes() != (episode / "final.png").read_bytes()
    events = [json.loads(s) for s in (episode / "trace.jsonl").read_text().splitlines()]
    starts = [e["action_id"] for e in events if e["event"] == "action_started"]
    ends = [e["action_id"] for e in events if e["event"] == "action_finished"]
    assert starts == ends
    assert len(starts) == result["actions"]
    assert len(set(starts)) == len(starts)
    assert events[-1]["success"]
    assert not any("capx_local" in module for module in sys.modules)
    with sqlite3.connect(tmp_path / "episodes.sqlite3") as conn:
        success, path = conn.execute("SELECT success, summary_path FROM episodes").fetchone()
    assert success and json.loads((tmp_path / path).read_text()) == result


def test_detect_and_recover_from_a_physical_missed_grasp(tmp_path: Path):
    cfg = load_settings()
    cfg["baseline"]["grasp_offsets"] = [[0.070, 0.0, 0.0], [0.0, 0.0, 0.0]]
    result = run_episode("cube_lifting", 42, "baseline", cfg, tmp_path)
    assert result["success"], result
    trace = tmp_path / result["episode_id"] / "trace.jsonl"
    events = [json.loads(s) for s in trace.read_text().splitlines()]
    seen = [e["success"] for e in events if e.get("check") == "grasp_follow"]
    assert seen == [False, True]
    assert any(e.get("strategy") == "relocalize_and_regrasp" for e in events)
    assert result["model_usage"]["llm_calls"] == 0
