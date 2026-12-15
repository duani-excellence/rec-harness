import gzip
import json
from pathlib import Path

from recoverability.native.episode import run_episode
from recoverability.native.long_horizon.specs import load_task_config


def test_preflight_rgb_protocol_never_calls_text_only_provider(tmp_path: Path):
    task = "multi_object_sorting"
    result = run_episode(task, 13, "deepseek", load_task_config(task), tmp_path)
    assert result["status"] == "incompatible"
    assert result["success"] is None and result["model_usage"]["llm_calls"] == 0
    assert result["actions"] == 0
    ep = tmp_path / "episodes" / result["episode_id"]
    assert (ep / "initial_observation.json").is_file() and (ep / "final_state.json").is_file()
    assert json.loads((ep / "episode.json").read_text()) == result


def test_environment_failure_is_retained_without_task_score(tmp_path: Path):
    task = "multi_object_sorting"
    cfg = load_task_config(task)
    cfg["move_timeout"] = -1
    result = run_episode(task, 13, "baseline", cfg, tmp_path)
    assert result["status"] == "environment_error" and result["success"] is None
    assert result["metrics"] == {}
    assert "move_timeout" in result["failure_reason"]
    assert (tmp_path / "episodes" / result["episode_id"] / "episode.json").is_file()


def test_baseline_exhaustion_preserves_distinct_actions_and_last_physical_state(tmp_path: Path):
    task = "multi_object_sorting"
    cfg = load_task_config(task)
    cfg["max_actions"] = 1
    result = run_episode(task, 13, "baseline", cfg, tmp_path)
    assert result["status"] == "budget_exhausted" and result["actions"] == 1
    assert result["failure_reason"] == "action_budget_exhausted"
    traj = tmp_path / "trajectories" / result["episode_id"]
    events = [json.loads(x) for x in (traj / "actions.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events] == ["action_started", "action_finished"]
    with gzip.open(traj / "physics.jsonl.gz", "rt") as f:
        assert "objects" in json.loads(f.readline())
    assert result["metrics"]["subgoals_total"] == 6
