import json
import sqlite3
from contextlib import closing
from math import dist

import pytest

from recoverability.agent.policy import PolicyContext
from recoverability.config import ExperimentConfig
from recoverability.environment.robot import Robot
from recoverability.errors import ErrorCode, TraceError
from recoverability.logging.store import TraceStore
from recoverability.runtime.orchestrator import Orchestrator
from recoverability.schemas.episode import ActionRecord
from recoverability.schemas.robot import OracleState
from recoverability.tasks.base import Task


def test_real_baseline_completes_and_persists_correlated_evidence(
    settings: ExperimentConfig, reach_task: Task
) -> None:
    episode = Orchestrator().run(settings)

    target = reach_task.viewer_target
    assert target is not None
    assert episode.success
    assert episode.failure_reason is None
    assert episode.policy == reach_task.baseline().name
    assert episode.seed == settings.run.seed
    assert episode.execution_time > 0
    assert episode.simulation_time > 0
    final_state = episode.state_trace[-1]
    error = dist(final_state.end_effector.position, target)
    assert episode.evaluation.metrics["position_error_m"] == pytest.approx(error)
    assert error <= reach_task.motion_tolerance
    assert len(episode.action_trace) == 1
    (action,) = episode.action_trace
    assert action.action_name == "move_to"
    assert action.result.success
    assert action.arguments == {"position": list(target), "orientation": None}
    assert action.action_id == action.result.action_id
    assert action.duration == pytest.approx(episode.simulation_time)
    assert action.pre_state == episode.initial_state == episode.state_trace[0]
    assert action.post_state == final_state
    assert action.result.observation.end_effector == final_state.end_effector

    store = TraceStore(settings.run.output_directory)
    assert store.load(episode.episode_id) == episode
    trace_path = store.path_for(episode.episode_id)
    events = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    assert [event["event"] for event in events] == [
        "episode_started",
        "state",
        "action",
        "state",
        "episode_finished",
    ]
    assert events[0]["schema_version"] == 1
    assert events[0]["data"]["episode_id"] == str(episode.episode_id)
    assert OracleState.model_validate(events[1]["data"]) == episode.initial_state
    assert ActionRecord.model_validate(events[2]["data"]) == action
    assert OracleState.model_validate(events[3]["data"]) == final_state
    assert events[-1]["data"]["success"] is True

    with closing(sqlite3.connect(store.index_path)) as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            "SELECT * FROM episodes WHERE episode_id = ?", (str(episode.episode_id),)
        ).fetchone()
    assert row is not None
    assert row["task_name"] == episode.task_name
    assert int(row["seed"]) == episode.seed
    assert row["policy"] == episode.policy
    assert row["success"] == 1
    assert row["failure_reason"] is None
    assert row["execution_time"] == episode.execution_time
    assert row["simulation_time"] == episode.simulation_time
    assert json.loads(row["metrics_json"]) == episode.evaluation.metrics
    assert store.directory / row["trace_file"] == trace_path


class ObserveOnlyPolicy:
    name = "observe_only"

    def run(self, robot: Robot, context: PolicyContext) -> None:
        assert {name for name in dir(robot) if not name.startswith("_")} == {
            "move_to",
            "observe",
            "wait",
        }
        assert set(context.goal) == {"target"}
        result = robot.observe()
        assert result.success
        assert set(result.observation.model_dump()) == {
            "simulation_time",
            "end_effector",
            "joint_positions",
            "joint_velocities",
        }


def test_successful_public_observation_is_not_a_successful_episode(
    settings: ExperimentConfig,
) -> None:
    episode = Orchestrator().run(settings, policy=ObserveOnlyPolicy())

    assert not episode.success
    assert not episode.evaluation.success
    assert episode.failure_reason is ErrorCode.TARGET_NOT_REACHED
    assert episode.simulation_time == 0
    (observation,) = episode.action_trace
    assert observation.action_name == "observe"
    assert observation.result.success
    assert observation.pre_state == observation.post_state == episode.initial_state


class WaitPolicy:
    name = "consume_episode_budget"

    def run(self, robot: Robot, context: PolicyContext) -> None:
        robot.wait(0.004)
        robot.wait(0.02)


def test_episode_timeout_is_recorded_across_multiple_actions(
    settings: ExperimentConfig,
) -> None:
    timeout = 0.01
    task = settings.task.model_copy(
        update={"parameters": {**settings.task.parameters, "timeout_seconds": timeout}}
    )
    settings = settings.model_copy(update={"task": task})

    episode = Orchestrator().run(settings, policy=WaitPolicy())

    assert not episode.success
    assert episode.failure_reason is ErrorCode.EPISODE_TIMEOUT
    assert episode.simulation_time == pytest.approx(timeout)
    first, second = episode.action_trace
    assert first.result.success
    assert second.result.error_code is ErrorCode.EPISODE_TIMEOUT
    assert first.duration + second.duration == pytest.approx(timeout)
    assert first.post_state == second.pre_state
    assert second.post_state == episode.state_trace[-1]
    store = TraceStore(settings.run.output_directory)
    assert store.load(episode.episode_id) == episode
    with closing(sqlite3.connect(store.index_path)) as connection:
        row = connection.execute(
            "SELECT success, failure_reason FROM episodes WHERE episode_id = ?",
            (str(episode.episode_id),),
        ).fetchone()
    assert row == (0, ErrorCode.EPISODE_TIMEOUT.value)


class NonFiniteTargetPolicy:
    name = "non_finite_target"

    def run(self, robot: Robot, context: PolicyContext) -> None:
        robot.move_to((float("nan"), 0.0, 0.0))


def test_invalid_target_is_still_jsonl_serializable(settings: ExperimentConfig) -> None:
    episode = Orchestrator().run(settings, policy=NonFiniteTargetPolicy())
    (action,) = episode.action_trace
    assert action.arguments["position"] == ["nan", 0.0, 0.0]
    assert action.result.error_code is ErrorCode.INVALID_ARGUMENT
    assert episode.failure_reason is ErrorCode.INVALID_ARGUMENT
    assert TraceStore(settings.run.output_directory).load(episode.episode_id) == episode


def test_trace_retry_is_idempotent_and_rejects_conflicting_evidence(
    settings: ExperimentConfig,
) -> None:
    episode = Orchestrator().run(settings)
    store = TraceStore(settings.run.output_directory)
    path = store.path_for(episode.episode_id)

    assert store.save(episode) == path
    different = episode.model_copy(update={"execution_time": episode.execution_time + 1})
    with pytest.raises(TraceError, match="Conflicting evidence"):
        store.save(different)

    assert store.load(episode.episode_id) == episode
    with closing(sqlite3.connect(store.index_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM episodes").fetchone() == (1,)
