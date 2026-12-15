from math import dist
from pathlib import Path

import pytest

from recoverability.config import ExperimentConfig, load_config
from recoverability.errors import ConfigurationError
from recoverability.tasks.base import Task
from recoverability.tasks.reach import ReachTarget
from recoverability.tasks.registry import TaskRegistry, default_registry


def test_explicit_yaml_validation_raises_harness_configuration_error(tmp_path: Path) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text("environment: {timestep: -1}\nunknown: true\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="timestep"):
        load_config(path)


def test_registries_are_independent_and_reject_invalid_tasks(settings: ExperimentConfig) -> None:
    registry = default_registry()
    registry.register("another_reach", ReachTarget.from_parameters)
    assert isinstance(registry.create("another_reach", settings.task.parameters), ReachTarget)
    with pytest.raises(ConfigurationError, match="Unknown task"):
        default_registry().create("another_reach", settings.task.parameters)
    with pytest.raises(ConfigurationError, match="Unknown task"):
        TaskRegistry().create(settings.task.name, settings.task.parameters)
    with pytest.raises(ConfigurationError, match="already registered"):
        registry.register("another_reach", ReachTarget.from_parameters)
    with pytest.raises(ConfigurationError, match="Invalid parameters"):
        registry.create(settings.task.name, {"position_tolerance_m": -1.0})


def test_oracle_independently_rejects_initial_pose(
    settings: ExperimentConfig, reach_task: Task
) -> None:
    with reach_task.build_environment(settings.environment) as env:
        initial = env.reset(settings.run.seed)
        target = reach_task.viewer_target
        assert target is not None

        evaluation = reach_task.evaluator().evaluate(initial)

        assert not evaluation.success
        assert evaluation.metrics["position_error_m"] == pytest.approx(
            dist(initial.end_effector.position, target)
        )
        assert evaluation.metrics["position_tolerance_m"] == reach_task.motion_tolerance
