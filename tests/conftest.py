from pathlib import Path

import pytest

from recoverability.config import ExperimentConfig, RunConfig, load_config
from recoverability.tasks.base import Task
from recoverability.tasks.registry import default_registry


@pytest.fixture
def settings(tmp_path: Path) -> ExperimentConfig:
    settings = load_config()
    run = RunConfig(seed=settings.run.seed, output_directory=tmp_path / "runs")
    return settings.model_copy(update={"run": run})


@pytest.fixture
def reach_task(settings: ExperimentConfig) -> Task:
    return default_registry().create(settings.task.name, settings.task.parameters)
