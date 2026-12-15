"""Loading and validating an experiment's YAML settings."""

from importlib.resources import files
from pathlib import Path

import yaml
from pydantic import Field, JsonValue, ValidationError

from recoverability.environment.config import ControllerConfig, EnvironmentConfig, Settings
from recoverability.errors import ConfigurationError


class TaskSpec(Settings):
    name: str = Field(min_length=1)
    parameters: dict[str, JsonValue]


class RunConfig(Settings):
    seed: int = Field(ge=0, le=2**63 - 1)
    output_directory: Path


class ExperimentConfig(Settings):
    environment: EnvironmentConfig
    controller: ControllerConfig
    task: TaskSpec
    run: RunConfig


def load_config(path: Path | None = None) -> ExperimentConfig:
    source = (
        path if path is not None else files("recoverability").joinpath("resources", "reach.yaml")
    )
    try:
        parsed = yaml.safe_load(source.read_text(encoding="utf-8"))
        return ExperimentConfig.model_validate(parsed)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise ConfigurationError(f"Cannot load configuration {source}: {exc}") from exc
