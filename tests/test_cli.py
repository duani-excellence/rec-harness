import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
import yaml

from recoverability.cli import main
from recoverability.config import ExperimentConfig
from recoverability.logging.store import TraceStore


def test_cli_runs_two_yaml_episodes_and_reports_evaluation_failure(
    settings: ExperimentConfig, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first_path = tmp_path / "reachable.yaml"
    first_path.write_text(yaml.safe_dump(settings.model_dump(mode="json")), encoding="utf-8")
    second_path = tmp_path / "unreachable.yaml"
    second = settings.model_dump(mode="json")
    second["task"]["parameters"]["target"] = [20.0, 0.0, 2.0]
    second["run"]["seed"] = settings.run.seed + 1
    second_path.write_text(yaml.safe_dump(second), encoding="utf-8")

    exit_code = main(["--config", str(first_path), "--config", str(second_path)])

    assert exit_code == 1
    first, second = (json.loads(line) for line in capsys.readouterr().out.splitlines())
    assert first["success"] is True
    assert second["success"] is False
    assert second["failure_reason"] == "unreachable_target"
    assert first["episode_id"] != second["episode_id"]
    assert second["seed"] == first["seed"] + 1
    assert Path(first["trace_file"]).is_file()
    assert Path(second["trace_file"]).is_file()
    with closing(sqlite3.connect(TraceStore(settings.run.output_directory).index_path)) as index:
        assert index.execute("SELECT COUNT(*) FROM episodes").fetchone() == (2,)
