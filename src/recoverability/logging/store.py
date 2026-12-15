"""One JSONL event file per episode and an indexed SQLite summary."""

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID

from recoverability.errors import TraceError
from recoverability.schemas.episode import EpisodeRecord

_SCHEMA_VERSION = 1
_CREATE_EPISODES = """
CREATE TABLE IF NOT EXISTS episodes (
    episode_id TEXT PRIMARY KEY,
    task_name TEXT NOT NULL,
    seed INTEGER NOT NULL,
    policy TEXT NOT NULL,
    success INTEGER NOT NULL CHECK (success IN (0, 1)),
    failure_reason TEXT,
    execution_time REAL NOT NULL,
    simulation_time REAL NOT NULL,
    metrics_json TEXT NOT NULL,
    trace_file TEXT NOT NULL
)
"""
_CREATE_TASK_SEED_INDEX = """
CREATE INDEX IF NOT EXISTS episodes_task_seed ON episodes (task_name, seed)
"""
_INSERT_EPISODE = """
INSERT INTO episodes
    (episode_id, task_name, seed, policy, success, failure_reason,
     execution_time, simulation_time, metrics_json, trace_file)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT (episode_id) DO NOTHING
"""


def _events(record: EpisodeRecord) -> Iterator[dict[str, object]]:
    summary = record.model_dump(
        mode="json", exclude={"action_trace", "state_trace", "initial_state"}
    )
    header = {
        key: summary.pop(key) for key in ("episode_id", "task_name", "seed", "policy", "parameters")
    }
    yield {"event": "episode_started", "schema_version": _SCHEMA_VERSION, "data": header}
    yield {"event": "state", "data": record.initial_state.model_dump(mode="json")}
    for action in record.action_trace:
        yield {"event": "action", "data": action.model_dump(mode="json")}
        yield {"event": "state", "data": action.post_state.model_dump(mode="json")}
    yield {"event": "episode_finished", "data": summary}


def _publish(path: Path, payload: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent) as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)


class TraceStore:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.index_path = directory / "episodes.sqlite3"

    def path_for(self, episode_id: UUID) -> Path:
        return self.directory / "episodes" / f"{episode_id}.jsonl"

    def save(self, record: EpisodeRecord) -> Path:
        path = self.path_for(record.episode_id)
        payload = "".join(
            f"{json.dumps(event, allow_nan=False)}\n" for event in _events(record)
        ).encode("utf-8")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.index_path, timeout=10)) as connection, connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(_CREATE_EPISODES)
                connection.execute(_CREATE_TASK_SEED_INDEX)
                if path.exists():
                    if path.read_bytes() != payload:
                        raise TraceError(f"Conflicting evidence for episode {record.episode_id}.")
                else:
                    _publish(path, payload)
                connection.execute(
                    _INSERT_EPISODE,
                    (
                        str(record.episode_id),
                        record.task_name,
                        record.seed,
                        record.policy,
                        record.success,
                        record.failure_reason,
                        record.execution_time,
                        record.simulation_time,
                        json.dumps(record.evaluation.metrics),
                        str(path.relative_to(self.directory)),
                    ),
                )
        except (OSError, sqlite3.Error) as exc:
            raise TraceError(f"Could not persist episode {record.episode_id}: {exc}") from exc
        return path

    def load(self, episode_id: UUID) -> EpisodeRecord:
        path = self.path_for(episode_id)
        try:
            with path.open(encoding="utf-8") as stream:
                events = [json.loads(line) for line in stream]
            if len(events) < 3 or not all(isinstance(event, dict) for event in events):
                raise ValueError("Missing episode events.")
            start, *body, finish = events
            if start.get("event") != "episode_started" or finish.get("event") != "episode_finished":
                raise ValueError("Missing episode start or finish.")
            if start.get("schema_version") != _SCHEMA_VERSION:
                raise ValueError("Unsupported trace schema.")
            expected = ["state", *["action", "state"] * (len(body) // 2)]
            if [event.get("event") for event in body] != expected:
                raise ValueError("Expected initial state followed by action and state pairs.")
            record = EpisodeRecord.model_validate(
                {
                    **start["data"],
                    **finish["data"],
                    "initial_state": body[0]["data"],
                    "action_trace": [event["data"] for event in body[1::2]],
                    "state_trace": [event["data"] for event in body[::2]],
                }
            )
            if record.episode_id != episode_id:
                raise ValueError("Episode ID in evidence differs from its file name.")
            return record
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise TraceError(f"Could not load episode {episode_id}: {exc}") from exc
