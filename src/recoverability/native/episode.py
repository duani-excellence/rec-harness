"""Execution, independent scoring and durable per-action evidence for native tasks."""

import hashlib
import inspect
import json
import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

import mujoco
import yaml

from .perception import Cameras, png
from .physics import NativeWorld
from .program import GenerationError, ProgramError, execute, generate
from .tasks import evaluate, get_task, run_baseline


def _encode(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class EpisodeTrace:
    def __init__(self, directory: Path):
        self.directory = directory
        self.stream = (directory / "trace.jsonl").open("x", encoding="utf-8")
        self.actions = 0

    def write(self, kind: str, **payload: Any) -> None:
        self.stream.write(_encode({"event": kind, **payload}) + "\n")
        self.stream.flush()

    def close(self) -> None:
        self.stream.close()


class Robot:
    """Public policy actions. Only the recorder sees the independent physical snapshots."""

    def __init__(self, world: NativeWorld, sensors: Cameras, trace: EpisodeTrace, deadline: float):
        self._world, self._sensors, self._trace = world, sensors, trace
        self._deadline = deadline

    def _call(self, name: str, args: list[Any], operation: Callable[..., Any]) -> Any:
        if monotonic() >= self._deadline:
            raise TimeoutError("Episode wall-clock budget exhausted")
        start = monotonic()
        pre = self._world.oracle()
        action_id = uuid4().hex
        self._trace.write(
            "action_started", action_id=action_id, action_name=name, arguments=args, pre_state=pre
        )
        self._trace.actions += 1
        try:
            result = operation(*args)
        except Exception as exc:
            self._trace.write(
                "action_error",
                action_id=action_id,
                error_type=type(exc).__name__,
                message=str(exc),
                post_state=self._world.oracle(),
            )
            raise
        self._trace.write(
            "action_finished",
            action_id=action_id,
            result=result,
            duration=monotonic() - start,
            post_state=self._world.oracle(),
        )
        return result

    def observe(self) -> dict:
        return self._call("observe", [], self._world.observe)

    def locate(self, color: str) -> list[float] | None:
        return self._call("locate", [color], self._sensors.locate)

    def move_to(self, xyz: list[float]) -> dict:
        return self._call("move_to", [xyz], self._world.move_to)

    def open_gripper(self) -> dict:
        return self._call("open_gripper", [], lambda: self._world.grip(True))

    def close_gripper(self) -> dict:
        return self._call("close_gripper", [], lambda: self._world.grip(False))

    def wait(self, seconds: float) -> dict:
        return self._call("wait", [seconds], self._world.wait)

    def note(self, event: str, **fields: Any) -> None:
        self._trace.write("policy_event", name=event, **fields)


def _index(out: Path, summary: dict) -> None:
    with closing(sqlite3.connect(out / "episodes.sqlite3", timeout=15)) as conn, conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS episodes
            (episode_id TEXT PRIMARY KEY, task TEXT, seed INTEGER, policy TEXT, status TEXT,
             success INTEGER, failure_reason TEXT, summary_path TEXT, metrics_json TEXT)""")
        cols = ("episode_id", "task", "seed", "policy", "status", "success", "failure_reason")
        vals = [summary.get(k) for k in cols]
        conn.execute(
            "INSERT INTO episodes VALUES(?,?,?,?,?,?,?,?,?)",
            (*vals, f"{summary['episode_id']}/episode.json", _encode(summary["metrics"])),
        )


def load_key(dotenv: Path) -> str:
    # A process environment setting takes precedence over the explicitly selected file.
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    if dotenv.is_file():
        for line in dotenv.read_text().splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() in ("OPENAI_API_KEY", "export OPENAI_API_KEY"):
                return value.strip().strip("\042\047")
    return ""


def _write_generation(directory: Path, record: dict) -> dict:
    raw = record.get("raw_response")
    if raw is not None:
        (directory / "response.json").write_text(_encode(raw))
    program = record.get("program")
    if isinstance(program, str):
        (directory / "policy.py").write_bytes(program.encode())
    if isinstance(record.get("prompt"), str):
        (directory / "prompt.txt").write_text(record["prompt"])
    metrics = {k: v for k, v in record.items() if k not in ("program", "raw_response", "prompt")}
    if isinstance(program, str):
        metrics["program_sha256"] = _sha(program.encode())
    return metrics


def run_episode(
    task: str,
    seed: int,
    policy: str,
    config: dict,
    out: Path,
    *,
    provider_cfg: dict | None = None,
    api_key: str = "",
) -> dict:
    from .long_horizon.specs import TASK_NAMES as long_tasks

    if task in long_tasks:
        from .long_horizon.episode import run_episode as run_long_episode

        return run_long_episode(
            task, seed, policy, config, out, provider_cfg=provider_cfg, api_key=api_key
        )
    spec = get_task(task)
    if policy not in ("baseline", "astra"):
        raise ValueError(f"Unknown policy {policy}")
    episode_id = uuid4().hex
    directory = out / episode_id
    directory.mkdir(parents=True, exist_ok=False)
    trace = EpisodeTrace(directory)
    started = monotonic()
    deadline = started + config.get("wall_time_seconds", 1800)
    world = None
    summary = dict(
        episode_id=episode_id,
        task=task,
        seed=seed,
        policy=policy,
        success=None,
        failure_reason=None,
        metrics={},
        model_usage={"llm_calls": 0},
        mujoco_version=mujoco.__version__,
        status="environment_error",
    )
    (directory / "settings.yaml").write_text(yaml.safe_dump(config, sort_keys=True))
    trace.write("episode_started", episode_id=episode_id, task=task, seed=seed, policy=policy)
    try:
        world = NativeWorld(task, seed, config)
        cameras = Cameras(world.model, world.data, config, config["cube_size"])
        robot = Robot(world, cameras, trace, deadline)
        initial = world.oracle()
        summary["initial_state_fingerprint"] = _sha(_encode(initial).encode())
        trace.write("initial_state", state=initial)
        camera_name = "front"
        initial_png = png(cameras.frame(camera_name).rgb)
        (directory / "initial.png").write_bytes(initial_png)
        summary["initial_image_sha256"] = _sha(initial_png)
        execution_started = monotonic()
        if policy == "baseline":
            source_file = Path(inspect.getfile(run_baseline))
            summary["baseline_module_sha256"] = _sha(source_file.read_bytes())
            summary["status"] = "execution_error"
            summary["baseline_result"] = run_baseline(robot, task, config)
        else:
            summary["status"] = "provider_error"
            if not api_key:
                raise ValueError("OPENAI_API_KEY is missing")
            if provider_cfg is None:
                raise ValueError("Astra provider settings missing")
            allowed = {
                "model",
                "provider",
                "reasoning_effort",
                "image_detail",
                "max_input_tokens",
                "max_output_tokens",
                "max_retries",
                "timeout_seconds",
                "max_cost_usd",
                "input_usd_per_million",
                "output_usd_per_million",
                "cache_write_usd_per_million",
                "cached_input_usd_per_million",
            }
            saved_cfg = {k: provider_cfg[k] for k in allowed if k in provider_cfg}
            (directory / "provider.yaml").write_text(yaml.safe_dump(saved_cfg, sort_keys=True))
            instruction = (
                f"{spec.instruction} The tabletop is at world z={config['table_height']} metres "
                f"and the cubes have side length {config['cube_size']} metres."
            )
            record = generate(task, instruction, initial_png, provider_cfg, api_key)
            summary["model_usage"] = _write_generation(directory, record)
            summary["status"] = "program_error"
            execution_started = monotonic()
            summary["execution"] = execute(
                record["program"],
                robot,
                max_seconds=max(0.0, deadline - monotonic()),
                max_calls=config.get("program_call_budget"),
            )
        summary["execution_seconds"] = monotonic() - execution_started
        if monotonic() > deadline:
            raise TimeoutError("Episode wall-clock budget exhausted")
        summary["status"] = "evaluation_error"
        final = world.oracle()
        trace.write("final_state", state=final)
        (directory / "final.png").write_bytes(png(cameras.frame(camera_name).rgb))
        result = evaluate(task, initial, final, config)
        if result["reason"] == "invalid_oracle_state":
            raise ValueError("Evaluator received an incomplete physical snapshot")
        summary.update(
            success=result["success"],
            metrics=result["metrics"],
            failure_reason=None if result["success"] else result["reason"],
            status="success" if result["success"] else "task_failure",
        )
    except GenerationError as exc:
        summary["model_usage"] = _write_generation(directory, exc.record)
        category = (
            "budget_exhausted"
            if exc.code in {"input_budget", "cost_budget", "usage_exceeds_reservation"}
            else "provider_error"
        )
        summary.update(status=category, failure_reason=exc.code)
    except ProgramError as exc:
        status = {
            "program_timeout": "timeout",
            "language_budget": "budget_exhausted",
            "action_budget": "budget_exhausted",
            "loop_budget": "budget_exhausted",
            "robot_runtime_error": "execution_error",
        }.get(exc.code, "program_error")
        summary.update(
            status=status, failure_reason=exc.code, detail=str(exc), execution=exc.record
        )
    except TimeoutError as exc:
        summary.update(status="timeout", failure_reason=str(exc))
    except Exception as exc:
        summary["failure_reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        if world is not None:
            try:
                if summary["success"] is None:
                    trace.write("last_available_state", state=world.oracle())
            except (RuntimeError, ValueError, FloatingPointError) as exc:
                trace.write("state_unavailable", error=type(exc).__name__)
            finally:
                world.close()
        summary.update(wall_seconds=monotonic() - started, actions=trace.actions)
        trace.write("episode_finished", **summary)
        trace.close()
        (directory / "episode.json").write_text(_encode(summary) + "\n")
        _index(out, summary)
    return summary
