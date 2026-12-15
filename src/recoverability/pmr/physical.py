"""Run a PMR condition using the native headless Panda world and independent scorer."""

import hashlib
import json
from collections.abc import Callable
from contextlib import ExitStack
from math import dist, hypot
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

import mujoco
import yaml

from recoverability.native.episode import _index
from recoverability.native.long_horizon.recording import (
    EpisodeBudget,
    Recorder,
    SceneRobot,
    append,
    to_json,
)
from recoverability.native.long_horizon.score import evaluate
from recoverability.native.long_horizon.specs import load_task_config, public_goal, setup
from recoverability.native.long_horizon.world import TabletopWorld
from recoverability.native.perception import png
from recoverability.native.program import ProgramError

SAMPLE_PERIOD_S = 0.35
_PUSH_FORCE_N = 1.45
_PUSH_SECONDS = 0.036
_SETTLE_SECONDS = 0.35

type ObservationHook = Callable[[dict], None]
type ExecuteCallback = Callable[["PhysicalRobot", dict], dict]


class _StudyRecorder(Recorder):
    def __init__(
        self,
        world: TabletopWorld,
        cfg: dict,
        out: Path,
        episode_id: str,
        stack: ExitStack,
        started: float,
        perturb: bool,
    ) -> None:
        super().__init__(world, cfg, out, episode_id, stack, started)
        trajectory = out / "trajectories" / episode_id
        self._timed_observations = stack.enter_context(
            (trajectory / "in_action_samples.jsonl").open("x")
        )
        self._disturbances = stack.enter_context((trajectory / "disturbances.jsonl").open("x"))
        self._active_action: str | None = None
        self._hook: ObservationHook | None = None
        self._hook_error: Exception | None = None
        self._next_observation = self.time_origin + SAMPLE_PERIOD_S
        self.sample_count = 0
        self.disturbance = {"requested": perturb, "applied": False, "close_attempts": 0}

    def set_hook(self, callback: ObservationHook | None) -> None:
        if callback is not None and not callable(callback):
            raise TypeError("The observation hook must be callable or None.")
        self._hook = callback

    def sample_world(self) -> None:
        self.sample_physics()
        if self._active_action is None:
            return
        now = float(self.world.data.time)
        if now + 1e-9 < self._next_observation:
            return
        while now + 1e-9 >= self._next_observation:
            self._next_observation += SAMPLE_PERIOD_S
        observation = self.capture()
        self.sample_count += 1
        append(
            self._timed_observations,
            {
                "ordinal": self.sample_count,
                "action_ordinal": self.action_count,
                "action": self._active_action,
                "sim_time": observation["sim_time"],
            },
        )
        self._timed_observations.flush()
        if self._hook is not None:
            try:
                self._hook(observation)
            except Exception as exc:
                # Leave the physical primitive running and deliver the error at its boundary.
                self._hook_error = exc
                self._hook = None

    def act(self, name: str, args: list, operation: Callable[..., Any]) -> Any:
        if self._active_action is not None:
            raise RuntimeError("An in-action sample hook cannot issue Robot actions.")

        def run(*values: Any) -> Any:
            self._active_action = name
            try:
                if name == "close_gripper":
                    self._maybe_push()
                return operation(*values)
            finally:
                self._active_action = None

        result = super().act(name, args, run)
        if self._hook_error is not None:
            cause, self._hook_error = self._hook_error, None
            raise RuntimeError(f"In-action sample hook failed after {name}: {cause}") from cause
        return result

    def _maybe_push(self) -> None:
        if not self.disturbance["requested"] or self.disturbance["applied"]:
            return
        self.disturbance["close_attempts"] += 1
        world = self.world
        before = world.oracle()
        tcp = before["tcp_xyz"]
        name, obj = min(before["objects"].items(), key=lambda item: dist(item[1]["position"], tcp))
        xyz = obj["position"]
        if (
            before["gripper_width"] < world.cube_size * 1.5
            or hypot(tcp[0] - xyz[0], tcp[1] - xyz[1]) > world.cube_size * 0.65
            or abs(tcp[2] - xyz[2]) > world.cube_size * 0.65
        ):
            return
        options = self._push_directions(name, before)
        if not options:
            return
        _, direction = max(options)
        self._apply_push(name, direction, before)

    def _push_directions(self, name: str, before: dict) -> list[tuple[float, int]]:
        world = self.world
        table = world.model.geom("tabletop")
        x, y, z = before["objects"][name]["position"]
        multiplier = 2 if before["objects"][name]["table_contact"] else 4
        travel = world.cube_size * multiplier
        y_min = float(table.pos[1] - table.size[1]) + world.cube_size * 0.75
        y_max = float(table.pos[1] + table.size[1]) - world.cube_size * 0.75
        options = []
        for direction in (-1, 1):
            endpoint = y + travel * direction
            if not y_min < endpoint < y_max:
                continue
            low, high = sorted((y, endpoint))
            clearance = min(
                (
                    hypot(
                        obj["position"][0] - x,
                        max(low - obj["position"][1], obj["position"][1] - high, 0.0),
                    )
                    for other, obj in before["objects"].items()
                    if other != name and abs(obj["position"][2] - z) < world.cube_size * 0.6
                ),
                default=2 * travel,
            )
            if clearance > world.cube_size * 1.2:
                options.append((clearance, direction))
        return options

    def _apply_push(self, name: str, direction: int, before: dict) -> None:
        world = self.world
        body = world.model.body(name).id
        sim_step = float(world.model.opt.timestep)
        steps = max(1, round(_PUSH_SECONDS / sim_step))
        wrench = world.data.xfrc_applied[body]
        if wrench.any():
            raise RuntimeError("The disturbance body already has an applied wrench.")
        started = {
            "event": "push_started",
            "action_ordinal": self.action_count,
            "target": name,
            "color": before["objects"][name]["color"],
            "sim_time": before["sim_time"],
            "force_world_n": [0.0, direction * _PUSH_FORCE_N, 0.0],
            "force_steps": steps,
            "force_duration_s": steps * sim_step,
            "settle_s": _SETTLE_SECONDS,
            "tcp_before_xyz": before["tcp_xyz"],
            "object_before": before["objects"][name],
            "supports_before": before["contacts"]["supports"],
        }
        self.disturbance.update(applied=True, target=name, color=started["color"])
        self.sample_physics()
        append(self._disturbances, started)
        self._disturbances.flush()
        self.keyframe("disturbance_before", {"action_ordinal": self.action_count})
        wrench[1] = direction * _PUSH_FORCE_N
        try:
            for _ in range(steps):
                world._step()
        finally:
            wrench[1] = 0.0
        self.sample_physics()
        force_end = float(world.data.time)
        world.wait(_SETTLE_SECONDS)
        self.sample_physics()
        after = world.oracle()
        pre = before["objects"][name]
        post = after["objects"][name]
        displacement = dist(pre["position"][:2], post["position"][:2])
        applicable = bool(
            displacement >= world.cube_size * 1.1
            and post["table_contact"]
            and not any(post["finger_contacts"])
            and hypot(*post["linvel"]) <= 0.03
            and hypot(*post["angvel"]) <= 0.45
        )
        ended = {
            "event": "push_finished",
            "action_ordinal": self.action_count,
            "target": name,
            "sim_time": after["sim_time"],
            "force_end_sim_time": force_end,
            "tcp_after_xyz": after["tcp_xyz"],
            "object_after": post,
            "supports_after": after["contacts"]["supports"],
            "displacement_xy_m": displacement,
            "qualified": applicable,
        }
        append(self._disturbances, ended)
        self._disturbances.flush()
        self.disturbance.update(started=started, ended=ended, qualified=applicable)
        self.keyframe("disturbance_after", {"action_ordinal": self.action_count})


class PhysicalRobot(SceneRobot):
    """Public Robot API plus hooks used by the trusted study runtime."""

    def __init__(self, recorder: _StudyRecorder, study_dir: Path) -> None:
        super().__init__(recorder)
        self.study_dir = study_dir
        self._study_recorder = recorder

    def set_sample_hook(self, callback: ObservationHook | None) -> None:
        self._study_recorder.set_hook(callback)

    def public_rgb_png(self) -> bytes:
        """Encode the current public front RGB frame for the trusted runtime."""
        return png(self._study_recorder.cameras.frame("front").rgb)


def _finish_episode(rec: _StudyRecorder, directory: Path, summary: dict) -> None:
    world = rec.world
    world.sampler = None
    summary.update(
        actions=rec.action_count,
        simulation_seconds=float(world.data.time) - rec.time_origin,
        last_phase=rec.phase_name,
        last_phase_details=rec.phase_fields,
        in_action_sample_count=rec.sample_count,
        disturbance=rec.disturbance,
        physics_warning_counts={
            mujoco.mjtWarning(i).name: int(count)
            for i, count in enumerate(world.data.warning.number)
        },
    )
    try:
        rec.sample_physics()
        rec.capture()
        if not summary["metrics"] and rec.history:
            partial = evaluate(rec.cfg, rec.history)
            summary["last_physical_verdict"] = partial["reason"]
            summary["metrics"] = partial["metrics"]
        rec.keyframe("final", {"status": summary["status"]})
        (directory / "final_state.json").write_text(to_json(world.oracle()))
        summary["tracking"] = rec.tracking.result()
    except Exception as exc:
        summary["final_capture_error"] = f"{type(exc).__name__}: {exc}"


def run_physical(
    task: str,
    seed: int,
    out: Path,
    execute_cb: ExecuteCallback,
    *,
    label: str,
    perturb: bool = False,
) -> dict:
    """Execute one trusted callback against the same native observation, physics, and scoring."""
    config = load_task_config(task)
    episode_id = uuid4().hex
    directory = out / "episodes" / episode_id
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "task.yaml").write_text(yaml.safe_dump(config, sort_keys=True))
    started = monotonic()
    summary = {
        "episode_id": episode_id,
        "task": task,
        "seed": seed,
        "policy": label,
        "execution_mode": "pmr_physical",
        "status": "environment_error",
        "success": None,
        "failure_reason": None,
        "runtime": None,
        "metrics": {},
        "disturbance": {"requested": perturb, "applied": False},
        "in_action_sample_period_s": SAMPLE_PERIOD_S,
        "mujoco_version": mujoco.__version__,
    }
    rec = None
    with ExitStack() as stack:
        try:
            world = stack.enter_context(
                TabletopWorld(task, seed, config, setup(config, seed), config["palette"])
            )
            rec = _StudyRecorder(world, config, out, episode_id, stack, started, perturb)
            rec.sample_physics()
            world.sampler = rec.sample_world
            initial = to_json(world.oracle())
            summary["initial_state_fingerprint"] = hashlib.sha256(initial.encode()).hexdigest()
            (directory / "initial_state.json").write_text(initial)
            (directory / "initial_observation.json").write_text(to_json(rec.capture()))
            rec.keyframe("initial", {})
            goal = public_goal(config)
            (directory / "public_goal.json").write_text(to_json(goal))

            summary["status"] = "execution_error"
            runtime = execute_cb(PhysicalRobot(rec, directory), goal)
            to_json(
                runtime
            )  # Check prior to storing, so malformed runtime data cannot erase proof.
            summary["runtime"] = runtime
            rec.check_budget()
            dwell = world.wait(config["final_dwell_s"])
            if not dwell["success"]:
                raise RuntimeError(dwell["message"])
            rec.sample_physics()
            rec.check_budget()
            summary["status"] = "evaluation_error"
            verdict = evaluate(config, rec.history)
            if verdict["reason"] in {"invalid_oracle_state", "invalid_oracle_history"}:
                raise RuntimeError("Incomplete oracle trajectory")
            summary.update(
                success=verdict["success"],
                status="success" if verdict["success"] else "task_failure",
                failure_reason=verdict["reason"],
                metrics=verdict["metrics"],
            )
        except EpisodeBudget as exc:
            summary.update(status="budget_exhausted", failure_reason=str(exc))
        except ProgramError as exc:
            summary.update(
                status="program_error",
                failure_reason=exc.code,
                detail=str(exc),
                execution=exc.record,
            )
        except Exception as exc:
            summary["failure_reason"] = f"{type(exc).__name__}: {exc}"
        finally:
            if rec is not None:
                _finish_episode(rec, directory, summary)
    summary["wall_seconds"] = monotonic() - started
    (directory / "episode.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    _index(out / "episodes", summary)
    return summary
