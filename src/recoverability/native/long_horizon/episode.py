"""Run and score one long-horizon episode, with separate policy and evaluator views."""

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from time import monotonic
from uuid import uuid4

import mujoco
import yaml

from ..episode import _index, _write_generation
from ..program import GenerationError, ProgramError, execute, generate
from .recording import EpisodeBudget, Recorder, SceneRobot, to_json
from .specs import public_goal, setup
from .world import TabletopWorld

POLICY_CONTRACT = """Write only a bounded Python policy body. All coordinates are world XYZ metres.
robot.observe() returns tcp_xyz, gripper_width, sim_time and objects. Each object is an
anonymous visual track with track_id, color, position, confidence, visibility and timestamp.
UNKNOWN tracks have position None. Use these observations to find the actual cubes.
Public target coordinates and bottom-to-top orders are in the objective. Distinguish two
same-color cubes by track_id. All goals require release, actual support and stability.
robot.move_to([x,y,z]) targets the midpoint of the two finger pads pointing vertically down;
close at the cube center. Lift vertically before lateral moves, clear other towers and check
movement receipts. Use robot.open_gripper(), robot.close_gripper() and robot.wait(seconds)
(0 < seconds <= 1). Reobserve after each placement. Allowed: local assignment, indexing,
arithmetic, comparisons, if/else, bounded for loops, range/abs/min/max/round/len.
No imports, function definitions or host access. Do not access the oracle."""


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
    from .score import evaluate

    episode_id = uuid4().hex
    directory = out / "episodes" / episode_id
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "task.yaml").write_text(yaml.safe_dump(config, sort_keys=True))
    started = monotonic()
    summary = dict(
        episode_id=episode_id,
        task=task,
        seed=seed,
        policy=policy,
        success=None,
        failure_reason=None,
        status="environment_error",
        metrics={},
        model_usage={"llm_calls": 0},
        mujoco_version=mujoco.__version__,
    )
    rec = None
    with ExitStack() as stack:
        try:
            if config["task"] != task:
                raise ValueError("Task name and configuration differ")
            layout = setup(config, seed)
            world = stack.enter_context(
                TabletopWorld(task, seed, config, layout, config["palette"])
            )
            rec = Recorder(world, config, out, episode_id, stack, started)
            rec.sample_physics()
            world.sampler = rec.sample_physics
            initial = world.oracle()
            summary["initial_state_fingerprint"] = hashlib.sha256(
                to_json(initial).encode()
            ).hexdigest()
            (directory / "initial_state.json").write_text(to_json(initial))
            (directory / "initial_observation.json").write_text(to_json(rec.capture()))
            rec.keyframe("initial", {})
            robot = SceneRobot(rec)
            goal = public_goal(config)
            (directory / "public_goal.json").write_text(to_json(goal))
            summary["status"] = "execution_error"
            if policy == "baseline":
                from .baseline import run_baseline

                summary["baseline_result"] = run_baseline(robot, task, goal)
            elif policy == "astra":
                summary["status"] = "provider_error"
                record = generate(
                    task,
                    config["instruction"] + "\n" + to_json(goal),
                    (rec.frames / "000.png").read_bytes(),
                    provider_cfg or {},
                    api_key,
                    policy_contract=POLICY_CONTRACT,
                )
                summary["model_usage"] = _write_generation(directory, record)
                summary["status"] = "program_error"
                summary["execution"] = execute(
                    record["program"],
                    robot,
                    max_seconds=config["wall_seconds"],
                    max_calls=config["max_actions"],
                )
            elif policy == "deepseek":
                raise GenerationError(
                    "unsupported_model_modality",
                    "deepseek-v4-pro is incompatible with the RGB protocol.",
                )
            else:
                raise ValueError(f"Unknown policy {policy}")
            # Observe an uninterrupted final dwell even when the policy returns early.
            # The hand holds its existing actuator targets and the evaluator checks release.
            rec.check_budget()
            dwell = world.wait(config["final_dwell_s"])
            if not dwell["success"]:
                raise RuntimeError(dwell["message"])
            rec.sample_physics()
            rec.check_budget()
            summary["status"] = "evaluation_error"
            verdict = evaluate(config, rec.history)
            if verdict.get("reason") in {"invalid_oracle_state", "invalid_oracle_history"}:
                raise RuntimeError("Incomplete oracle trajectory")
            summary.update(
                success=verdict["success"],
                metrics=verdict["metrics"],
                status="success" if verdict["success"] else "task_failure",
                failure_reason=verdict["reason"],
            )
        except EpisodeBudget as exc:
            summary.update(status="budget_exhausted", failure_reason=str(exc))
        except GenerationError as exc:
            if exc.record:
                summary["model_usage"] = _write_generation(directory, exc.record)
            status = (
                "incompatible" if exc.code == "unsupported_model_modality" else "provider_error"
            )
            summary.update(status=status, failure_reason=exc.code)
        except ProgramError as exc:
            summary.update(status="program_error", failure_reason=exc.code, detail=str(exc))
        except Exception as exc:
            summary["failure_reason"] = f"{type(exc).__name__}: {exc}"
        finally:
            if rec is not None:
                rec.world.sampler = None
                summary["last_phase_details"] = rec.phase_fields
                summary["physics_warning_counts"] = {
                    mujoco.mjtWarning(i).name: int(count)
                    for i, count in enumerate(rec.world.data.warning.number)
                }
                summary.update(
                    actions=rec.action_count,
                    last_phase=rec.phase_name,
                    simulation_seconds=float(rec.world.data.time) - rec.time_origin,
                )
                try:
                    rec.sample_physics()
                    rec.capture()
                    if not summary["metrics"] and rec.history:
                        partial = evaluate(config, rec.history)
                        summary["metrics"] = partial["metrics"]
                        summary["last_physical_verdict"] = partial["reason"]
                    rec.keyframe("final", {"status": summary["status"]})
                    (directory / "final_state.json").write_text(to_json(rec.world.oracle()))
                    summary["tracking"] = rec.tracking.result()
                except Exception as exc:
                    summary["final_capture_error"] = f"{type(exc).__name__}: {exc}"
    summary["wall_seconds"] = monotonic() - started
    (directory / "episode.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    _index(out / "episodes", summary)
    return summary
