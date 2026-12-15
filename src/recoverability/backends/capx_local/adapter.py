"""Run one local episode or a physics qualification, retaining action-boundary evidence."""

import hashlib
import json
import math
import time
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

from recoverability.backends.capx_local.environment import (
    CONTROLLER_PATH,
    LocalBackendUnavailable,
    LocalEnvironment,
)
from recoverability.backends.capx_local.runtime_bridge import (
    METHODS,
    BudgetExceeded,
    PolicyError,
    ProgramRunner,
)
from recoverability.backends.capx_local.task_registry import get_task
from recoverability.providers import LLMMessage


def save(path: Path, data: Any) -> None:
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2, default=str))
    temp.replace(path)


def fingerprint(data: object) -> str:
    packed = json.dumps(data, allow_nan=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(packed.encode()).hexdigest()


QUALIFICATION = """q = robot.observe()["joint_positions"]
q[0] = q[0] + 0.045
robot.move_to_joints(q)
robot.close_gripper()
robot.open_gripper()
"""

INSTRUCTIONS = """Return an executable Python policy body. Omit Markdown, imports, and functions.
The attached initial RGB image is from the simulated Panda camera. Observe proprioception with
robot.observe(): a dict containing joint_positions (7 radians), joint_velocities, eef_position
(world XYZ metres), eef_quaternion_xyzw, gripper_joint_positions, sim_time. Command joint angles
with robot.move_to_joints(q, tolerance=0.02, max_steps=100). Use robot.open_gripper(),
robot.close_gripper(), or robot.wait(seconds) for 0 < seconds <= 1. Each motion returns a dict
with success, error_code, steps and observation. Use only numeric list literals, scalar arithmetic
(+ - * / %), indexing, assignment (including q[0]=...), simple comparisons, if/else, for i in
range(n), abs, min, max, round and len. Up to 128 iterations per loop. 
The harness measures success independently. Solve the task with the original controls."""


IK_INSTRUCTIONS = """The local CaP-X PyRoKi solver is enabled.
robot.observe()["hand_pose_base_wxyz_xyz"]
returns the orientation WXYZ and position XYZ in metres of panda_hand in the robot base frame.
robot.solve_ik(target_pose_wxyz_xyz, prev_cfg=None) accepts that same seven-element pose and
optionally an eight-element previous configuration, and returns eight values. Move by passing the
first seven arm angles as [q[0], q[1], q[2], q[3], q[4], q[5], q[6]] to robot.move_to_joints.
The solver alone does not move the arm. The last configuration element is a finger joint."""


def run_one(
    root: Path,
    directory: Path,
    task_name: str,
    provider_name: str,
    seed: int,
    *,
    pyroki: bool = False,
    replay_from: Path | None = None,
) -> dict:
    from recoverability.backends.capx_local.providers import (
        CappedProvider,
        EpisodeBudget,
        ImageAttachment,
        ImageLLMRequest,
        ProviderCallError,
        load_provider_credentials,
        load_provider_profiles,
    )

    diagnostic = provider_name == "physics"
    started = time.monotonic()
    record = {
        "episode_id": str(uuid4()),
        "kind": "physics_qualification" if diagnostic else "model",
        "task": task_name,
        "provider": None if diagnostic else provider_name,
        "model": None,
        "seed": seed,
        "pyroki_enabled": pyroki,
        "robot_api_call_limit": None,
        "initial_state_fingerprint": None,
        "served_model": None,
        "api_cost_is_upper_bound": None,
        "generated_program": None,
        "program_hash": None,
        "llm_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_tokens": 0,
        "api_cost_usd": 0,
        "generation_latency": 0,
        "execution_time": 0,
        "action_trace": "trace.jsonl",
        "state_trace": "trace.jsonl",
        "action_count": 0,
        "physical_actions": 0,
        "control_steps": 0,
        "official_success": None,
        "official_score": None,
        "status": "initializing",
        "failure_reason": None,
    }
    source = root / "capx_local/vendor-nov06"
    if replay_from is not None:
        record["kind"] = "policy_replay"
    stage = "environment_initialization"
    trace_file = directory / "trace.jsonl"
    trace_file.touch(exist_ok=False)
    save(directory / "summary.json", record)

    def event(kind: str, **values: Any) -> None:
        with trace_file.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"event": kind, **values}, allow_nan=False) + "\n")

    try:
        record["source"] = json.loads((source / "source-manifest.json").read_text())
        task_yaml = source / "env_configs" / task_name / f"franka_robosuite_{task_name}.yaml"
        record["task_config_sha256"] = hashlib.sha256(task_yaml.read_bytes()).hexdigest()
        record["controller_config_sha256"] = hashlib.sha256(
            (source / CONTROLLER_PATH).read_bytes()
        ).hexdigest()
        with LocalEnvironment(task_name, source, seed, pyroki=pyroki) as env:
            initial = env.snapshot()
            record["initial_state_fingerprint"] = fingerprint(initial)
            event("initial_state", state=initial, public=env.robot.observe())
            image = env.image_png()
            (directory / "initial.png").write_bytes(image)
            record["initial_image_sha256"] = hashlib.sha256(image).hexdigest()
            initial_score = env.evaluate()
            event("initial_evaluation", score=initial_score)
            if replay_from is not None:
                stage = "replay_input_error"
                original = json.loads((replay_from / "summary.json").read_text())
                program_bytes = (replay_from / "policy.py").read_bytes()
                program = program_bytes.decode("utf-8")
                record.update(
                    model=original["model"],
                    replay_source_episode_id=original["episode_id"],
                    replay_source_batch=replay_from.parent.name,
                )
                for field in (
                    "task",
                    "provider",
                    "seed",
                    "pyroki_enabled",
                    "source",
                    "task_config_sha256",
                    "controller_config_sha256",
                    "initial_state_fingerprint",
                    "initial_image_sha256",
                ):
                    if original[field] != record[field]:
                        raise ValueError(f"Replay input mismatch: {field}")
                if (
                    original["kind"] != "model"
                    or hashlib.sha256(program_bytes).hexdigest() != original["program_hash"]
                    or program != original["generated_program"]
                ):
                    raise ValueError("Archived model program failed its integrity check")
                record["generated_program"] = program
            elif diagnostic:
                program = QUALIFICATION
                if pyroki:
                    program += (
                        'pose = robot.observe()["hand_pose_base_wxyz_xyz"]\n'
                        "pose[6] = pose[6] + 0.025\n"
                        "q = robot.solve_ik(pose)\n"
                        "robot.move_to_joints([q[0], q[1], q[2], q[3], q[4], q[5], q[6]], "
                        "tolerance=0.005)\n"
                    )
            else:
                stage = "api_error"
                profiles = load_provider_profiles(root / "capx_local/providers.local.json")
                settings = profiles[provider_name]
                keys = load_provider_credentials(root / ".env")
                budget = EpisodeBudget(
                    max_calls=1,
                    max_tokens=settings.max_input_tokens + settings.max_output_tokens,
                    max_cost_usd=Decimal("2"),
                )
                model = CappedProvider(provider_name, settings, keys[provider_name], budget)
                record["model"] = settings.model
                if model.preflight().model_available is not True:
                    raise RuntimeError("Live model discovery required")
                prompt = INSTRUCTIONS + ("\n" + IK_INSTRUCTIONS if pyroki else "")
                prompt += "\nObjective: " + get_task(task_name).objective
                prompt += "\nInitial robot observation: " + json.dumps(env.robot.observe())
                (directory / "prompt.txt").write_text(prompt)
                request = ImageLLMRequest(
                    model=settings.model,
                    messages=(LLMMessage(role="user", text=prompt),),
                    timeout_seconds=settings.timeout_seconds,
                    max_output_tokens=settings.max_output_tokens,
                    images=(ImageAttachment(data=image, media_type="image/png"),),
                )
                save(directory / "model-config.json", settings.model_dump(mode="json"))
                record.update(
                    status="provider_request",
                    llm_calls=None,
                    api_cost_usd=None,
                    input_tokens=None,
                    output_tokens=None,
                    cached_tokens=None,
                )
                save(directory / "summary.json", record)
                response = model.complete(request)
                save(directory / "response.json", response.raw_response)
                program = response.text
                usage = response.generation.usage
                raw_usage = response.raw_response.get("usage") or {}
                record.update(
                    llm_calls=1,
                    served_model=response.raw_response.get("model"),
                    api_cost_is_upper_bound=response.cost_is_upper_bound,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    api_cost_usd=float(response.cost_usd),
                    generation_latency=response.latency_seconds,
                    cached_tokens=raw_usage.get(
                        "prompt_cache_hit_tokens",
                        (raw_usage.get("input_tokens_details") or {}).get("cached_tokens", 0),
                    ),
                    generated_program=program,
                )
            (directory / "policy.py").write_text(program)
            record["program_hash"] = hashlib.sha256(program.encode()).hexdigest()
            record["status"] = "executing"
            save(directory / "summary.json", record)
            action_failed = False
            last_ik_target = None

            def dispatch(name: str, args: list, kwargs: dict) -> Any:
                nonlocal action_failed, last_ik_target
                record["action_count"] += 1
                index = record["action_count"]
                event(
                    "action_start",
                    index=index,
                    name=name,
                    args=args,
                    kwargs=kwargs,
                    pre_state=env.snapshot(),
                )
                try:
                    result = getattr(env.robot, name)(*args, **kwargs)
                except Exception as exc:
                    event(
                        "action_error", index=index, error=type(exc).__name__, state=env.snapshot()
                    )
                    if name == "solve_ik" and isinstance(exc, RuntimeError):
                        raise LocalBackendUnavailable(str(exc)) from exc
                    if isinstance(exc, (TypeError, ValueError)):
                        raise PolicyError(
                            f"{name}: invalid arguments ({type(exc).__name__})"
                        ) from exc
                    raise
                event("action_result", index=index, result=result, post_state=env.snapshot())
                if name == "solve_ik":
                    last_ik_target = list(args[0] if args else kwargs["target_pose_wxyz_xyz"])
                if name in {"move_to_joints", "wait", "open_gripper", "close_gripper"}:
                    record["physical_actions"] += 1
                    record["control_steps"] += result["steps"]
                    action_failed |= not result["success"]
                    if result.get("error_code") == "episode_timeout":
                        raise BudgetExceeded("Task control-step budget exhausted")
                return result

            stage = "physical_execution_failure"
            tick = time.monotonic()
            execution_error = None
            try:
                ProgramRunner(dispatch, METHODS | {"solve_ik"} if pyroki else METHODS).run(program)
            except (PolicyError, BudgetExceeded) as exc:
                execution_error = exc
            finally:
                record["execution_time"] = time.monotonic() - tick
            final = env.snapshot()
            score = env.evaluate()
            event("final_state", state=final, score=score)
            (directory / "final.png").write_bytes(env.image_png())
            record.update(
                official_success=score["success"],
                official_score=score["native_reward"],
                score_details=score,
            )
            if execution_error is not None:
                record["status"] = (
                    "budget_exhausted"
                    if isinstance(execution_error, BudgetExceeded)
                    else "policy_failure"
                )
                record["failure_reason"] = str(execution_error)
            elif diagnostic:
                # Prove dynamics and image input, even when the official task remains unsolved.
                record["qpos_displacement"] = math.dist(
                    initial["physics"]["qpos"], final["physics"]["qpos"]
                )
                record["arm_joint_displacement_rad"] = math.dist(
                    initial["robot"]["joint_positions"], final["robot"]["joint_positions"]
                )
                if pyroki:
                    measured = final["robot"]["hand_pose_base_wxyz_xyz"]
                    if last_ik_target is None:
                        raise RuntimeError("Qualification did not call local PyRoKi")
                    record["hand_target_base_wxyz_xyz"] = last_ik_target
                    record["hand_position_error_m"] = math.dist(measured[4:], last_ik_target[4:])
                    dot = abs(
                        sum(a * b for a, b in zip(measured[:4], last_ik_target[:4], strict=True))
                    )
                    record["hand_orientation_error_rad"] = 2 * math.acos(min(1.0, dot))
                    if (
                        record["hand_position_error_m"] > 0.012
                        or record["hand_orientation_error_rad"] > 0.04
                    ):
                        raise RuntimeError("Native IK/joint qualification missed the hand pose")
                if (
                    record["arm_joint_displacement_rad"] <= 1e-5
                    or action_failed
                    or record["qpos_displacement"] <= 1e-5
                    or record["control_steps"] < 1
                ):
                    raise RuntimeError("Qualification did not demonstrate the requested movement")
                record["status"] = "physics_qualified"
            elif score["success"]:
                record["status"] = "success"
            else:
                record["status"] = (
                    "physical_execution_failure" if action_failed else "policy_failure"
                )
                record["failure_reason"] = "Official CaP-X task predicate returned false."
    except ProviderCallError as exc:
        if exc.raw_response:
            save(directory / "response.json", exc.raw_response)
        attempted = exc.generation_attempted
        record.update(
            status="budget_exhausted" if exc.phase == "budget" else "api_error",
            failure_reason=exc.code,
            generation_latency=exc.latency_seconds,
            llm_calls=int(attempted),
            api_cost_usd=exc.cost_usd if attempted else 0,
            api_cost_is_upper_bound=exc.cost_is_upper_bound,
            served_model=(exc.raw_response or {}).get("model"),
            input_tokens=exc.usage.input_tokens if exc.usage else (None if attempted else 0),
            output_tokens=exc.usage.output_tokens if exc.usage else (None if attempted else 0),
        )
    except (PolicyError, BudgetExceeded) as exc:
        record.update(
            status="budget_exhausted" if isinstance(exc, BudgetExceeded) else "policy_failure",
            failure_reason=str(exc),
        )
    except LocalBackendUnavailable as exc:
        record.update(status="dependency_incompatible", failure_reason=str(exc))
    except ImportError as exc:
        record.update(status="dependency_incompatible", failure_reason=f"missing {exc.name}")
    except Exception as exc:
        message = type(exc).__name__ if stage == "api_error" else f"{type(exc).__name__}: {exc}"
        record.update(status=stage, failure_reason=message)
    record["wall_clock"] = time.monotonic() - started
    save(directory / "summary.json", record)
    return record
