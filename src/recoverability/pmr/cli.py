"""Generate or run frozen three-program bundles on the Mac native harness."""

import argparse
import hashlib
import json
from pathlib import Path

from recoverability.native import astra
from recoverability.native.long_horizon.specs import load_task_config, public_goal

from .contract import CONTRACT
from .generation import generate_programs

PROJECT = Path(astra.__file__).resolve().parents[3]
SETTINGS = {
    "max_output_tokens": 10000,
    "reasoning_effort": "medium",
    "timeout_seconds": 165,
}
ROLES = ("policy", "monitor", "recovery")


def generate(task: str, seed: int, out: Path) -> None:
    cfg = load_task_config(task)
    reference = PROJECT / "runs/long_horizon_acceptance"
    match = [
        e
        for p in (reference / "episodes").glob("*/episode.json")
        if (e := json.loads(p.read_bytes()))["task"] == task and e["seed"] == seed
    ]
    if len(match) != 1:
        raise ValueError("Need one verified baseline initial frame.")
    initial = match[0]
    uid = initial["episode_id"]
    result = generate_programs(
        task=task,
        instruction=cfg["instruction"],
        public_goal=public_goal(cfg),
        initial_image_png=(reference / "frames" / uid / "000.png").read_bytes(),
        contract=CONTRACT,
        output_directory=out,
        env_file=PROJECT / ".env",
        provider_config=SETTINGS,
    )
    (out / "initial_reference.json").write_text(
        json.dumps(
            {k: initial[k] for k in ("episode_id", "seed", "task", "initial_state_fingerprint")},
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(result["model_usage"], default=str), flush=True)


def run(
    task: str, seed: int, bundle: Path, out: Path, mode: str, perturb: bool, extra: bool
) -> dict:
    from .physical import run_physical
    from .runtime import Limits, Session

    cfg = load_task_config(task)
    programs = {r: (bundle / (r + ".py")).read_bytes().decode("utf-8") for r in ROLES}
    shas = {r: hashlib.sha256(s.encode()).hexdigest() for r, s in programs.items()}
    ref = json.loads((bundle / "initial_reference.json").read_bytes())
    if ref["task"] != task:
        raise ValueError("Task bundle mismatch")

    def callback(robot, goal):
        def replan(evidence, n):
            # No evaluator or internal state is serialized into the generation request.
            instruction = (
                cfg["instruction"] + "\nThis is a new generation following a recovery request."
                " Use the current public evidence: "
                + json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))
            )
            output = generate_programs(
                task=task,
                instruction=instruction,
                public_goal=goal,
                initial_image_png=robot.public_rgb_png(),
                contract=CONTRACT,
                output_directory=robot.study_dir / f"extra_{n}",
                env_file=PROJECT / ".env",
                provider_config=SETTINGS,
            )
            return output["programs"]

        first = (
            robot.study_dir.parents[1] / "frames" / robot.study_dir.name / "000.png"
        ).read_bytes()
        if seed == ref["seed"] and first != (bundle / "initial_rgb.png").read_bytes():
            raise ValueError("Initial camera frame differs from generation input")
        with (robot.study_dir / "runtime.jsonl").open("x") as events:
            session = Session(
                programs,
                robot,
                goal,
                mode,
                events,
                limits=Limits(extra_generations=int(extra)),
                regenerate=replan if extra else None,
            )
            return session.run() | {"program_sha256": shas, "bundle": bundle.name}

    e = run_physical(task, seed, out, callback, label=mode, perturb=perturb)
    r = e.get("runtime") or {}
    print(
        json.dumps(
            {
                "id": e["episode_id"],
                "task": task,
                "mode": mode,
                "challenge": perturb,
                "oracle": e["success"],
                "progress": e["metrics"].get("subgoals_completed"),
                "status": r.get("status"),
                "reason": e["failure_reason"],
                "detail": r.get("detail"),
                "actions": e.get("actions"),
                "grants": r.get("recoveries"),
            }
        ),
        flush=True,
    )
    return e


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="verb", required=True)
    g = sub.add_parser("generate")
    r = sub.add_parser("run")
    for p in (g, r):
        p.add_argument(
            "task",
            choices=[
                "multi_object_sorting",
                "ordered_tower",
                "multi_object_rearrangement",
            ],
        )
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--bundle", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--mode", choices=["policy_only", "shadow", "active"], required=True)
    r.add_argument("--perturb", action="store_true")
    r.add_argument("--allow-one-escalation", action="store_true")
    args = parser.parse_args()
    if args.verb == "generate":
        generate(args.task, args.seed, args.bundle)
    else:
        run(
            args.task,
            args.seed,
            args.bundle,
            args.out,
            args.mode,
            args.perturb,
            args.allow_one_escalation,
        )


if __name__ == "__main__":
    main()
