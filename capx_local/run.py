"""Local CaP-X qualification and paired, no-retry pilot."""

import argparse
import json
import sqlite3
import subprocess
import sys
import time
import uuid
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.dont_write_bytecode = True

from recoverability.backends.capx_local.adapter import run_one, save  # noqa: E402
from recoverability.backends.capx_local.provider_config import ProviderName  # noqa: E402
from recoverability.backends.capx_local.providers import (  # noqa: E402
    CappedProvider,
    EpisodeBudget,
    load_provider_credentials,
    load_provider_profiles,
)
from recoverability.backends.capx_local.task_registry import TASK_NAMES  # noqa: E402

PILOT_PROVIDERS: tuple[ProviderName, ...] = ("openai", "deepseek")


def preflight(
    *, providers: tuple[ProviderName, ...] = PILOT_PROVIDERS, tasks: tuple[str, ...] = TASK_NAMES
) -> dict:
    keys_file = ROOT / ".env"
    config_file = ROOT / "capx_local/providers.local.json"
    result = {
        "profile_path": str(config_file),
        "credentials_path": str(keys_file),
        "ready": False,
        "models": {},
        "providers": list(providers),
        "tasks": list(tasks),
        "generation_calls": 0,
    }
    if not config_file.is_file():
        result["reason"] = "Missing provider model configuration."
        return result
    profiles = load_provider_profiles(config_file)
    result["models"] = {name: profiles[name].model for name in providers if name in profiles}
    missing_profiles = [name for name in providers if name not in profiles]
    if missing_profiles:
        result["reason"] = f"Missing model profiles for {', '.join(missing_profiles)}."
        return result
    unsupported_images = {
        name: profiles[name].model for name in providers if not profiles[name].supports_images
    }
    if unsupported_images:
        models = ", ".join(f"{name}/{model}" for name, model in unsupported_images.items())
        result["incompatible_models"] = unsupported_images
        result["reason"] = (
            "The selected CaP-X tasks require camera images. "
            f"{models} declares supports_images=false."
        )
        return result
    keys = load_provider_credentials(keys_file) if keys_file.exists() else {}
    missing = [name for name in providers if name not in keys]
    result["missing_credentials"] = missing
    if missing:
        result["reason"] = "Missing local API credentials."
        return result
    for name in providers:
        profile = profiles[name]
        budget = EpisodeBudget(
            max_calls=1,
            max_tokens=profile.max_input_tokens + profile.max_output_tokens,
            max_cost_usd=Decimal("2"),
        )
        check = CappedProvider(name, profile, keys[name], budget).preflight()
        if check.model_available is not True:
            result["reason"] = f"Live model discovery required for {name}."
            return result
    result["ready"] = True
    return result


def index(batch: Path, record: dict) -> None:
    serialized = json.dumps(record, allow_nan=False)
    with sqlite3.connect(batch / "results.sqlite3") as db:
        db.execute("""CREATE TABLE IF NOT EXISTS episodes (
                   episode_id TEXT PRIMARY KEY, task TEXT, provider TEXT, status TEXT,
                   official_success INTEGER, official_score REAL, result TEXT)""")
        db.execute(
            "INSERT INTO episodes VALUES (?,?,?,?,?,?,?)",
            (
                record["episode_id"],
                record["task"],
                record["provider"],
                record["status"],
                record["official_success"],
                record["official_score"],
                serialized,
            ),
        )
    with (batch / "episodes.jsonl").open("a") as stream:
        stream.write(serialized + "\n")


def launch(batch: Path, task: str, name: str, seed: int, *, pyroki: bool = False) -> dict:
    directory = batch / (task + "-" + name)
    directory.mkdir()
    args = [
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "_worker",
        "--task",
        task,
        "--provider",
        name,
        "--seed",
        str(seed),
        "--directory",
        str(directory),
    ]
    if pyroki:
        args.append("--pyroki")
    started = time.monotonic()
    with (directory / "worker.log").open("xb") as log:
        try:
            done = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
            problem = f"Worker exit {done.returncode}" if done.returncode else None
        except subprocess.TimeoutExpired:
            problem = "1800 second wall-clock budget exhausted"
    summary = directory / "summary.json"
    record = (
        json.loads(summary.read_text())
        if summary.is_file()
        else {
            "episode_id": directory.name,
            "task": task,
            "provider": None if name == "physics" else name,
            "official_success": None,
            "official_score": None,
            "llm_calls": None,
            "api_cost_usd": None,
        }
    )
    if problem:
        record.update(
            status="budget_exhausted" if "wall-clock" in problem else "worker_failure",
            failure_reason=problem,
            wall_clock=time.monotonic() - started,
        )
        save(summary, record)
    index(batch, record)
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["preflight", "qualify", "pilot", "_worker"])
    parser.add_argument(
        "--pyroki", action="store_true", help="Use the native local PyRoKi service on port 8116"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task", choices=TASK_NAMES)
    parser.add_argument("--provider", choices=("physics", *PILOT_PROVIDERS))
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args()
    if args.mode == "_worker":
        if not (args.directory and args.task and args.provider):
            parser.error("Missing worker parameters")
        run_one(ROOT, args.directory, args.task, args.provider, args.seed, pyroki=args.pyroki)
        return 0
    if args.mode in {"pilot", "preflight"} and args.provider == "physics":
        parser.error(f"{args.mode} requires openai, deepseek, or the default paired selection")
    providers = (args.provider,) if args.provider else PILOT_PROVIDERS
    tasks = (args.task,) if args.task and args.mode in {"pilot", "preflight"} else TASK_NAMES
    if args.mode == "preflight":
        result = preflight(providers=providers, tasks=tasks)
        print(json.dumps(result))
        return 0 if result["ready"] else 2
    batch = ROOT / "outputs/capx_local" / f"{args.mode}-{uuid.uuid4().hex}"
    batch.mkdir(parents=True)
    print(str(batch), flush=True)
    if args.mode == "pilot":
        try:
            gate = preflight(providers=providers, tasks=tasks)
        except Exception as exc:
            gate = {"ready": False, "reason": getattr(exc, "code", type(exc).__name__)}
        save(batch / "preflight.json", gate)
        if not gate["ready"]:
            print(json.dumps(gate))
            return 2
    all_complete = True
    for task in tasks:
        for name in ("physics",) if args.mode == "qualify" else providers:
            record = launch(batch, task, name, args.seed, pyroki=args.pyroki)
            print(task, name, record["status"], flush=True)
            if args.mode == "qualify":
                all_complete &= record["status"] == "physics_qualified"
            elif record["status"] not in {
                "success",
                "policy_failure",
                "physical_execution_failure",
            }:
                all_complete = False
                if task != "cube_lifting":
                    return 2
            elif task == "cube_lifting" and not (
                record.get("official_score") is not None and record.get("control_steps", 0) > 0
            ):
                all_complete = False
        if task == "cube_lifting" and args.mode == "pilot" and not all_complete:
            return 2
    return 0 if all_complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
