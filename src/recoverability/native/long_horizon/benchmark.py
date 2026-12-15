"""Run the preregistered 30-cell benchmark once in a fresh output directory."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import specs
from .episode import run_episode


def _one(task: str, seed: int, root: Path) -> dict:
    return run_episode(task, seed, "baseline", specs.load_task_config(task), root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs <= 0:
        parser.error("--jobs must be positive")
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    configs = root / "task_configs"
    configs.mkdir()
    hashes = {}
    for task in specs.TASK_NAMES:
        body = Path(specs.__file__).with_name(task + ".yaml").read_bytes()
        (configs / (task + ".yaml")).write_bytes(body)
        hashes[task] = hashlib.sha256(body).hexdigest()
    seeds = list(range(42, 52))
    plan = dict(
        seeds=seeds,
        tasks=specs.TASK_NAMES,
        config_sha256=hashes,
        policy="baseline",
        attempts_per_cell=1,
    )
    (root / "protocol.json").write_text(json.dumps(plan, indent=2))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(_one, task, seed, root) for task in specs.TASK_NAMES for seed in seeds]
        for job in as_completed(jobs):
            s = job.result()
            print(
                json.dumps({k: s[k] for k in ("task", "seed", "status", "failure_reason")}),
                flush=True,
            )


if __name__ == "__main__":
    main()
