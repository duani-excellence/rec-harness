"""Run one independent, headless MuJoCo episode."""

import argparse
import json
from pathlib import Path

import yaml

from .episode import load_key, run_episode
from .long_horizon.specs import TASK_NAMES as LONG_TASKS
from .long_horizon.specs import load_task_config
from .tasks import TASK_NAMES, load_settings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=(*TASK_NAMES, *LONG_TASKS))
    parser.add_argument("--policy", choices=["baseline", "astra", "deepseek"], default="baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--provider-config", type=Path, default=Path(__file__).with_name("provider.yaml")
    )
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args()
    if args.task in LONG_TASKS:
        cfg = (
            load_task_config(args.task)
            if args.config is None
            else yaml.safe_load(args.config.read_text())
        )
        default_out = Path("runs/long_horizon")
    else:
        if args.policy == "deepseek":
            parser.error("DeepSeek V4 Pro does not accept the required RGB input")
        cfg = load_settings(args.config)
        default_out = Path("runs/native")
    provider_cfg = (
        yaml.safe_load(args.provider_config.read_text()) if args.policy == "astra" else None
    )
    result = run_episode(
        args.task,
        args.seed,
        args.policy,
        cfg,
        args.out or default_out,
        provider_cfg=provider_cfg,
        api_key=load_key(args.env_file) if args.policy == "astra" else "",
    )
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "success" else 1 if result["status"] == "task_failure" else 2


if __name__ == "__main__":
    raise SystemExit(main())
