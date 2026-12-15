"""Run one or more independent task episodes from YAML."""

import argparse
import json
import os
import sys
import sysconfig
from pathlib import Path

from recoverability.config import load_config
from recoverability.errors import HarnessError
from recoverability.logging.store import TraceStore
from recoverability.runtime.orchestrator import Orchestrator


def _launch_macos_viewer(argv: list[str]) -> int:
    launcher = Path(sys.executable).with_name("mjpython")
    environment = os.environ.copy()
    library_dir = sysconfig.get_config_var("LIBDIR")
    if library_dir:
        variable = "DYLD_FALLBACK_LIBRARY_PATH"
        inherited = environment.get(variable) or "/usr/local/lib:/usr/lib"
        # mjpython loads the interpreter from the venv. uv's shared library
        # remains in the managed Python installation beside the real binary.
        environment[variable] = os.pathsep.join((library_dir, inherited))
    try:
        os.execve(launcher, [str(launcher), "-m", "recoverability.cli", *argv], environment)
    except OSError as exc:
        print(f"Could not start the macOS MuJoCo launcher: {exc}", file=sys.stderr)
        return 2


def main(argv: list[str] | None = None) -> int:
    command_args = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description="Run MuJoCo task episodes.")
    parser.add_argument(
        "--config",
        action="append",
        type=Path,
        help="Experiment YAML; repeat for multiple episodes.",
    )
    parser.add_argument("--viewer", action="store_true", help="Open the MuJoCo passive viewer.")
    args = parser.parse_args(command_args)
    if args.viewer and sys.platform == "darwin" and not os.environ.get("MJPYTHON_BIN"):
        return _launch_macos_viewer(command_args)
    orchestrator = Orchestrator()
    all_succeeded = True
    for path in args.config or [None]:
        try:
            settings = load_config(path)
            record = orchestrator.run(settings, viewer=args.viewer)
        except HarnessError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(
            json.dumps(
                {
                    "episode_id": str(record.episode_id),
                    "task_name": record.task_name,
                    "seed": record.seed,
                    "policy": record.policy,
                    "success": record.success,
                    "failure_reason": record.failure_reason,
                    "evaluation": record.evaluation.model_dump(mode="json"),
                    "execution_time_s": record.execution_time,
                    "simulation_time_s": record.simulation_time,
                    "action_count": len(record.action_trace),
                    "trace_file": str(
                        TraceStore(settings.run.output_directory).path_for(record.episode_id)
                    ),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        all_succeeded &= record.success
    return 0 if all_succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
