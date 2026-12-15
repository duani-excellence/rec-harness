"""Run the archived CaP-X low-level environments with local Robosuite physics."""

import os
import sys
from contextlib import redirect_stdout
from importlib import import_module
from io import BytesIO
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np

from recoverability.backends.capx_local.evaluator import evaluate, physics_snapshot
from recoverability.backends.capx_local.robot_api import LocalRobot
from recoverability.backends.capx_local.task_registry import TaskSpec, get_task

CONTROLLER_PATH = Path(
    "capx/integrations/robosuite/controllers/config/robots/panda_joint_ctrl.json"
)


class LocalBackendUnavailable(RuntimeError):
    """The archived simulator or its local runtime could not be loaded."""


def _environment_class(source: Path, task: TaskSpec) -> type[Any]:
    fork = source / "capx" / "third_party" / "robosuite"
    task_module = source.joinpath(*task.module.split(".")).with_suffix(".py")
    required = (
        fork / "robosuite" / "__init__.py",
        task_module,
        source / CONTROLLER_PATH,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise LocalBackendUnavailable(f"Missing archived CaP-X source files: {', '.join(missing)}")

    if sys.platform == "darwin":
        os.environ.setdefault("MUJOCO_GL", "cgl")
    original_path = sys.path.copy()
    sys.path[:0] = [str(source), str(fork)]
    try:
        with redirect_stdout(sys.stderr):
            robosuite = import_module("robosuite")
            if not robosuite.__file__ or Path(robosuite.__file__).resolve() != required[0]:
                raise LocalBackendUnavailable("Robosuite must be loaded from the CaP-X archive.")
            module = import_module(task.module)
            if not module.__file__ or Path(module.__file__).resolve() != task_module:
                raise LocalBackendUnavailable("The task must be loaded from the CaP-X archive.")
            return getattr(module, task.class_name)
    except (ImportError, AttributeError) as exc:
        raise LocalBackendUnavailable(f"Cannot import the archived CaP-X task: {exc}") from exc
    finally:
        sys.path[:] = original_path


class LocalEnvironment:
    """Own a single local simulator episode and keep private physics off the policy API."""

    def __init__(self, task: str, source: Path, seed: int, *, pyroki: bool = False) -> None:
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        self.task = get_task(task)
        self.seed = seed
        self.pyroki = pyroki
        self._source = source.resolve()
        self._low: Any = None
        self._robot: LocalRobot | None = None

    def __enter__(self) -> Self:
        if self._low is not None:
            raise RuntimeError("The CaP-X episode is already open.")
        construct = _environment_class(self._source, self.task)
        try:
            self._low = construct(
                controller_cfg=str(self._source / CONTROLLER_PATH),
                privileged=False,
                enable_render=True,
            )
            # The CaP-X reset seeds its wrapper only. The native placement sampler
            # and Panda noise share a second Generator created by Robosuite.
            rng = self._low.robosuite_env.rng
            rng.bit_generator.state = type(rng.bit_generator)(self.seed).state
            self._low.reset(seed=self.seed)
            self._robot = LocalRobot(self._low)
            if self.pyroki:
                from recoverability.backends.capx_local.native_ik import make_solver

                try:
                    self._robot.enable_ik(make_solver(self._source))
                    # Exercise the installed service before sending any image to a paid model.
                    pose = self._robot.observe()["hand_pose_base_wxyz_xyz"]
                    self._robot.solve_ik(pose)
                except (ImportError, OSError, RuntimeError, ValueError) as exc:
                    raise LocalBackendUnavailable(
                        f"Local PyRoKi /ik preflight failed: {exc}"
                    ) from exc
            self._robot.observe()
            return self
        except BaseException:
            self.close()
            raise

    @property
    def robot(self) -> LocalRobot:
        if self._robot is None:
            raise RuntimeError("The CaP-X episode is closed.")
        return self._robot

    def snapshot(self) -> dict[str, object]:
        """Capture a detached JSON snapshot for the trusted trace writer."""
        robot = self.robot.observe()
        return {
            "task": self.task.name,
            "seed": self.seed,
            "sim_time": robot["sim_time"],
            "control_steps": int(self._low.robosuite_env.timestep),
            "robot": robot,
            "physics": physics_snapshot(self._low, self.task),
        }

    def image_png(self) -> bytes:
        """Encode the same native RGB buffer returned by the archived task API."""
        if self._low is None:
            raise RuntimeError("The CaP-X episode is closed.")
        from PIL import Image

        camera = self._low.save_camera_name
        try:
            rgb = np.asarray(self._low.get_observation()[camera]["images"]["rgb"])
        except KeyError as exc:
            raise RuntimeError(f"Archived camera {camera!r} did not return RGB.") from exc
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.size:
            raise RuntimeError(f"Archived camera {camera!r} returned an invalid RGB buffer.")
        with BytesIO() as buffer:
            Image.fromarray(rgb).save(buffer, format="PNG")
            return buffer.getvalue()

    def evaluate(self) -> dict[str, object]:
        if self._low is None:
            raise RuntimeError("The CaP-X episode is closed.")
        return evaluate(self._low, self.task)

    def close(self) -> None:
        low = self._low
        self._low = self._robot = None
        if low is not None:
            low.close()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
