"""Optional access to the archived Panda IK client on the loopback service."""

import importlib
import importlib.util
import sys
from collections.abc import Sequence
from math import hypot
from numbers import Real
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

_SERVER_URL = "http://127.0.0.1:8116"
_CLIENT = Path("capx/integrations/motion/pyroki.py")
_TRANSPORT = Path("capx/utils/serve_utils.py")

type NumericVector = Sequence[float] | NDArray[np.floating]


class Solver(Protocol):
    def __call__(
        self, target_pose_wxyz_xyz: NumericVector, prev_cfg: NumericVector | None = None
    ) -> list[float]: ...


def _vector(values: NumericVector, size: int, name: str) -> NDArray[np.float64]:
    try:
        items = tuple(values)
        if len(items) != size or any(
            isinstance(item, (bool, np.bool_)) or not isinstance(item, Real) for item in items
        ):
            raise ValueError
        result = np.array(items, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} requires {size} finite numeric entries.") from None
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} requires {size} finite numeric entries.")
    return result


def make_solver(source: Path) -> Solver:
    """Load the original CaP-X client from a previously verified archive root."""

    if not source.is_absolute():
        raise ValueError("The verified CaP-X archive directory must be an absolute path.")
    archive = source.resolve(strict=True)
    client_file = archive / _CLIENT
    transport_file = archive / _TRANSPORT
    for member in (client_file, transport_file):
        if not member.is_file() or member.resolve() != member:
            raise RuntimeError(f"Invalid archived PyRoKi dependency: {member.relative_to(archive)}")

    spec = importlib.util.spec_from_file_location("_recoverability_capx_native_pyroki", client_file)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot create an import spec for the archived PyRoKi client.")
    module = importlib.util.module_from_spec(spec)
    import_path = sys.path.copy()
    sys.path.insert(0, str(archive))
    try:
        transport = importlib.import_module("capx.utils.serve_utils")
        if not transport.__file__ or Path(transport.__file__).resolve() != transport_file:
            raise RuntimeError("PyRoKi must use the HTTP utility from the verified CaP-X archive.")
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = import_path

    archived_solver = module.init_pyroki(_SERVER_URL)
    if not callable(archived_solver):
        raise RuntimeError("Archived init_pyroki did not return an IK client.")

    def solve(
        target_pose_wxyz_xyz: NumericVector, prev_cfg: NumericVector | None = None
    ) -> list[float]:
        """Return the seven arm coordinates and appended finger coordinate without motion."""

        target = _vector(target_pose_wxyz_xyz, 7, "Panda base-to-hand pose (wxyz + xyz in metres)")
        norm = hypot(*target[:4])
        if not 0.999 <= norm <= 1.001:
            raise ValueError("The target pose requires a unit WXYZ quaternion.")
        target[:4] /= norm
        previous = (
            None if prev_cfg is None else _vector(prev_cfg, 8, "Previous Panda configuration")
        )
        try:
            solution = archived_solver(target, prev_cfg=previous)
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("The archived PyRoKi service returned an invalid reply.") from exc
        try:
            return _vector(solution, 8, "PyRoKi solution").tolist()
        except ValueError as exc:
            raise RuntimeError(
                "The archived PyRoKi service returned invalid joint positions."
            ) from exc

    return solve


def hand_pose(low: Any) -> list[float]:
    """Measure the Panda hand in the robot base frame as WXYZ followed by XYZ metres."""

    sim = low.robosuite_env.sim
    base = sim.model.body_name2id("robot0_link0")
    hand = sim.model.body_name2id("robot0_right_hand")
    if min(base, hand) < 0:
        raise RuntimeError("Cannot locate the Panda base and hand bodies in the archived scene.")
    world_to_base = np.asarray(sim.data.xmat[base]).reshape(3, 3).T
    hand_to_world = np.asarray(sim.data.xmat[hand]).reshape(3, 3)
    translation = world_to_base @ (sim.data.xpos[hand] - sim.data.xpos[base])
    orientation = Rotation.from_matrix(world_to_base @ hand_to_world).as_quat(
        canonical=True, scalar_first=True
    )
    return _vector(
        np.concatenate((orientation, translation)), 7, "Measured Panda hand pose"
    ).tolist()
