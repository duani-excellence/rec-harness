"""Exercise the archived PyRoKi solver on a reachable Panda hand pose."""

import json
from pathlib import Path

import jax
import jaxlib
import numpy as np
from capx.serving import launch_pyroki_server as service
from scipy.spatial.transform import Rotation


def main() -> None:
    assert jax.default_backend() == "cpu"
    service.init_pyroki_server()
    robot = service._ROBOT
    hand = robot.links.names.index("panda_hand")
    previous = np.array([0.0, 0.17, 0.0, -2.64, 0.0, 2.94, -2.35, 0.03])
    goal_joints = previous.copy()
    goal_joints[0] += 0.16
    goal_joints[1] += 0.08
    assert robot.joints.num_actuated_joints == len(previous)

    start = np.asarray(robot.forward_kinematics(previous)[hand])
    goal = np.asarray(robot.forward_kinematics(goal_joints)[hand])
    results = []
    for warm_start in (False, True):
        q = np.asarray(service._do_solve_ik(goal, previous if warm_start else None))
        pose = np.asarray(robot.forward_kinematics(q)[hand])
        position_error = float(np.linalg.norm(pose[4:] - goal[4:]))
        angle_error = float(
            (
                Rotation.from_quat(pose[:4], scalar_first=True)
                * Rotation.from_quat(goal[:4], scalar_first=True).inv()
            ).magnitude()
        )
        row = {
            "warm_start": warm_start,
            "solved_joints": q.tolist(),
            "hand_position_error_m": position_error,
            "hand_orientation_error_rad": angle_error,
        }
        print(json.dumps(row), flush=True)
        assert position_error < 0.003 and angle_error < 0.02
        results.append(row)

    path = Path(__file__).with_name("cpu-solve.json")
    path.write_text(
        json.dumps(
            {
                "backend": jax.default_backend(),
                "jax": jax.__version__,
                "jaxlib": jaxlib.__version__,
                "start_pose_wxyz_xyz": start.tolist(),
                "target_pose_wxyz_xyz": goal.tolist(),
                "initial_joints": previous.tolist(),
                "solves": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
