"""Dispatch the archived service's real IK result into Robosuite physics."""

import json
import os
from pathlib import Path
from runpy import run_path

import numpy as np
from scipy.spatial.transform import Rotation

from recoverability.backends.capx_local.environment import LocalEnvironment


def main() -> None:
    root = Path(__file__).resolve().parent
    result = json.loads((root / "cpu-solve.json").read_text())
    goal = np.asarray(result["target_pose_wxyz_xyz"], dtype=float)
    source = Path(os.environ["CAPX_ARCHIVE_SOURCE"])
    with LocalEnvironment("cube_lifting", source, seed=42) as environment:
        # Load the actual archived HTTP client without registering the complete
        # CaP-X integrations package in the physics environment.
        client = source / "capx/integrations/motion/pyroki.py"
        init_pyroki = run_path(str(client))["init_pyroki"]
        sim = environment._low.robosuite_env.sim
        base = sim.model.body_name2id("robot0_link0")
        hand = sim.model.body_name2id("robot0_right_hand")
        before = environment.robot.observe()
        previous = np.asarray([*before["joint_positions"], before["gripper_joint_positions"][0]])
        solve = init_pyroki("http://127.0.0.1:8116")
        solution = solve(goal, prev_cfg=previous)
        assert solution.shape == (8,) and np.isfinite(solution).all()
        motion = environment.robot.move_to_joints(solution[:7], tolerance=0.005)
        assert motion["success"] and motion["steps"] > 0

        data = sim.data
        transform = data.xmat[base].reshape(3, 3).T
        measured = transform @ (data.xpos[hand] - data.xpos[base])
        measured_rotation = Rotation.from_matrix(transform @ data.xmat[hand].reshape(3, 3))
        position_error = float(np.linalg.norm(measured - goal[4:]))
        target_rotation = Rotation.from_quat(goal[:4], scalar_first=True)
        angle_error = float((target_rotation * measured_rotation.inv()).magnitude())
        displacement = float(
            np.linalg.norm(
                np.asarray(motion["observation"]["joint_positions"]) - before["joint_positions"]
            )
        )
        evidence = {
            "transport": "CaP-X native init_pyroki client /ik at 127.0.0.1:8116",
            "target_pose_wxyz_xyz": goal.tolist(),
            "solved_joints": solution.tolist(),
            "action": motion,
            "joint_displacement_rad": displacement,
            "measured_hand_position_m": measured.tolist(),
            "hand_position_error_m": position_error,
            "hand_orientation_error_rad": angle_error,
            "native_score": environment.evaluate(),
        }
        (root / "physical-dispatch.json").write_text(json.dumps(evidence, indent=2) + "\n")
        print(json.dumps(evidence), flush=True)
        assert position_error < 0.012 and angle_error < 0.04 and displacement > 0.03


if __name__ == "__main__":
    main()
