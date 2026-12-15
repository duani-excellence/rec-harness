"""Verify the archived linear Cartesian interpolation route via native FK."""

import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from capx.serving import launch_pyroki_server as service


def main() -> None:
    root = Path(__file__).resolve().parent
    poses = json.loads((root / "cpu-solve.json").read_text())
    request = {
        "start_pose_wxyz_xyz": poses["start_pose_wxyz_xyz"],
        "end_pose_wxyz_xyz": poses["target_pose_wxyz_xyz"],
        "timesteps": 4,
        "dt": 0.05,
    }
    with urlopen(
        Request(
            "http://127.0.0.1:8116/plan",
            data=json.dumps(request).encode(),
            headers={"Content-Type": "application/json"},
        ),
        timeout=30,
    ) as response:
        plan = json.load(response)

    waypoints = np.asarray(plan["waypoints"])
    assert waypoints.shape == (4, 8) and np.isfinite(waypoints).all()
    service.init_pyroki_server()
    robot = service._ROBOT
    hand = robot.links.names.index("panda_hand")
    positions = np.asarray(robot.forward_kinematics(waypoints)[:, hand, 4:])
    expected = np.linspace(request["start_pose_wxyz_xyz"][4:], request["end_pose_wxyz_xyz"][4:], 4)
    errors = np.linalg.norm(positions - expected, axis=1)
    evidence = {
        "mode": "Cartesian interpolation and waypoint IK",
        "waypoints": waypoints.tolist(),
        "response_dt_seconds": plan["dt"],
        "waypoint_position_errors_m": errors.tolist(),
        "path_length_m": float(np.linalg.norm(expected[-1] - expected[0])),
        "request": request,
    }
    (root / "plan.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence), flush=True)
    assert plan["dt"] == request["dt"] and float(errors.max()) < 0.005


if __name__ == "__main__":
    main()
