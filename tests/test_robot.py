from math import dist

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from recoverability.config import ExperimentConfig
from recoverability.environment.robot import MujocoRobot
from recoverability.errors import ErrorCode
from recoverability.schemas.robot import Vec3
from recoverability.tasks.base import Task


def target_for(task: Task) -> Vec3:
    target = task.viewer_target
    assert target is not None
    return target


def test_real_reach_respects_actuator_slew_and_joint_limits(
    settings: ExperimentConfig, reach_task: Task
) -> None:
    with reach_task.build_environment(settings.environment) as env:
        start = env.reset(settings.run.seed)
        robot = MujocoRobot(
            env, settings.controller, position_tolerance=reach_task.motion_tolerance
        )
        observed = robot.observe()
        assert observed.success and observed.duration == 0
        assert set(observed.observation.model_dump()) == {
            "simulation_time",
            "end_effector",
            "joint_positions",
            "joint_velocities",
        }
        target = target_for(reach_task)

        result = robot.move_to(target)

        end = env.oracle_state()
        assert result.success, result
        assert result.error_code is None
        assert result.action_id != observed.action_id
        assert result.duration > 0
        assert result.duration == pytest.approx(end.simulation_time)
        assert dist(start.end_effector.position, target) > 5 * reach_task.motion_tolerance
        assert dist(end.end_effector.position, target) <= reach_task.motion_tolerance
        assert np.linalg.norm(np.asarray(end.qpos) - start.qpos) > 0.1
        assert result.observation.end_effector == end.end_effector
        limits = env.model.jnt_range[env.joint_ids]
        assert np.all(end.qpos[:7] >= limits[:, 0] - 1e-6)
        assert np.all(end.qpos[:7] <= limits[:, 1] + 1e-6)
        actuator_indices = env.actuator_ids
        control_delta = np.abs(
            np.asarray(end.control)[actuator_indices] - np.asarray(start.control)[actuator_indices]
        )
        assert np.max(control_delta) <= settings.controller.max_joint_speed_rad_s * result.duration


def test_move_with_xyzw_orientation(settings: ExperimentConfig, reach_task: Task) -> None:
    with reach_task.build_environment(settings.environment) as env:
        start = env.reset(settings.run.seed)
        robot = MujocoRobot(
            env, settings.controller, position_tolerance=reach_task.motion_tolerance
        )
        x, y, z = start.end_effector.position
        target = (x - 0.04, y + 0.05, z + 0.05)
        orientation = start.end_effector.orientation

        result = robot.move_to(target, orientation)

        assert result.success, result
        assert result.duration > 0
        actual = env.oracle_state().end_effector
        angular_error = (
            Rotation.from_quat(orientation) * Rotation.from_quat(actual.orientation).inv()
        ).magnitude()
        assert angular_error <= settings.controller.orientation_tolerance_rad
        assert dist(actual.position, target) <= reach_task.motion_tolerance


@pytest.mark.parametrize(
    ("position", "orientation"),
    [
        ((0.1, 0.2), None),
        ((0.1, 0.2, float("nan")), None),
        ((0.1, 0.2, 0.3), (0.0, 0.0, 0.0, 0.0)),
    ],
)
def test_invalid_move_returns_error_without_changing_physics(
    settings: ExperimentConfig,
    reach_task: Task,
    position: tuple[float, ...],
    orientation: tuple[float, ...] | None,
) -> None:
    with reach_task.build_environment(settings.environment) as env:
        initial = env.reset(settings.run.seed)
        robot = MujocoRobot(
            env, settings.controller, position_tolerance=reach_task.motion_tolerance
        )

        result = robot.move_to(position, orientation)

        assert not result.success
        assert result.error_code is ErrorCode.INVALID_ARGUMENT
        assert result.duration == 0
        assert env.oracle_state() == initial


def test_unreachable_target_is_distinct_from_invalid_input(
    settings: ExperimentConfig, reach_task: Task
) -> None:
    with reach_task.build_environment(settings.environment) as env:
        initial = env.reset(settings.run.seed)
        robot = MujocoRobot(
            env, settings.controller, position_tolerance=reach_task.motion_tolerance
        )

        result = robot.move_to((20.0, 0.0, 2.0))

        assert not result.success
        assert result.error_code is ErrorCode.UNREACHABLE_TARGET
        assert result.duration == 0
        assert env.oracle_state() == initial


def test_move_timeout_uses_the_simulation_budget(
    settings: ExperimentConfig, reach_task: Task
) -> None:
    with reach_task.build_environment(settings.environment) as env:
        initial = env.reset(settings.run.seed)
        config = settings.controller.model_copy(update={"action_timeout_seconds": 4 * env.timestep})
        robot = MujocoRobot(env, config, position_tolerance=reach_task.motion_tolerance)
        target = target_for(reach_task)

        result = robot.move_to(target)

        assert not result.success
        assert result.error_code is ErrorCode.ACTION_TIMEOUT
        assert env.steps == 4
        assert result.duration == pytest.approx(4 * env.timestep)
        before = dist(initial.end_effector.position, target)
        after = dist(env.oracle_state().end_effector.position, target)
        assert after > reach_task.motion_tolerance
        assert before == pytest.approx(after, abs=0.005)
        control_delta = np.max(np.abs(np.asarray(env.data.ctrl) - initial.control))
        assert control_delta <= settings.controller.max_joint_speed_rad_s * result.duration + 1e-12


def test_wait_is_simulated_and_shares_episode_budget(
    settings: ExperimentConfig, reach_task: Task
) -> None:
    with reach_task.build_environment(settings.environment) as env:
        robot = MujocoRobot(
            env,
            settings.controller,
            position_tolerance=reach_task.motion_tolerance,
            episode_max_steps=5,
        )

        initial = robot.wait(-1.0)
        first = robot.wait(1.5 * env.timestep)
        second = robot.wait(10 * env.timestep)

        assert initial.error_code is ErrorCode.INVALID_ARGUMENT
        assert first.success
        assert first.duration == pytest.approx(2 * env.timestep)
        assert second.error_code is ErrorCode.EPISODE_TIMEOUT
        assert second.duration == pytest.approx(3 * env.timestep)
        assert second.observation.simulation_time == pytest.approx(5 * env.timestep)
        assert env.steps == 5
