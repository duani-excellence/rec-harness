from math import dist

import mujoco
import pytest

from recoverability.config import ExperimentConfig
from recoverability.environment.mujoco_env import MujocoEnvironment
from recoverability.errors import SimulationError
from recoverability.tasks.base import Task


def test_official_panda_scene_advances_headlessly(
    settings: ExperimentConfig, reach_task: Task
) -> None:
    with reach_task.build_environment(settings.environment) as env:
        assert isinstance(env.model, mujoco.MjModel)
        assert env.model.body("hand").id > 0
        assert env.model.geom("floor").type.item() == mujoco.mjtGeom.mjGEOM_PLANE
        assert env.model.site("harness_tcp").id == env.site_id
        assert len(env.joint_ids) == len(env.actuator_ids) == 7
        state = env.reset(settings.run.seed)
        assert state.simulation_time == 0
        assert len(state.qpos) > 7
        assert len(env.observe().joint_positions) == 7
        assert len(env.observe().joint_velocities) == 7

        env.step()

        assert env.steps == 1
        assert env.observe().simulation_time == pytest.approx(env.timestep)
        assert dist(env.observe().end_effector.position, state.end_effector.position) > 0


def test_seed_reproduces_initial_state_after_stepping(
    settings: ExperimentConfig, reach_task: Task
) -> None:
    with reach_task.build_environment(settings.environment) as env:
        first = env.reset(settings.run.seed)
        for _ in range(10):
            env.step()
        assert env.oracle_state() != first
        assert env.reset(settings.run.seed) == first
        assert env.steps == 0
        other = env.reset(settings.run.seed + 1)
        assert other.qpos != first.qpos
        assert other.simulation_time == first.simulation_time


def test_task_can_add_a_dynamic_object_to_the_official_scene(
    settings: ExperimentConfig,
) -> None:
    def add_cube(spec: mujoco.MjSpec) -> None:
        body = spec.worldbody.add_body(name="task_cube", pos=[0.75, 0.3, 0.08])
        body.add_freejoint()
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.025] * 3, mass=0.1)

    with MujocoEnvironment(settings.environment, scene_setup=add_cube) as env:
        start = env.data.body("task_cube").xpos[2]
        for _ in range(20):
            env.step()
        assert env.data.body("task_cube").xpos[2] < start
        assert len(env.observe().joint_positions) == 7


def test_environment_rejects_invalid_seed_and_step_after_close(
    settings: ExperimentConfig, reach_task: Task
) -> None:
    env = reach_task.build_environment(settings.environment)
    with env, pytest.raises(SimulationError, match="non-negative"):
        env.reset(-1)
    env.close()
    with pytest.raises(SimulationError, match="closed"):
        env.step()
