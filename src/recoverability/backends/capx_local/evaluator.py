"""Parent-side CaP-X score and state evidence from the archived environment."""

from math import isfinite
from typing import Any

import numpy as np

from recoverability.backends.capx_local.task_registry import TaskSpec


def evaluate(low: Any, task: TaskSpec) -> dict[str, object]:
    env = low.robosuite_env
    reward = float(low.compute_reward())
    simulation_time = float(env.sim.data.time)
    if not isfinite(reward) or not isfinite(simulation_time):
        raise RuntimeError("CaP-X returned a non-finite reward or simulation time.")
    completed = bool(low.task_completed())
    return {
        "success": completed,
        "native_success": completed,
        "raw_success": bool(env._check_success()),
        "native_reward": reward,
        "native_terminated": reward == 1.0,
        "native_truncated": int(low._sim_step_count) >= int(low.max_steps),
        "scorer": f"{task.class_path}.task_completed",
        "reward_source": f"{task.class_path}.compute_reward",
        "sim_time": simulation_time,
    }


def _finite_vector(value: Any) -> list[float]:
    vector = np.asarray(value, dtype=float)
    if not np.isfinite(vector).all():
        raise RuntimeError("CaP-X returned a non-finite physics state.")
    return vector.tolist()


def physics_snapshot(low: Any, task: TaskSpec) -> dict[str, object]:
    env = low.robosuite_env
    data = env.sim.data
    model = env.sim.model
    objects = {}
    for attribute in task.object_attributes:
        object_model = getattr(env, attribute)
        body = model.body_name2id(object_model.root_body)
        objects[object_model.name] = {
            "body": object_model.root_body,
            "position": _finite_vector(data.xpos[body]),
            "quaternion_wxyz": _finite_vector(data.xquat[body]),
            "linear_velocity": _finite_vector(data.get_body_xvelp(object_model.root_body)),
            "angular_velocity": _finite_vector(data.get_body_xvelr(object_model.root_body)),
        }
    return {
        "frame": "world",
        "qpos": _finite_vector(data.qpos),
        "qvel": _finite_vector(data.qvel),
        "actuator_controls": _finite_vector(data.ctrl),
        "objects": objects,
    }
