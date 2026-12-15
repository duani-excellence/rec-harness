"""Local task names and their original CaP-X environment classes."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TaskSpec:
    name: str
    module: str
    class_name: str
    objective: str
    object_attributes: tuple[str, ...]

    @property
    def class_path(self) -> str:
        return f"{self.module}.{self.class_name}"


TASKS = (
    TaskSpec(
        "cube_lifting",
        "capx.envs.simulators.robosuite_cube_lift",
        "FrankaRobosuiteCubeLiftLowLevel",
        "Grasp the red cube and lift it above the table.",
        ("cube",),
    ),
    TaskSpec(
        "cube_stack",
        "capx.envs.simulators.robosuite_cubes",
        "FrankaRobosuiteCubesLowLevel",
        "Pick up the red cube, place it on the green cube, and release it.",
        ("cubeA", "cubeB"),
    ),
    TaskSpec(
        "cube_restack",
        "capx.envs.simulators.robosuite_cubes_restack",
        "FrankaRobosuiteCubesRestackLowLevel",
        "Reverse the initial stack so the red cube rests on the green cube after release.",
        ("cubeA", "cubeB"),
    ),
)
TASK_NAMES = tuple(task.name for task in TASKS)


def get_task(name: str) -> TaskSpec:
    for task in TASKS:
        if task.name == name:
            return task
    raise ValueError(f"Unknown CaP-X local task {name!r}. Valid tasks: {', '.join(TASK_NAMES)}.")
