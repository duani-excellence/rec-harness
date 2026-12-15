"""Load long-horizon task definitions and derive trusted and public scene metadata."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from recoverability.errors import ConfigurationError

TASK_NAMES = ("multi_object_sorting", "ordered_tower", "multi_object_rearrangement")

type Config = Mapping[str, Any]
type XY = tuple[float, float]


def _xy(values: Sequence[float]) -> XY:
    x, y = values
    if any(type(value) not in (float, int) or not isfinite(value) for value in (x, y)):
        raise ValueError("Expected two finite world coordinates.")
    return float(x), float(y)


def load_task_config(task: str) -> dict[str, Any]:
    if task not in TASK_NAMES:
        raise ConfigurationError(f"Unknown long-horizon task {task!r}. Choose from {TASK_NAMES}.")
    try:
        config = yaml.safe_load(Path(__file__).with_name(f"{task}.yaml").read_bytes())
        if not isinstance(config, dict) or config.get("task") != task:
            raise ValueError("Task configuration has the wrong identity.")
        if not isinstance(config.get("instruction"), str) or not config["instruction"].strip():
            raise ValueError("Task configuration requires a public instruction.")
        for name in ("table_height", "cube_size", "spawn_jitter", "safe_transfer_height"):
            value = config[name]
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if config["cube_size"] <= 0 or config["spawn_jitter"] < 0:
            raise ValueError("Cube size must be positive and spawn jitter must be non-negative.")
        objects = config["objects"]
        palette = config["palette"]
        if not isinstance(objects, dict) or not objects:
            raise ValueError("At least one uniquely named object is required.")
        for item in objects.values():
            if item["color"] not in palette:
                raise ValueError(f"Object color {item['color']!r} has no palette entry.")
            level = item.get("level", 0)
            if type(level) is not int or level < 0:
                raise ValueError("Object level must be a non-negative integer.")
            if "spawn_slots" not in config:
                _xy(item["xy"])
        if "spawn_slots" in config:
            slots = [_xy(point) for point in config["spawn_slots"]]
            if len(slots) != len(objects) or len(set(slots)) != len(slots):
                raise ValueError("Random spawning requires one distinct source slot per object.")
        for zone in config["zones"].values():
            _xy(zone["center"])
            half = _xy(zone["half_extents"])
            if min(half) <= 0:
                raise ValueError("Zone half extents must be positive.")
            for slot in zone["slots"]:
                _xy(slot)
        if not isinstance(config["goal"], dict) or not isinstance(config["scoring"], dict):
            raise ValueError("Goal and scoring settings must be mappings.")
    except (KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"Invalid long-horizon settings for {task!r}: {exc}") from exc
    return config


def setup(task_cfg: Config, seed: int) -> dict[str, Any]:
    """Set seeded object poses for the trusted world constructor."""

    if type(seed) is not int or seed < 0:
        raise ValueError("Seed must be a non-negative integer.")
    rng = np.random.default_rng(seed)
    objects = task_cfg["objects"]
    source_slots = task_cfg.get("spawn_slots")
    if source_slots is not None:
        slot_order = iter(rng.permutation(len(source_slots)))
    offsets: dict[str, XY] = {}
    layout = {}
    jitter = task_cfg["spawn_jitter"]
    size = task_cfg["cube_size"]
    table = task_cfg["table_height"]
    for name, item in objects.items():
        x, y = _xy(item["xy"] if source_slots is None else source_slots[next(slot_order)])
        group = item.get("jitter_group", name)
        if group not in offsets:
            offsets[group] = _xy(rng.uniform(-jitter, jitter, 2).tolist())
        dx, dy = offsets[group]
        layout[name] = {
            "color": item["color"],
            "position": [x + dx, y + dy, table + (item.get("level", 0) + 0.5) * size],
        }
    return {
        "table_height": table,
        "cube_size": size,
        "objects": layout,
        "zones": deepcopy(task_cfg["zones"]),
    }


def public_goal(task_cfg: Config) -> dict[str, Any]:
    """Expose target geometry and color order without seeded poses or Oracle identities."""

    goal = task_cfg["goal"]
    zones = task_cfg["zones"]
    objects = task_cfg["objects"]
    return {
        "table_height": task_cfg["table_height"],
        "cube_size": task_cfg["cube_size"],
        "table": {"safe_transfer_height": task_cfg["safe_transfer_height"]},
        "bins": {color: deepcopy(zones[name]) for color, name in goal.get("bins", {}).items()},
        "stacks": {
            name: {
                "xy": list(stack["xy"]),
                "bottom_to_top": [objects[label]["color"] for label in stack["bottom_to_top"]],
            }
            for name, stack in goal.get("stacks", {}).items()
        },
        "buffers": {
            objects[label]["color"]: deepcopy(zones[name])
            for label, name in goal.get("buffers", {}).items()
        },
        "dependencies": deepcopy(goal.get("dependencies", [])),
    }
