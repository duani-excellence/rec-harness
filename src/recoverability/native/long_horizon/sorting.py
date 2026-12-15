"""Goal definitions for physically sorting two cubes of each color."""

from typing import Any

from .specs import Config


def destinations(config: Config) -> dict[str, Any]:
    bins = config["goal"]["bins"]
    return {
        label: config["zones"][bins[entry["color"]]] for label, entry in config["objects"].items()
    }
