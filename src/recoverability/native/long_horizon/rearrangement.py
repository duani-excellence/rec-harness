"""The two-tower reversal goal and its six separate buffer destinations."""

from typing import Any

from .specs import Config


def buffer_destinations(config: Config) -> dict[str, Any]:
    zones = config["zones"]
    return {label: zones[zone] for label, zone in config["goal"]["buffers"].items()}
