"""Ordered native tower target geometry."""

from typing import Any

from .specs import Config


def ordered_stacks(config: Config) -> dict[str, Any]:
    return config["goal"]["stacks"]
