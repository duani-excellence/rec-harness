"""Exceptions at harness boundaries and machine-readable action outcomes."""

from enum import StrEnum


class ErrorCode(StrEnum):
    INVALID_ARGUMENT = "invalid_argument"
    UNREACHABLE_TARGET = "unreachable_target"
    ACTION_TIMEOUT = "action_timeout"
    EPISODE_TIMEOUT = "episode_timeout"
    SIMULATION_ERROR = "simulation_error"
    POLICY_ERROR = "policy_error"
    TARGET_NOT_REACHED = "target_not_reached"


class HarnessError(Exception):
    """Base class for harness failures."""


class ConfigurationError(HarnessError):
    """Invalid task or experiment settings."""


class SimulationError(HarnessError):
    """Invalid simulation state, assets, or lifecycle operation."""


class TraceError(HarnessError):
    """Failure to read or write episode evidence."""
