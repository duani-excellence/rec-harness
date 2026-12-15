"""Settings shared by the simulation and controller."""

from pydantic import BaseModel, ConfigDict, Field


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class EnvironmentConfig(Settings):
    timestep: float = Field(gt=0, le=0.01)
    reset_joint_noise: float = Field(ge=0)
    viewer_hold_seconds: float = Field(ge=0)


class ControllerConfig(Settings):
    action_timeout_seconds: float = Field(gt=0)
    damping: float = Field(gt=0)
    ik_max_iterations: int = Field(gt=0)
    ik_max_step_rad: float = Field(gt=0)
    joint_limit_margin_rad: float = Field(ge=0)
    max_joint_speed_rad_s: float = Field(gt=0)
    orientation_tolerance_rad: float = Field(gt=0, lt=3.141592653589793)
