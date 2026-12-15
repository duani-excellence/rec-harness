"""Public robot snapshots and privileged simulator snapshots."""

from pydantic import BaseModel, ConfigDict

from recoverability.errors import ErrorCode

type Vec3 = tuple[float, float, float]
type Quaternion = tuple[float, float, float, float]


class Snapshot(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)


class EndEffectorPose(Snapshot):
    position: Vec3
    orientation: Quaternion  # xyzw, tool axes in world coordinates


class AgentObservation(Snapshot):
    simulation_time: float
    end_effector: EndEffectorPose
    joint_positions: tuple[float, ...]
    joint_velocities: tuple[float, ...]


class OracleState(Snapshot):
    simulation_time: float
    end_effector: EndEffectorPose
    qpos: tuple[float, ...]
    qvel: tuple[float, ...]
    control: tuple[float, ...]


class ActionResult(Snapshot):
    success: bool
    error_code: ErrorCode | None
    message: str
    duration: float
    observation: AgentObservation
    action_id: str
