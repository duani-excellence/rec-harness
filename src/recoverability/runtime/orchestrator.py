"""Execute a trusted policy, evaluate its outcome, and store its evidence."""

from math import floor, inf, isfinite, nextafter
from time import perf_counter
from uuid import uuid4

from recoverability.agent.policy import Policy
from recoverability.config import ExperimentConfig
from recoverability.environment.robot import MujocoRobot
from recoverability.errors import ConfigurationError, ErrorCode
from recoverability.evaluation.base import EvaluationResult
from recoverability.logging.actions import record_actions
from recoverability.logging.store import TraceStore
from recoverability.schemas.episode import ActionRecord, EpisodeRecord
from recoverability.tasks.registry import TaskRegistry, default_registry


class Orchestrator:
    def __init__(self, registry: TaskRegistry | None = None) -> None:
        self._registry = registry if registry is not None else default_registry()

    def run(
        self,
        settings: ExperimentConfig,
        *,
        policy: Policy | None = None,
        viewer: bool = False,
    ) -> EpisodeRecord:
        task = self._registry.create(settings.task.name, settings.task.parameters)
        active_policy = policy if policy is not None else task.baseline()
        step_budget = nextafter(task.timeout_seconds / settings.environment.timestep, inf)
        if not isfinite(step_budget) or step_budget < 1:
            raise ConfigurationError("Episode timeout must allow at least one physics step.")
        maximum_steps = floor(step_budget)

        with task.build_environment(settings.environment) as env:
            initial_state = env.reset(settings.run.seed)
            if viewer:
                env.open_viewer(task.viewer_target)
            actions: list[ActionRecord] = []
            robot = MujocoRobot(
                env,
                settings.controller,
                position_tolerance=task.motion_tolerance,
                episode_max_steps=maximum_steps,
            )
            public_robot = record_actions(robot, env.oracle_state, actions)
            context = task.policy_context()
            started = perf_counter()
            policy_error = None
            try:
                active_policy.run(public_robot, context)
            except Exception as exc:
                policy_error = f"{type(exc).__name__}: {exc}"
            execution_time = perf_counter() - started
            final_state = env.oracle_state()

            evaluation = task.evaluator().evaluate(final_state)
            reason, message = _failure(
                actions, evaluation, env.steps >= maximum_steps, policy_error
            )
            record = EpisodeRecord(
                episode_id=uuid4(),
                task_name=task.name,
                seed=settings.run.seed,
                initial_state=initial_state,
                policy=active_policy.name,
                parameters=settings.task.parameters,
                action_trace=tuple(actions),
                state_trace=(initial_state, *(action.post_state for action in actions)),
                success=reason is None,
                failure_reason=reason,
                failure_message=message,
                execution_time=execution_time,
                simulation_time=final_state.simulation_time,
                evaluation=evaluation,
            )
            TraceStore(settings.run.output_directory).save(record)
            env.hold_viewer()
        return record


def _failure(
    actions: list[ActionRecord],
    evaluation: EvaluationResult,
    exhausted: bool,
    policy_error: str | None,
) -> tuple[ErrorCode | None, str | None]:
    if policy_error is not None:
        return ErrorCode.POLICY_ERROR, policy_error
    for action in actions:
        if action.result.error_code in (ErrorCode.EPISODE_TIMEOUT, ErrorCode.SIMULATION_ERROR):
            return action.result.error_code, action.result.message
    if evaluation.success:
        return None, None
    if exhausted:
        return ErrorCode.EPISODE_TIMEOUT, "The episode used its simulation time budget."
    for action in reversed(actions):
        if not action.result.success:
            return action.result.error_code, action.result.message
    return ErrorCode.TARGET_NOT_REACHED, "The independent evaluator did not accept the final state."
