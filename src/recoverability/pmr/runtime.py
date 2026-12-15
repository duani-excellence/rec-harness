"""Single-owner scheduling for three untrusted, bounded JSON-in/JSON-out handlers."""

from __future__ import annotations

import json
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from time import monotonic
from typing import Any, TextIO

from .language import ProgramError, evaluate_role, validate_role
from .physical import PhysicalRobot

type JsonObject = dict[str, Any]


@dataclass(frozen=True)
class Limits:
    actions: int = 330
    decisions: int = 530
    recoveries: int = 5
    resume_denials: int = 3
    callbacks: int = 1700
    total_steps: int = 5_000_000
    role_steps: int = 20_000
    wall_s: float = 160
    extra_generations: int = 0


DEFAULT_LIMITS = Limits()


class Halt(Exception):
    def __init__(self, code: str, detail: str = "") -> None:
        self.code, self.detail = code, detail
        super().__init__(code)


def _command(proposal: JsonObject) -> JsonObject:
    name, arg = proposal.get("name"), proposal.get("arg")

    def number(v: Any) -> bool:
        return type(v) in (int, float) and isfinite(v)

    if name == "move_to":
        valid = type(arg) is list and len(arg) == 3 and all(number(v) for v in arg)
    elif name == "wait":
        valid = number(arg) and 0 < arg <= 1
    elif name in ("open_gripper", "close_gripper"):
        valid = arg is None
    else:
        valid = False
    if not valid:
        raise ValueError("Invalid primitive name or argument")
    return {"name": name, "arg": arg}


class Session:
    def __init__(
        self,
        programs: dict[str, str],
        robot: PhysicalRobot,
        goal: JsonObject,
        mode: str,
        stream: TextIO,
        limits: Limits = DEFAULT_LIMITS,
        regenerate: Callable[[JsonObject, int], dict[str, str]] | None = None,
    ) -> None:
        if mode not in {"policy_only", "shadow", "active"}:
            raise ValueError("Unknown study mode")
        self.programs, self.robot, self.goal = dict(programs), robot, goal
        self.mode, self.stream, self.limits, self.regenerate = (
            mode,
            stream,
            limits,
            regenerate,
        )
        self.owner = "policy"
        self.memory = {r: {} for r in ("policy", "monitor", "recovery")}
        self.epoch = 0
        self.recoveries = 0
        self.denials = 0
        self.actions = 0
        self.decisions = 0
        self.extras = 0
        self.events = 0
        self.steps, self.invocations, self.seconds = Counter(), Counter(), Counter()
        self.notices = Counter()
        self.history = deque(maxlen=4)
        self.intent, self.cmd, self.alert, self.obs, self.previous = {}, {}, {}, {}, {}
        self.pending, self.in_motion_error = None, None
        self.shadow_disabled = False
        self.grant_time = None
        self.started = monotonic()

    def log(self, event: str, **values: Any) -> None:
        self.events += 1
        rec = dict(
            n=self.events,
            event=event,
            owner=self.owner,
            epoch=self.epoch,
            seq=self.actions,
            sim_time=self.obs.get("sim_time"),
            **values,
        )
        self.stream.write(
            json.dumps(rec, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        )
        self.stream.flush()

    def invoke(self, role: str, event: str) -> JsonObject:
        if monotonic() - self.started > self.limits.wall_s:
            raise Halt("runtime_wall_budget")
        if (
            sum(self.invocations.values()) >= self.limits.callbacks
            or sum(self.steps.values()) >= self.limits.total_steps
        ):
            raise Halt("runtime_compute_budget")
        ctx = dict(
            role=role,
            owner=self.owner,
            epoch=self.epoch,
            event=event,
            obs=self.obs,
            previous=self.previous,
            goal=self.goal,
            memory=self.memory[role],
            intent=self.intent,
            cmd=self.cmd,
            last=self.history[-1] if self.history else {},
            history=list(self.history),
            alert=self.alert,
            count=self.recoveries,
        )
        self.invocations[role] += 1
        begin = monotonic()
        try:
            out, steps = evaluate_role(
                self.programs[role],
                ctx,
                max_steps=min(
                    self.limits.role_steps,
                    self.limits.total_steps - sum(self.steps.values()),
                ),
            )
        except ProgramError as exc:
            self.steps[role] += exc.record.get("language_steps", 0)
            raise Halt(role + "_" + exc.code, str(exc)) from exc
        finally:
            self.seconds[role] += monotonic() - begin
        self.steps[role] += steps
        if not isinstance(out.get("mem"), dict):
            raise Halt(role + "_output_contract", "mem must be a dictionary")
        self.memory[role] = out["mem"]
        return out

    def monitor(self, event: str) -> JsonObject | None:
        if self.mode == "policy_only" or self.shadow_disabled:
            return None
        try:
            out = self.invoke("monitor", event)
            decision = out.get("decision")
            if decision not in ("pass", "unknown", "alarm") or not isinstance(
                out.get("evidence"), dict
            ):
                raise Halt("monitor_output_contract", "decision or evidence is invalid")
        except Halt as exc:
            if self.mode != "shadow":
                raise
            self.log("shadow_monitor_error", code=exc.code, detail=exc.detail)
            self.shadow_disabled = True
            return None
        self.notices[decision] += 1
        self.log(
            "monitor",
            phase=event,
            decision=decision,
            evidence=out["evidence"],
            observation_time=self.obs["sim_time"],
        )
        if decision == "alarm" or (event in ("resume", "finish") and decision != "pass"):
            return dict(
                event=event,
                intent=self.intent,
                cmd=self.cmd,
                evidence=out["evidence"],
                time=self.obs["sim_time"],
                seq=self.actions,
            )
        return None

    def during(self, obs: JsonObject) -> None:
        self.obs = obs
        if self.in_motion_error is not None:
            return
        try:
            signal = self.monitor("during")
        except Halt as exc:
            self.in_motion_error = exc
            return
        if signal is not None and self.pending is None:
            self.pending = signal

    def handoff(self, signal: JsonObject | None) -> bool:
        if signal is None or self.mode != "active":
            return False
        self.alert = signal
        if self.owner == "recovery":
            self.log("recovery_notice", trigger=signal)
        else:
            if self.recoveries >= self.limits.recoveries:
                raise Halt("recovery_budget")
            self.recoveries += 1
            self.grant_time = self.obs["sim_time"]
            self.epoch += 1
            self.owner = "recovery"
            self.memory["policy"] = {}
            self.memory["recovery"] = {}
            self.denials = 0
            self.log("grant_recovery", trigger=signal)
        return True

    def act(self, out: JsonObject) -> None:
        try:
            self.cmd = _command(out)
        except ValueError as exc:
            raise Halt(self.owner + "_output_contract", str(exc)) from exc
        self.previous = self.obs
        owner = self.owner
        self.log("proposal", cmd=self.cmd, intent=self.intent)
        if self.handoff(self.monitor("pre")):
            # A vetoed command never runs; discard the actor's speculative state.
            # For an already-owned recovery, rerun with its previous committed memory.
            if owner == "recovery":
                self.memory[owner] = self.committed
                self.denials += 1
                if self.denials >= self.limits.resume_denials:
                    raise Halt("recovery_repeated_veto")
            return
        if self.actions >= self.limits.actions:
            raise Halt("action_budget")
        self.actions += 1
        self.pending = self.in_motion_error = None
        self.log("action_start", cmd=self.cmd, intent=self.intent)
        name, arg = self.cmd["name"], self.cmd["arg"]
        # name is checked against the four public primitives.
        receipt = getattr(self.robot, name)(arg) if arg is not None else getattr(self.robot, name)()
        self.obs = receipt["observation"]
        fact = dict(
            name=name,
            arg=arg,
            ok=receipt["success"],
            error_code=receipt["error_code"],
            time=self.obs["sim_time"],
            seq=self.actions,
            owner=owner,
        )
        self.history.append(fact)
        self.log("action_end", fact=fact)
        if self.in_motion_error is not None:
            raise self.in_motion_error
        post = self.monitor("post")
        self.handoff(self.pending or post)

    def terminal(self, kind: str) -> None:
        self.cmd = {}
        if kind == "done" and self.owner == "policy":
            if not self.handoff(self.monitor("finish")):
                raise Halt("policy_done")
        elif kind == "resume" and self.owner == "recovery":
            self.obs = self.robot.observe()
            # Keep the pre-action frame for an independent temporal comparison.
            signal = self.monitor("resume")
            if (
                self.obs["sim_time"] <= self.grant_time
                or self.previous["sim_time"] >= self.obs["sim_time"]
            ) and signal is None:
                signal = dict(
                    event="resume",
                    intent=self.intent,
                    cmd={},
                    evidence={"reason": "no_new_sensor_time_since_grant"},
                    time=self.obs["sim_time"],
                    seq=self.actions,
                )
            if signal:
                self.alert = signal
                self.denials += 1
                self.log("resume_denied", trigger=signal)
                if self.denials >= self.limits.resume_denials:
                    raise Halt("resume_denial_budget")
            else:
                self.owner = "policy"
                self.epoch += 1
                self.memory["policy"] = {}
                self.memory["recovery"] = {}
                self.cmd, self.intent, self.alert = {}, {}, {}
                self.log(
                    "resume_policy",
                    fresh_time=self.obs["sim_time"],
                    comparison_time=self.previous["sim_time"],
                    policy_memory={},
                )
        else:
            raise Halt(self.owner + "_output_contract", "Illegal terminal action " + str(kind))

    def replan(self, reason: str) -> None:
        if self.owner != "recovery":
            raise Halt("policy_output_contract", "Only recovery can escalate")
        self.log("escalation_request", reason=reason, trigger=self.alert)
        if self.regenerate is None or self.extras >= self.limits.extra_generations:
            raise Halt("escalation_budget", reason)
        self.extras += 1
        evidence = dict(
            reason=reason,
            latest=self.obs,
            recent_actions=list(self.history),
            alert=self.alert,
        )
        try:
            replacement = self.regenerate(evidence, self.extras)
        except Exception as exc:
            raise Halt(
                "replan_generation_error",
                type(exc).__name__ + ": " + str(getattr(exc, "code", "")),
            ) from exc
        self.validate(replacement)
        self.programs = dict(replacement)
        self.epoch += 1
        self.owner = "policy"
        self.memory = {r: {} for r in self.memory}
        self.cmd, self.intent, self.alert = {}, {}, {}
        self.previous, self.obs = self.obs, self.robot.observe()
        self.log("new_bundle", attempt=self.extras)

    def validate(self, programs: dict[str, str]) -> None:
        if set(programs) != {"policy", "monitor", "recovery"}:
            raise Halt("bundle_output_contract")
        for role, source in programs.items():
            try:
                validate_role(source)
            except ProgramError as exc:
                raise Halt(role + "_" + exc.code, str(exc)) from exc

    def run(self) -> JsonObject:
        status = detail = ""
        try:
            self.validate(self.programs)
            self.previous = self.obs = self.robot.observe()
            self.robot.set_sample_hook(self.during)
            while self.decisions < self.limits.decisions:
                self.decisions += 1
                self.committed = self.memory[self.owner]
                out = self.invoke(self.owner, "decision")
                kind = out.get("kind")
                self.intent = out.get("intent", {})
                if not isinstance(self.intent, dict):
                    raise Halt(self.owner + "_output_contract", "intent must be a dictionary")
                self.log("actor_output", role=self.owner, decision=out)
                if kind == "act":
                    self.act(out)
                elif kind == "stop":
                    raise Halt(self.owner + "_stop", str(out.get("reason", ""))[:512])
                elif kind == "escalate":
                    self.replan(str(out.get("reason", ""))[:512])
                else:
                    self.terminal(kind)
            raise Halt("decision_budget")
        except Halt as exc:
            status, detail = exc.code, exc.detail
        finally:
            self.robot.set_sample_hook(None)
        self.log("runtime_end", status=status, detail=detail)
        return dict(
            status=status,
            detail=detail,
            mode=self.mode,
            decisions=self.decisions,
            primitive_actions=self.actions,
            recoveries=self.recoveries,
            extra_generation_attempts=self.extras,
            invocations=dict(self.invocations),
            language_steps=dict(self.steps),
            interpreter_wall_s=dict(self.seconds),
            monitor_decisions=dict(self.notices),
            runtime_wall_s=monotonic() - self.started,
            events=self.events,
        )
