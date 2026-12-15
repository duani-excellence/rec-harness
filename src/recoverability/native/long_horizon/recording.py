"""Append-only episode evidence and the policy-facing robot view."""

import gzip
import json
from contextlib import ExitStack
from pathlib import Path
from time import monotonic
from typing import Any, TextIO
from uuid import uuid4

from ..perception import Cameras, png
from .observations import Observations
from .tracker import MultiObjectTracker
from .tracking_metrics import TrackingMetrics
from .world import TabletopWorld


def to_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True
    )


def append(stream: TextIO, value: Any) -> None:
    stream.write(to_json(value) + "\n")


class EpisodeBudget(TimeoutError):
    pass


class Recorder:
    def __init__(
        self,
        world: TabletopWorld,
        cfg: dict,
        root: Path,
        episode_id: str,
        streams: ExitStack,
        started: float,
    ):
        self.world, self.cfg = world, cfg
        self.cameras = Cameras(world.model, world.data, cfg, world.cube_size)
        self.sensor = Observations(
            MultiObjectTracker(self.cameras, cfg["palette"], world.cube_size), world.cube_size
        )
        self.tracking = TrackingMetrics(world.cube_size * 0.75)
        self.root, self.episode_id = root, episode_id
        self.frames = root / "frames" / episode_id
        self.frames.mkdir(parents=True)
        td = root / "trajectories" / episode_id
        td.mkdir(parents=True)
        self.actions = streams.enter_context((td / "actions.jsonl").open("x"))
        self.observations = streams.enter_context((td / "observations.jsonl").open("x"))
        self.events = streams.enter_context((td / "phases.jsonl").open("x"))
        self.physics = streams.enter_context(
            gzip.open(td / "physics.jsonl.gz", "xt", compresslevel=1)  # noqa: SIM115 - ExitStack
        )
        self.history: list[dict] = []
        self.last_observation = None
        self.action_count = self.frame_count = 0
        self.phase_name = "initialization"
        self.phase_fields: dict = {}
        self.started = started
        self.time_origin = float(world.data.time)

    def sample_physics(self) -> None:
        now = float(self.world.data.time)
        if self.history and now == self.history[-1]["sim_time"]:
            return
        snapshot = self.world.oracle()
        append(self.physics, snapshot)
        # Joint trajectories are in the compressed physical trace. Keep task state for scoring.
        self.history.append(
            {k: snapshot[k] for k in ("sim_time", "gripper_width", "objects", "contacts")}
        )

    def capture(self) -> dict:
        obs = self.sensor.capture(self.world.observe())
        if obs["sim_time"] != self.last_observation:
            self.sample_physics()
            self.tracking.sample(obs["objects"], self.history[-1])
            append(self.observations, obs)
            self.last_observation = obs["sim_time"]
        return obs

    def keyframe(self, label: str, metadata: dict) -> None:
        fname = f"{self.frame_count:03d}.png"
        (self.frames / fname).write_bytes(png(self.cameras.frame("front").rgb))
        append(
            self.events,
            dict(label=label, metadata=metadata, frame=fname, sim_time=float(self.world.data.time)),
        )
        self.events.flush()
        self.frame_count += 1

    def check_budget(self) -> None:
        budget = self.cfg
        if monotonic() - self.started > budget["wall_seconds"]:
            raise EpisodeBudget("wall_time_exhausted")
        if float(self.world.data.time) - self.time_origin > budget["sim_seconds"]:
            raise EpisodeBudget("simulation_time_exhausted")

    def act(self, name: str, args: list, operation) -> Any:
        self.check_budget()
        if self.action_count >= self.cfg["max_actions"]:
            raise EpisodeBudget("action_budget_exhausted")
        self.action_count += 1
        aid = uuid4().hex
        pre = self.capture()
        append(
            self.actions,
            dict(
                event="action_started",
                id=aid,
                action=name,
                arguments=args,
                sim_time=pre["sim_time"],
                phase=self.phase_name,
            ),
        )
        self.actions.flush()
        if name == "close_gripper":
            self.sensor.before_close()
        try:
            result = operation(*args)
            public = self.capture()
            if isinstance(result, dict) and "observation" in result:
                result = {**result, "observation": public}
            if name == "open_gripper":
                self.sensor.held_hint = None
            append(
                self.actions,
                dict(event="action_finished", id=aid, result=result, sim_time=public["sim_time"]),
            )
            self.actions.flush()
        except Exception as exc:
            append(
                self.actions,
                dict(
                    event="action_error",
                    id=aid,
                    error=type(exc).__name__,
                    message=str(exc),
                    sim_time=float(self.world.data.time),
                ),
            )
            raise
        self.check_budget()
        return result


class SceneRobot:
    """Baseline and generated programs share exactly the same public sensing and motion."""

    def __init__(self, recorder: Recorder):
        self._rec = recorder

    def observe(self) -> dict:
        return self._rec.act("observe", [], self._rec.capture)

    def locate(self, color: str) -> list[float] | None:
        """Compatibility lookup; use instance observations when a color is ambiguous."""

        def unique(requested: str) -> list[float] | None:
            candidates = [t for t in self._rec.capture()["objects"] if t["color"] == requested]
            return candidates[0]["position"] if len(candidates) == 1 else None

        return self._rec.act("locate", [color], unique)

    def move_to(self, xyz: list[float]) -> dict:
        return self._rec.act("move_to", [xyz], self._rec.world.move_to)

    def open_gripper(self) -> dict:
        return self._rec.act("open_gripper", [], lambda: self._rec.world.grip(True))

    def close_gripper(self) -> dict:
        return self._rec.act("close_gripper", [], lambda: self._rec.world.grip(False))

    def wait(self, seconds: float) -> dict:
        return self._rec.act("wait", [seconds], self._rec.world.wait)

    def phase(self, name: str, **fields: Any) -> None:
        self._rec.phase_name = name
        self._rec.phase_fields = fields.copy()
        self._rec.keyframe(name, fields)
