"""Policy-visible observations, assembled solely from RGB-D and proprioception."""

from copy import deepcopy
from math import dist

from .tracker import MultiObjectTracker


class Observations:
    def __init__(self, tracker: MultiObjectTracker, cube_size: float) -> None:
        self.tracker = tracker
        self.cube_size = cube_size
        self.held_hint: str | None = None
        self._cached: dict | None = None

    def before_close(self) -> None:
        """Tie a candidate visual track to the public tool pose for data association."""
        if self._cached is None:
            return
        tcp = self._cached["tcp_xyz"]
        candidates = [
            (dist(t["position"], tcp), t["track_id"])
            for t in self._cached["objects"]
            if t["position"] is not None
        ]
        distance, track = min(candidates, default=(float("inf"), None))
        self.held_hint = track if distance <= self.cube_size * 0.75 else None

    def capture(self, proprio: dict) -> dict:
        if self._cached is None or self._cached["sim_time"] != proprio["sim_time"]:
            tracks = self.tracker.observe(
                proprio["sim_time"], robot_state=proprio, held_track_id=self.held_hint
            )
            self._cached = {**proprio, "objects": tracks}
        return deepcopy(self._cached)
