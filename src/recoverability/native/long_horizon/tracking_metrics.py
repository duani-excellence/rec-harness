"""Offline tracking diagnostics. These associations are never sent to the policy."""

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment


class TrackingMetrics:
    def __init__(self, matching_gate_m: float) -> None:
        self.gate = matching_gate_m
        self.last_track: dict[str, str] = {}
        self.ids: set[str] = set()
        self.switches = self.frames = self.possible = self.unmatched = self.unknown = 0
        self.errors: list[float] = []

    def sample(self, tracks: list[dict], truth: dict) -> None:
        self.frames += 1
        objects = truth["objects"]
        self.possible += len(objects)
        by_color = defaultdict(list)
        for track in tracks:
            self.ids.add(track["track_id"])
            if track["position"] is None:
                self.unknown += 1
            else:
                by_color[track["color"]].append(track)
        for color, observations in by_color.items():
            names = [n for n, obj in objects.items() if obj["color"] == color]
            if not names:
                self.unmatched += len(observations)
                continue
            positions = np.asarray([objects[n]["position"] for n in names])
            reported = np.asarray([t["position"] for t in observations])
            distances = np.linalg.norm(positions[:, None, :] - reported[None, :, :], axis=-1)
            rows, columns = linear_sum_assignment(distances)
            matched = 0
            for i, j in zip(rows, columns, strict=True):
                distance = distances[i, j]
                if distance > self.gate:
                    continue
                matched += 1
                name, track_id = names[i], observations[j]["track_id"]
                if name in self.last_track and self.last_track[name] != track_id:
                    self.switches += 1
                self.last_track[name] = track_id
                self.errors.append(float(distance))
            self.unmatched += len(observations) - matched

    def result(self) -> dict:
        return {
            "distinct_simulation_frames": self.frames,
            "object_frame_opportunities": self.possible,
            "matched": len(self.errors),
            "unknown_track_frames": self.unknown,
            "unmatched_visible_observations": self.unmatched,
            "track_ids_created": len(self.ids),
            "identity_switches": self.switches,
            "association_gate_m": self.gate,
            "mean_error_m": float(np.mean(self.errors)) if self.errors else None,
            "max_error_m": max(self.errors, default=None),
        }
