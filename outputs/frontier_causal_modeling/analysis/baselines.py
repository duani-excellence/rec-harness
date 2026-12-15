"""Restricted-input comparators. No simulator, evaluator, sequence IDs, or test labels."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import expit
from scipy.spatial.distance import cdist

Frame = dict[str, Any]
Plan = list[list[float]]
SIDE = 40.0  # measured in millimetres
TARGET = np.array([480.0, 0.0])


def _commands(state: Frame, plan: Plan) -> tuple[int, np.ndarray, np.ndarray]:
    cut = int(state['k']) - 1
    if not 0 <= cut < 6:
        raise ValueError('Expected stage 1 through 6')
    actions = np.asarray(plan, dtype=float)
    if actions.shape != (6, 3):
        raise ValueError('Expected a six-stage XYZ plan')
    measured = np.asarray(state['p'], dtype=float) * 1000
    # Combine observed previous placements and future requested target locations.
    locations = actions[:, :2].copy()
    locations[:cut] = measured[:cut, :2] - TARGET
    return cut, actions, locations


def _summaries(x: np.ndarray) -> list[float]:
    return [float(x.max()), float(x.mean()), float(x.std()), float(x.min())]


def _features(state: Frame, plan: Plan) -> tuple[np.ndarray, ...]:
    cut, actions, locations = _commands(state, plan)
    # Generic sequence statistics shared across stages, independent of success rules.
    future = actions[cut:]
    amplitude = np.linalg.norm(locations, axis=1)
    delta = np.linalg.norm(np.diff(locations, axis=0), axis=1)
    aggregate = np.array([
        *_summaries(amplitude),
        *_summaries(delta),
        *_summaries(future[:, 2]),
        *_summaries(np.linalg.norm(future, axis=1)),
        *np.abs(locations).max(axis=0),
        *np.abs(locations).mean(axis=0),
    ])
    sequence = np.r_[actions.ravel(), locations.ravel(), amplitude, delta]
    history = np.zeros((6, 8))
    present = np.asarray(state['p'], dtype=float)
    previous = present[:cut] * 1000
    history[:cut, :2] = previous[:, :2] - TARGET
    history[:cut, 2] = previous[:, 2] - 200 - SIDE * np.arange(cut)
    history[:cut, 3] = np.linalg.norm(np.asarray(state['q'])[:cut, 1:3], axis=1)
    history[:cut, 4] = np.linalg.norm(np.asarray(state['v'])[:cut], axis=1)
    history[:cut, 5] = np.linalg.norm(np.asarray(state['w'])[:cut], axis=1)
    history[:cut, 6] = np.asarray(state['table'])[:cut]
    history[:cut, 7] = 1
    return aggregate, sequence, np.r_[history.ravel(), present.ravel(), cut]


class _Predictor:
    def fit(self, training_data: list[dict]) -> None:
        """Fixed analytical comparators have no learned parameters."""
        return None

    def predict(self, state: Frame, intervention: Plan) -> float:
        raise NotImplementedError

    def predict_effect(self, state: Frame, reference: Plan, alternative: Plan) -> float:
        return self.predict(state, alternative) - self.predict(state, reference)


class DataModel(_Predictor):
    """Kernel ridge regression on structured data, with a constant unpenalized intercept."""

    def fit(self, training_data: list[dict]) -> None:
        groups = [_features(row['state'], row['intervention']) for row in training_data]
        if not groups:
            raise ValueError('At least one physical outcome is required')
        self.blocks = []
        for matrix in map(np.asarray, zip(*groups, strict=True)):
            std = matrix.std(axis=0)
            active = std > 1e-8
            # Drop constant columns and clip by training statistics to bound extrapolation.
            scale = std[active]
            center = matrix.mean(axis=0)[active]
            x = np.clip((matrix[:, active] - center) / scale, -4, 4)
            self.blocks.append((active, center, scale, x))
        k = self._kernel([block[-1] for block in self.blocks])
        y = np.array([float(row['y']) for row in training_data])
        targets = np.column_stack([y, np.ones_like(y)])
        a, b = np.linalg.solve(k + 0.12 * np.eye(len(y)), targets).T
        self.bias = a.sum() / b.sum()
        self.alpha = a - self.bias * b

    def _kernel(self, features: list[np.ndarray]) -> np.ndarray:
        parts = []
        for part, (_, _, _, x) in zip(features, self.blocks, strict=True):
            d2 = cdist(part, x, metric='sqeuclidean') / max(x.shape[1], 1)
            parts.append((np.exp(-d2 / 2) + np.exp(-d2 / 0.5)) / 2)
        return 0.5 * parts[0] + 0.35 * parts[1] + 0.15 * parts[2]

    def predict(self, state: Frame, intervention: Plan) -> float:
        parts = [
            np.clip((v[mask] - center) / scale, -4, 4)[None, :]
            for v, (mask, center, scale, _) in zip(
                _features(state, intervention), self.blocks, strict=True
            )
        ]
        return float(np.clip(self.bias + self._kernel(parts)[0] @ self.alpha, 0, 1))


class HumanModel(_Predictor):
    """Quasistatic, equal-mass stability proxy using only stated geometry and commands."""

    def predict(self, state: Frame, intervention: Plan) -> float:
        cut, commands, xy = _commands(state, intervention)
        half = SIDE / 2
        # For every intermediate tower, project the upper stack centroid onto the
        # overlap of the two touching, axis-aligned square faces at each interface.
        margin = half - np.max(np.abs(xy))
        for stop in range(2, 7):
            for gap in range(1, stop):
                centroid = xy[gap:stop].mean(axis=0)
                separation = np.max(np.abs(xy[gap - 1:gap + 1] - centroid))
                margin = min(margin, half - separation)
        # A fixed 10:1 lateral-to-drop drift allowance and soft transition of a
        # tenth of a cube side. No threshold is taken from the physical evaluator.
        height = max(0.0, 8.0 + float(commands[cut:, 2].max()))
        return float(expit((margin - 0.10 * height) / (SIDE * 0.10)))


class HeuristicModel(_Predictor):
    """Rank corrections by reduction in the largest remaining command deviation."""

    def predict(self, state: Frame, intervention: Plan) -> float:
        cut, commands, _ = _commands(state, intervention)
        magnitude = np.linalg.norm(commands[cut:], axis=1).max()
        return float(1 / (1 + magnitude / SIDE))
