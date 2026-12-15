"""Strict binary outcomes. Score each pair and each independent physical scene."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from scipy.stats import rankdata

Record = dict[str, Any]
EPS = 1e-10
DRAWS = 5000
BOOT_SEED = 20261216


def mean_present(values: list[float | None]) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def ranks(y: np.ndarray, predictions: np.ndarray) -> float | None:
    """Spearman with average ranks. Flat observed or predicted effects are undefined."""
    if len(y) < 2 or np.ptp(y) == 0 or np.ptp(predictions) <= EPS:
        return None
    return float(np.corrcoef(rankdata(y), rankdata(predictions))[0, 1])


def scene_score(rows: list[Record]) -> Record:
    """One row per feasible alternative. Reference may be read at different decision times."""
    if len({s['scene'] for s in rows}) != 1 or len({s['candidate'] for s in rows}) != len(rows):
        raise ValueError('One scene with unique alternatives is required')
    y_ref = np.array([s['y_ref'] for s in rows], dtype=float)
    y_alt = np.array([s['y_alt'] for s in rows], dtype=float)
    if np.ptp(y_ref) > 0 or not set([*y_ref, *y_alt]) <= {0, 1}:
        raise ValueError('Each scenario must have one reference result and binary endpoints')
    truth = y_alt - y_ref
    scores = np.array([s['effect'] for s in rows], dtype=float)
    if not np.all(np.isfinite(scores)):
        raise ValueError('Invalid selection score')
    best = np.max(truth)
    preferred = scores >= scores.max() - EPS
    has_opportunity = best > 0
    discriminating = bool(np.ptp(truth) > 0)
    # In a decision tie with doing nothing, preserve the reference. For ties between
    # positive-scoring alternatives, integrate uniformly over maximizers analytically.
    acted = bool(scores.max() > EPS)
    gain = float(np.mean(truth[preferred])) if acted else 0.0
    fractional_hit = float(np.mean(truth[preferred] == best))
    result: Record = {
        'scene': rows[0]['scene'],
        'n_alternatives': len(rows),
        'reference_success': int(y_ref[0]),
        'best_gain': float(max(0, best)),
        'best_success': int(max(y_ref[0], y_alt.max())),
        'action': bool(acted),
        'best_candidates': [s['candidate'] for s, t in zip(rows, truth, strict=True) if t == best],
        'nominated': [s['candidate'] for s, t in zip(rows, preferred, strict=True) if t],
        'ties': bool(preferred.sum() > 1),
        'discriminating': discriminating,
        'rank_spearman': ranks(truth, scores),
        'top1_when_discriminating': fractional_hit if discriminating else None,
        'top1_all': fractional_hit,
        'gain': gain,
        'choice_success': float(y_ref[0] + gain),
        'regret': float(max(0, best) - gain),
        'recovered_if_recoverable': gain if has_opportunity else None,
        'unproductive_action': float(np.mean(truth[preferred] <= 0)) if acted else 0.0,
        'harm': float(np.mean(truth[preferred] < 0)) if acted else 0.0,
    }
    if rows[0].get('p_ref') is None:
        # Ranking-only heuristics have no outcome forecast or intervention units.
        return result
    p_ref = np.array([s['p_ref'] for s in rows], dtype=float)
    p_alt = np.array([s['p_alt'] for s in rows], dtype=float)
    if np.ptp(p_ref) > EPS:
        raise ValueError('All alternatives must share a single forecast for their common reference')
    p = np.r_[p_ref[0], p_alt]
    y = np.r_[y_ref[0], y_alt]
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError('Outcome predictions must be finite and between 0 and 1')
    result.update(
        brier=float(np.mean((p - y) ** 2)),
        brier_reference=float(np.mean((p_ref - y_ref) ** 2)),
        brier_alternative=float(np.mean((p_alt - y_alt) ** 2)),
        accuracy=float(np.mean((p >= 0.5) == y)),
        effect_mae=float(np.mean(abs(truth - scores))),
        effect_mse=float(np.mean((truth - scores) ** 2)),
        effect_identity_residual=float(np.mean(abs(scores - (p_alt - p_ref)))),
    )
    return result


METRICS = (
    'brier', 'brier_reference', 'brier_alternative', 'accuracy',
    'effect_mae', 'effect_mse', 'effect_identity_residual',
    'rank_spearman', 'top1_when_discriminating', 'top1_all', 'ties', 'action',
    'reference_success', 'recovered_if_recoverable', 'best_success',
    'choice_success', 'gain', 'regret', 'unproductive_action', 'harm',
)


def summarize(rows: list[Record]) -> tuple[Record, list[Record]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['scene']].append(row)
    scenes = [scene_score(items) for items in grouped.values()]
    summary = {
        'scenes': len(scenes), 'pairs': len(rows),
        'opportunities': sum(s['best_gain'] > 0 for s in scenes),
        'discriminating_scenes': sum(s['discriminating'] for s in scenes),
        'rank_defined_scenes': sum(s['rank_spearman'] is not None for s in scenes),
        'pooled_rank_descriptive': ranks(
            np.array([r['y_alt'] - r['y_ref'] for r in rows], dtype=float),
            np.array([r['effect'] for r in rows], dtype=float),
        ),
    }
    for metric in METRICS:
        summary[metric] = mean_present([s.get(metric) for s in scenes])
    return summary, scenes


def paired_intervals(
    all_scenes: dict[str, list[Record]], weights: dict[str, float],
) -> Record:
    """Linear contrasts on matched scene summaries only. Hold out all branches as a block."""
    maps = {arm: {s['scene']: s for s in all_scenes[arm]} for arm in weights}
    ids = sorted(next(iter(maps.values())))
    if not all(sorted(v) == ids for v in maps.values()):
        raise ValueError('Paired effects require matched scene ids')
    result: Record = {'weights': weights, 'bootstrap_draws': DRAWS, 'seed': BOOT_SEED}
    for metric in ('brier', 'accuracy', 'effect_mae', 'top1_when_discriminating', 'regret',
                   'choice_success', 'recovered_if_recoverable'):
        values = [
            sum(weights[k] * maps[k][i][metric] for k in weights)
            for i in ids if all(maps[k][i].get(metric) is not None for k in weights)
        ]
        if not values:
            result[metric] = None
            continue
        scores = np.array(values)
        rng = np.random.default_rng(BOOT_SEED)
        draws = rng.choice(scores, size=(DRAWS, len(scores))).mean(axis=1)
        result[metric] = {
            'n_scenes': len(values),
            'mean': float(scores.mean()),
            'ci95': [float(x) for x in np.quantile(draws, [0.025, 0.975])]
            if len(scores) > 1 else None,
        }
    return result
