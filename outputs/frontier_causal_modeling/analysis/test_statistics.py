"""Artificial unit checks for grouping and metrics. Never entered into experiment data."""

import numpy as np
import pytest

from .baselines import DataModel, HeuristicModel, HumanModel
from .metrics import scene_score
from .study import analyze


def _score(effects, truth):
    return scene_score([
        {'scene': 'fixture', 'candidate': i, 'y_ref': 0, 'y_alt': y,
         'p_ref': 0, 'p_alt': p, 'effect': p}
        for i, (p, y) in enumerate(zip(effects, truth, strict=True))
    ])


def test_single_scene_scoring():
    s = _score([1, 0, 1], [1, 0, 1])
    assert s['brier'] == s['effect_mae'] == s['regret'] == 0
    assert s['rank_spearman'] == pytest.approx(1)
    assert s['top1_when_discriminating'] == s['choice_success'] == 1
    tied = _score([0.25, 0.25], [1, 0])
    assert tied['regret'] == tied['choice_success'] == 0.5
    assert tied['brier'] == pytest.approx((0.75**2 + 0.25**2) / 3)
    assert tied['rank_spearman'] is None
    assert _score([0, 0], [1, 0])['regret'] == 1


def test_analyze_nested_factorial(tmp_path):
    rows = [
        dict(scene=s, arm=a, stratum='demo', group=g, budget=48,
             y=y, p=y, effect=y)
        for s in ['fixture_1', 'fixture_2']
        for g in ['A', 'B', 'C', 'D', 'Human', 'Heuristic']
        for a, y in zip(['ref', 'fix1', 'fix2', 'joint'], [0, 1, 0, 1], strict=True)
    ]
    report = analyze(rows, tmp_path)
    assert report['independent_scenes'] == 2
    assert report['distinct_physical_endpoints'] == 8
    with pytest.raises(ValueError, match='Duplicate'):
        analyze(rows + [rows[-1]], tmp_path)


def test_comparator_prediction_uses_frozen_state():
    position = [[0.48, 0, 0.2 + 0.04 * k] for k in range(6)]
    frame = {'k': 2, 'p': position, 'q': [[1, 0, 0, 0]] * 6,
             'v': [[0] * 3] * 6, 'w': [[0] * 3] * 6, 'table': [1] * 6}
    zero = np.zeros((6, 3)).tolist()
    shift = np.zeros((6, 3)).tolist()
    shift[1] = [18, 0, 0]
    for model in [DataModel(), HumanModel(), HeuristicModel()]:
        model.fit([{'state': frame, 'intervention': plan, 'y': y}
                   for plan, y in [(zero, 1), (shift, 0)]])
        assert 0 <= model.predict(frame, shift) < model.predict(frame, zero) <= 1
        assert model.predict_effect(frame, shift, zero) > 0
