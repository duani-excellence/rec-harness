"""Compute frozen experiment contrasts for matched endpoint forecasts after all predictions."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .metrics import Record, paired_intervals, summarize

FACTORS = {
    'teacher_model_uniform_C_minus_A': {'C': 1, 'A': -1},
    'teacher_model_designed_D_minus_B': {'D': 1, 'B': -1},
    'teacher_design_data_B_minus_A': {'B': 1, 'A': -1},
    'teacher_design_teacher_D_minus_C': {'D': 1, 'C': -1},
    'model_main': {'C': 0.5, 'A': -0.5, 'D': 0.5, 'B': -0.5},
    'design_main': {'B': 0.5, 'A': -0.5, 'D': 0.5, 'C': -0.5},
    'interaction': {'A': 1, 'B': -1, 'C': -1, 'D': 1},
    'full_D_minus_A': {'D': 1, 'A': -1},
    'full_D_minus_Human': {'D': 1, 'Human': -1},
    'full_D_minus_Heuristic': {'D': 1, 'Heuristic': -1},
    'data_A_minus_Human': {'A': 1, 'Human': -1},
    'data_A_minus_Heuristic': {'A': 1, 'Heuristic': -1},
}
ARMS = ('ref', 'fix1', 'fix2', 'joint')


def _index(rows: list[Record]) -> tuple[dict, dict]:
    grouped = defaultdict(lambda: defaultdict(dict))
    truths = {}
    for r in rows:
        key = (r['group'], r['budget'])
        scene, arm = r['scene'], r['arm']
        cell = grouped[key][scene]
        if arm in cell:
            raise ValueError(f'Duplicate prediction: {key}, {scene}, {arm}')
        cell[arm] = r
        if r['y'] not in (0, 1):
            raise ValueError('Expected binary physical outcome')
        if truths.setdefault((scene, arm), (r['stratum'], r['y'])) != (r['stratum'], r['y']):
            raise ValueError('Test result or stratum differs across groups')
    if not grouped:
        raise ValueError('Empty predictions')
    scenes = {scene for scene, _ in truths}
    for cells in grouped.values():
        if set(cells) != scenes:
            raise ValueError('Groups must use identical scenes')
        for cell in cells.values():
            if set(cell) != set(ARMS) or len({r['stratum'] for r in cell.values()}) != 1:
                raise ValueError('Incomplete or inconsistent reference / correction factorial')
    return grouped, truths


def _candidate_rows(cell: dict, candidates: tuple[str, ...]) -> list[Record]:
    ref = cell['ref']
    scored = ref['group'] != 'Heuristic'
    return [
        dict(scene=ref['scene'], candidate=arm, stratum=ref['stratum'],
             y_ref=int(ref['y']), y_alt=int(cell[arm]['y']),
             p_ref=float(ref['p']) if scored else None,
             p_alt=float(cell[arm]['p']) if scored else None,
             effect=float(cell[arm]['effect']))
        for arm in candidates
    ]


def _interaction(cell: dict) -> Record:
    ref = cell['ref']
    y = [int(cell[a]['y']) for a in ARMS]
    result = dict(scene=ref['scene'], stratum=ref['stratum'], y=y,
                  interaction=y[3] - y[1] - y[2] + y[0],
                  joint_only=bool(y == [0, 0, 0, 1]))
    if ref['group'] != 'Heuristic':
        p = [float(cell[a]['p']) for a in ARMS]
        result['predicted_interaction'] = p[3] - p[1] - p[2] + p[0]
        result['interaction_absolute_error'] = abs(
            result['interaction'] - result['predicted_interaction']
        )
    return result


def _write(path: Path, obj: object) -> None:
    with path.open('x') as fp:
        json.dump(obj, fp, indent=2, allow_nan=False, ensure_ascii=False)
        fp.write('\n')


def _gate(curves: list[Record], intervals: list[Record]) -> dict:
    """Apply the preregistered primary panel and the advancement conditions only."""
    contrast_rows = {
        (s['contrast'], s['panel']): s for s in intervals if s['budget'] == 48
    }
    arm = next((r for r in curves if r['budget'] == 48 and r['group'] == 'D'
                and r['panel'] == 'single'), None)
    required = [
        ('full_D_minus_A', 'all', 'brier'),
        ('full_D_minus_A', 'single', 'effect_mae'),
        ('full_D_minus_Heuristic', 'single', 'regret'),
    ]
    conditions = {}
    for name, panel, metric in required:
        point = contrast_rows.get((name, panel), {}).get(metric)
        passes = bool(point and point['mean'] < 0 and (
            metric == 'regret' or (point['ci95'] and point['ci95'][1] < 0)))
        conditions[f'{panel}_{metric}'] = {
            'passes': passes, 'comparison': name, 'paired_difference': point,
        }
    conditions['distinct_single_fix_outcomes'] = {
        'passes': bool(arm and arm['discriminating_scenes'] >= 5),
        'scenes': arm['discriminating_scenes'] if arm else None,
    }
    conditions['complete_test'] = {'passes': bool(arm and arm['scenes'] == 30)}
    return {'advance': all(c['passes'] for c in conditions.values()),
            'budget': 48, 'conditions': conditions}


def analyze(rows: list[Record], out_dir: Path) -> dict:
    """Score without fitting. All input cells must be from completely frozen predictions."""
    grouped, truths = _index(rows)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    curves, all_scenes, interaction, strata, intervals = [], [], [], [], []
    matched = defaultdict(dict)
    summary = {}
    for (group, budget), cases in sorted(grouped.items()):
        effects = [_interaction(cell) for cell in cases.values()]
        interaction.extend(dict(group=group, budget=budget, **item) for item in effects)
        for panel, options in [('single', ('fix1', 'fix2')), ('all', ARMS[1:])]:
            pairs = [pair for cell in cases.values() for pair in _candidate_rows(cell, options)]
            tag = dict(group=group, budget=budget, panel=panel)
            scores, by_scene = summarize(pairs)
            if panel == 'all' and group != 'Heuristic':
                scores['interaction_mae'] = float(np.mean([
                    e['interaction_absolute_error'] for e in effects
                ]))
            curves.append({**tag, **scores})
            all_scenes.extend({**tag, **s} for s in by_scene)
            matched[panel, budget][group] = by_scene
            for stratum in sorted({pair['stratum'] for pair in pairs}):
                stats, _ = summarize([r for r in pairs if r['stratum'] == stratum])
                strata.append({**tag, 'stratum': stratum, **stats})
        if not summary:
            summary = {
                'independent_scenes': len(cases),
                'strict_reference_successes': sum(e['y'][0] for e in effects),
                'oracle_best_single_successes_including_reference': sum(
                    max(e['y'][:3]) for e in effects
                ),
                'oracle_best_all_successes_including_reference': sum(
                    max(e['y']) for e in effects
                ),
                'joint_only_rescues': sum(e['joint_only'] for e in effects),
                'strict_successes_by_arm': {
                    arm: sum(e['y'][i] for e in effects) for i, arm in enumerate(ARMS)
                },
                'signed_interaction_frequency': {
                    str(k): sum(e['interaction'] == k for e in effects) for k in range(-2, 3)
                },
            }
    for (panel, budget), arm_map in matched.items():
        for fixed_group in ('Human', 'Heuristic'):
            if fixed_group not in arm_map:
                fixed = [value[fixed_group] for (p, _), value in matched.items()
                         if p == panel and fixed_group in value]
                if fixed:
                    arm_map[fixed_group] = fixed[0]
        for name, contrast in FACTORS.items():
            if set(contrast) <= arm_map.keys():
                intervals.append(dict(panel=panel, budget=budget, contrast=name,
                                      **paired_intervals(arm_map, contrast)))
    summary['prediction_rows'] = len(rows)
    summary['distinct_physical_endpoints'] = len(truths)
    _write(out_dir / 'p3_gate.json', _gate(curves, intervals))
    _write(out_dir / 'physical_summary.json', summary)
    _write(out_dir / 'learning_curves.json', curves)
    _write(out_dir / 'strata.json', strata)
    _write(out_dir / 'paired_contrasts.json', intervals)
    _write(out_dir / 'interactions.json', interaction)
    _write(out_dir / 'per_scene.json', all_scenes)
    return summary
