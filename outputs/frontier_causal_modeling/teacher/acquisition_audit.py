"""Describe the two already-frozen acquisition orders without reading any outcomes."""
from itertools import combinations
import json
from math import hypot
from pathlib import Path
from statistics import mean

PROTOCOL = Path(__file__).resolve().parents[1] / "protocol"


def load(name):
    return json.loads((PROTOCOL / (name + ".json")).read_bytes())


def describe(plans):
    magnitudes = [max(hypot(x, y) for x, y, z in plan) for plan in plans]
    changed = [sum(any(row) for row in plan) for plan in plans]
    contrast_pairs = sum(
        sum(a != b for a, b in zip(first, second, strict=True)) == 1
        for first, second in combinations(plans, 2)
    )
    return dict(mean_max_xy_mm=mean(magnitudes), mean_nonzero_rows=mean(changed),
                multirow_plans=sum(n>1 for n in changed),
                pairs_differing_in_exactly_one_row=contrast_pairs)


def profile():
    pool = load("candidate_pool")
    teacher = load("teacher_selection")["result"]
    random = load("uniform")["indices"]
    report = {}
    for size in [12, 24, 48]:
        report[size] = dict(overlap=len(set(teacher[:size]).intersection(random[:size])),
                            teacher=describe([pool[i] for i in teacher[:size]]),
                            uniform=describe([pool[i] for i in random[:size]]))
    return dict(unit="Unique candidate index in each acquisition prefix. Pair counts are unordered within a prefix, without matching layouts. Each row is one transfer XYZ command offset. Outcome labels are not used.", results=report)


if __name__=="__main__":
    print(json.dumps(profile(), indent=2))
