"""Recompute every physical verdict and check the stored benchmark grid and traces."""

import gzip
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import yaml

from .recording import to_json
from .score import evaluate


def verify(root: Path) -> list[dict]:
    plan = json.loads((root / "protocol.json").read_text())
    actual = Counter()
    summaries = []
    with closing(sqlite3.connect(f"file:{root}/episodes/episodes.sqlite3?mode=ro", uri=True)) as db:
        index = dict(db.execute("SELECT episode_id,status FROM episodes"))
    for fp in sorted((root / "episodes").glob("*/episode.json")):
        item = json.loads(fp.read_text())
        eid, task = item["episode_id"], item["task"]
        if eid != fp.parent.name or index.pop(eid, None) != item["status"]:
            raise ValueError(f"Episode index mismatch for {eid}")
        actual[(task, item["seed"])] += 1
        frozen = (root / "task_configs" / (task + ".yaml")).read_bytes()
        cfg = yaml.safe_load(frozen)
        if hashlib.sha256(frozen).hexdigest() != plan["config_sha256"][task]:
            raise ValueError(f"Task configuration changed for {task}")
        if yaml.safe_load((fp.parent / "task.yaml").read_text()) != cfg:
            raise ValueError(f"Episode configuration changed for {eid}")
        if item.get("initial_state_fingerprint"):
            initial = json.loads((fp.parent / "initial_state.json").read_text())
            if (
                hashlib.sha256(to_json(initial).encode()).hexdigest()
                != item["initial_state_fingerprint"]
            ):
                raise ValueError(f"Initial fingerprint mismatch for {eid}")
            traj = root / "trajectories" / eid
            actions = [json.loads(x) for x in (traj / "actions.jsonl").read_text().splitlines()]
            ids = [e["id"] for e in actions if e["event"] == "action_started"]
            ends = [e["id"] for e in actions if e["event"] != "action_started"]
            if ids != ends or len(ids) != len(set(ids)) or len(ids) != item["actions"]:
                raise ValueError(f"Action trace mismatch for {eid}")
            if item["success"] is not None:
                with gzip.open(traj / "physics.jsonl.gz", "rt") as stream:
                    snapshots = [json.loads(line) for line in stream]
                verdict = evaluate(cfg, snapshots)
                if verdict != dict(
                    success=item["success"], reason=item["failure_reason"], metrics=item["metrics"]
                ):
                    raise ValueError(f"Independent replay mismatch for {eid}")
                if snapshots[-1] != json.loads((fp.parent / "final_state.json").read_text()):
                    raise ValueError(f"Final physical state mismatch for {eid}")
            for line in (traj / "observations.jsonl").read_text().splitlines():
                obs = json.loads(line)
                if set(obs) != {"tcp_xyz", "gripper_width", "sim_time", "objects"}:
                    raise ValueError(f"Unexpected public observation field in {eid}")
                if any(
                    t["visibility"] == "UNKNOWN" and t["position"] is not None
                    for t in obs["objects"]
                ):
                    raise ValueError(f"Unknown observation has a reported position in {eid}")
        summaries.append(item)
    expected = Counter((task, seed) for task in plan["tasks"] for seed in plan["seeds"])
    if index or actual != expected:
        raise ValueError("Acceptance grid or episode index is incomplete or duplicated")
    return summaries
