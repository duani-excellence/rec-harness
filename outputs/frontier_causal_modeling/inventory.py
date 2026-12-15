"""Merge all paid modelling and physical costs. No simulator or model invocation."""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT / path).read_bytes())


def lines(path):
    return [json.loads(s) for s in (ROOT / path).read_text().splitlines()]


def summarize(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=False)
    native = read("native_control/native_equivalence.json")
    earlier = read("audit/verified.json")
    later = read("online/audit/summary.json")
    assert earlier["passed"] and later["passed"]
    rows = []
    for r in lines("audit/index.jsonl"):
        rows.append(dict(
            phase=r["path"].split("/")[0], directory="runs/"+r["path"], initial=r["initial"],
            seed=r["seed"], success=int(r["score"]), calls=r["calls"], sim_seconds=r["steps"]*.002,
            wall_seconds=r["seconds"], parent=r["parent"], fork=r["fork"], physics=r["physics"],
        ))
    nominal = next(r for r in rows if r["directory"]=="runs/pilot/p00")
    assert nominal["physics"]==native["physics_hash"]
    rows.append(dict(
        phase="native_control", directory="native_control/trajectories/"+native["episode"],
        initial=nominal["initial"], seed=nominal["seed"], success=int(native["success"]),
        calls=native["actions"], sim_seconds=native["simulation_seconds"],
        wall_seconds=native["duration"], parent=None, fork=None, physics=native["physics_hash"],
    ))
    live = defaultdict(dict)
    commands = defaultdict(Counter)
    for r in lines("online/audit/trials.jsonl"):
        g = r["group"]
        path = "online/runs/"+r["scene"]+"/"+g
        result = read(path+"/result.json")
        with gzip.open(ROOT/path/"calls.jsonl.gz") as f:
            tally = Counter(json.loads(s)["name"] for s in f)
        tally.pop("phase",None)
        assert sum(tally.values())==r["calls"]
        commands[g].update(tally)
        live[r["scene"]][g] = dict(choice=r["decision"], y=r["success"],
            reason=result["score"]["reason"], stable_s=result["score"]["metrics"]["stable_duration_s"],
            scores=read(path+"/choice.json")["decision"].get("p"))
        rows.append(dict(
            phase="online", directory=path, initial=r["initial"], seed=result["seed"],
            success=int(r["success"]), calls=r["calls"], sim_seconds=r["sim_seconds"],
            wall_seconds=r["seconds"], parent=None, fork=None, physics=r["physics"],
            group=g, decision=r["decision"], scene=r["scene"], commands=tally,
        ))
    assert len(rows)==len({r["directory"] for r in rows})==earlier["rollouts"]+later["rollouts"]==443
    assert all((ROOT / r["directory"]).is_dir() for r in rows)
    counts = Counter(r["phase"] for r in rows)
    totals = dict(rollouts=len(rows), by_phase=counts,
        unique_layouts=len({r["initial"] for r in rows}), calls=sum(r["calls"] for r in rows),
        simulated_s=round(sum(r["sim_seconds"] for r in rows),6),
        wall_sum_s=round(sum(r["wall_seconds"] for r in rows),6),
        online_call_breakdown=commands, online_motion_totals={g:sum(c[n] for n in
        ["move_to","open_gripper","close_gripper"]) for g,c in commands.items()},
        definition="Count restored suffixes once, exclude repeated logged prefix, setup steps and QA after publication. Wall sums across workers are not elapsed time.",
        formal_generation=read("teacher/bundle/usage.json"), llm_calls_at_evaluation=0,
        offline_model_times=read("predictions/costs.json"),
        selection_times={k:v for k,v in read("protocol/teacher_selection.json").items() if k!="result"})
    assert totals["calls"]==earlier["controller_actions"]+later["calls"]
    assert abs(totals["simulated_s"]-earlier["actual_suffix_seconds"]-later["sim_seconds"])<1e-5
    assert abs(totals["wall_sum_s"]-earlier["wall_seconds_sum"]-later["wall_seconds_sum"])<1e-5
    diagnostic = dict(different_choices=[s for s,d in live.items() if d["A"]["choice"]!=d["D"]["choice"]],
        different_scores=[s for s,d in live.items() if d["A"]["y"]!=d["D"]["y"]],
        teacher_failures={s:{r["choice"]:r["y"] for r in d.values()} for s,d in live.items() if not d["D"]["y"]},
        scope="Observed actions only. Absent alternatives are unknown.", scenes=live)
    for name, data in [("costs",totals),("decisions",diagnostic)]:
        (dest/f"{name}.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    with (dest/"all.jsonl").open("x") as f:
        for r in rows:
            print(json.dumps(r,allow_nan=False),file=f)
    print(counts,totals["unique_layouts"],totals["online_motion_totals"])
    print(diagnostic["teacher_failures"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/"inventory")
    summarize(p.parse_args().out)
