"""Trusted-scheduler regressions using the real tabletop simulator and public sensors."""

import json

from recoverability.pmr.physical import run_physical
from recoverability.pmr.runtime import DEFAULT_LIMITS, Session


def exercise(tmp_path, programs, limits=DEFAULT_LIMITS):
    def cb(robot, goal):
        with (robot.study_dir / "runtime.jsonl").open("x") as stream:
            return Session(programs, robot, goal, "active", stream, limits).run()

    episode = run_physical("multi_object_sorting", 42, tmp_path, cb, label="mechanism_test")
    rows = (
        (tmp_path / "episodes" / episode["episode_id"] / "runtime.jsonl").read_text().splitlines()
    )
    return episode, [json.loads(r) for r in rows]


POLICY = """
if ctx["epoch"] == 0:
    out={"kind":"act","name":"wait","arg":0.50,"intent":{"step":"sample"},"mem":{"obsolete":1}}
elif "obsolete" in ctx["memory"]:
    out={"kind":"stop","reason":"old policy state survived","mem":{}}
else:
    out={"kind":"done","intent":{},"mem":{}}
"""
MONITOR = """
v="pass"
if ctx["owner"]=="policy" and ctx["epoch"]==0 and ctx["event"]=="during":
    v="alarm"
out={"decision":v,"evidence":{"sample":ctx["obs"]["sim_time"]},"mem":{}}
"""
RECOVERY = """
if "sampled" not in ctx["memory"]:
    out={"kind":"act","name":"wait","arg":0.08,"mem":{"sampled":True},"intent":{}}
else:
    out={"kind":"resume","mem":{}}
"""


def test_atomic_handoff_fresh_memory_and_oracle(tmp_path):
    episode, rows = exercise(tmp_path, dict(policy=POLICY, monitor=MONITOR, recovery=RECOVERY))
    assert episode["runtime"]["status"] == "policy_done"
    assert episode["success"] is False
    accountable = [
        (r["event"], r["owner"])
        for r in rows
        if r["event"] in {"grant_recovery", "action_start", "action_end", "resume_policy"}
    ]
    assert accountable == [
        ("action_start", "policy"),
        ("action_end", "policy"),
        ("grant_recovery", "recovery"),
        ("action_start", "recovery"),
        ("action_end", "recovery"),
        ("resume_policy", "policy"),
    ]
    assert [r["epoch"] for r in rows if r["event"] == "action_start"] == [0, 1]
    resumed = next(r for r in rows if r["event"] == "resume_policy")
    assert resumed["policy_memory"] == {}
    assert resumed["comparison_time"] < resumed["fresh_time"]


def test_resume_claim_without_new_evidence_is_bounded(tmp_path):
    p = dict(policy=POLICY, monitor=MONITOR, recovery='out={"kind":"resume","mem":{}}')
    episode, rows = exercise(tmp_path, p)
    assert episode["runtime"]["status"] == "resume_denial_budget"
    assert len([r for r in rows if r["event"] == "resume_denied"]) == 3
    assert not any(r["event"] == "resume_policy" for r in rows)


def test_explicit_escalation_request_without_credit(tmp_path):
    p = dict(
        policy=POLICY,
        monitor=MONITOR,
        recovery='out={"kind":"escalate","reason":"need another plan","mem":{}}',
    )
    episode, rows = exercise(tmp_path, p)
    assert episode["runtime"]["status"] == "escalation_budget"
    assert episode["runtime"]["extra_generation_attempts"] == 0
    assert any(r["event"] == "escalation_request" for r in rows)
