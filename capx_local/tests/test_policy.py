import pytest

from recoverability.backends.capx_local.runtime_bridge import (
    BudgetExceeded,
    PolicyError,
    ProgramRunner,
)


def test_branch_uses_observation_and_updates_joint_command():
    calls = []

    def dispatch(name, args, kwargs):
        calls.append((name, args, kwargs))
        return {"joint_positions": [0.0] * 7}

    ProgramRunner(dispatch).run(
        'q = robot.observe()["joint_positions"]\n'
        "for i in range(2):\n"
        "    if q[i] == 0:\n"
        "        q[i] = 0.1\n"
        "robot.move_to_joints(q, max_steps=20)"
    )
    assert calls[-1] == ("move_to_joints", [[0.1, 0.1, 0, 0, 0, 0, 0]], {"max_steps": 20})


def test_loop_budget_is_enforced():
    with pytest.raises(BudgetExceeded):
        ProgramRunner(lambda *args: None).run("for i in range(999):\n    pass")


def test_robot_dispatches_can_exceed_episode_wide_instruction_budget():
    calls = []

    def dispatch(name, args, kwargs):
        calls.append((name, args, kwargs))

    ProgramRunner(dispatch).run(
        "for i in range(8):\n"
        "    for j in range(64):\n"
        "        seconds = ((i + 1) * (j + 1)) / 10000\n"
        "        robot.wait(seconds)"
    )

    assert len(calls) == 512
    assert calls[0] == ("wait", [0.0001], {})
    assert calls[-1] == ("wait", [0.0512], {})


def test_continuous_instruction_budget_applies_after_robot_dispatch():
    calls = []

    def dispatch(name, args, kwargs):
        calls.append(name)

    with pytest.raises(BudgetExceeded, match="Policy instruction budget exhausted"):
        ProgramRunner(dispatch).run(
            "robot.observe()\n"
            "total = 0\n"
            "for i in range(128):\n"
            "    for j in range(128):\n"
            "        total = total + 1\n"
            "robot.observe()"
        )

    assert calls == ["observe"]


def test_only_public_commands_dispatched():
    with pytest.raises(PolicyError):
        ProgramRunner(lambda *args: pytest.fail()).run("robot.snapshot()")
