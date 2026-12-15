import base64
from itertools import count

import pytest

from recoverability.native import astra, program
from recoverability.native.program import GenerationError, ProgramError, execute, generate

_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


class RobotProbe:
    def __init__(self):
        self.calls = []

    def observe(self):
        self.calls.append(("observe",))
        return {"tcp_xyz": [0.45, 0.0, 0.42], "gripper_width": 0.08, "sim_time": 0.0}

    def locate(self, color):
        self.calls.append(("locate", color))
        return [0.46, 0.06, 0.20] if color == "red" else None

    def move_to(self, position):
        self.calls.append(("move_to", position))
        return {"success": True, "error_code": None}

    def open_gripper(self):
        self.calls.append(("open_gripper",))
        return {"success": True}

    def close_gripper(self):
        self.calls.append(("close_gripper",))
        return {"success": True}

    def wait(self, seconds):
        self.calls.append(("wait", seconds))
        return {"success": True}


def test_interprets_guarded_motion():
    robot = RobotProbe()
    outcome = execute(
        """red = robot.locate("red")
green = robot.locate("green")
if red is not None and green is None:
    x, y, z = red
    observed = robot.observe()
    approach = max(z + 0.08, observed["tcp_xyz"][2] - 0.02)
    moved = robot.move_to([x, y, approach])
    if moved["success"]:
        robot.move_to([x, y, z])
        robot.close_gripper()
        for i in range(3):
            if i == 1:
                continue
            robot.wait(0.1)
""",
        robot,
    )
    assert outcome["robot_calls"] == len(robot.calls) == 8
    assert robot.calls[3][0] == "move_to"
    assert robot.calls[3][1] == pytest.approx([0.46, 0.06, 0.40])
    assert robot.calls[-2:] == [("wait", 0.1), ("wait", 0.1)]


@pytest.mark.parametrize(
    "unsafe",
    [
        "import os",
        "target = robot._world",
        "target = robot.observe.__self__",
        "open('/tmp/policy')",
        "getattr(robot, 'open_gripper')()",
        "robot.note('invalid')",
        "robot.observe()[0:1]",
        "items = [i for i in range(2)]",
        "while True:\n    pass",
        "locals()",
        "break",
    ],
)
def test_rejects_unsupported_code_before_any_robot_action(unsafe):
    robot = RobotProbe()
    with pytest.raises(ProgramError) as raised:
        execute("robot.observe()\n" + unsafe, robot)
    assert raised.value.code == "invalid_program"
    assert robot.calls == []


def test_default_has_no_api_count_limit_but_explicit_limit_works():
    source = "for group in range(2):\n    for i in range(70):\n        robot.observe()"
    robot = RobotProbe()
    outcome = execute(source, robot)
    assert outcome["robot_calls"] == 140

    robot = RobotProbe()
    with pytest.raises(ProgramError) as raised:
        execute(source, robot, max_calls=2)
    assert raised.value.code == "action_budget"
    assert raised.value.record["robot_calls"] == len(robot.calls) == 2


def test_enforces_wall_and_instruction_budgets(monkeypatch):
    robot = RobotProbe()
    source = "for i in range(10):\n    a = i + 2"
    with pytest.raises(ProgramError) as raised:
        execute(source, robot, max_steps=8)
    assert raised.value.code == "language_budget"
    assert raised.value.record["language_steps"] == 8
    clock = count(0.0, 0.1)
    monkeypatch.setattr(program, "monotonic", lambda: next(clock))
    with pytest.raises(ProgramError) as raised:
        execute(source, robot, max_seconds=0.45)
    assert raised.value.code == "program_timeout"


def test_rejects_oversized_comparison_values():
    robot = RobotProbe()
    source = "left = [1]\nfor i in range(17):\n    left = [left, left]\nout = left == [1]"
    with pytest.raises(ProgramError) as raised:
        execute(source, robot)
    assert raised.value.code == "value_budget"


def _response(written):
    details = {"cached_tokens": 100}
    if written is not None:
        details["cache_write_tokens"] = written
    return {
        "id": "test_response",
        "model": "gpt-6.3-astra-2026-12-11",
        "service_tier": "default",
        "status": "completed",
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "robot.observe()\n"}]}
        ],
        "usage": {
            "input_tokens": 1000,
            "output_tokens": 100,
            "total_tokens": 1100,
            "input_tokens_details": details,
        },
    }


@pytest.mark.parametrize(
    ("written", "cost", "upper"), [(500, 0.01224, False), (None, 0.01304, True)]
)
def test_generation_uses_exact_image_and_one_responses_attempt(monkeypatch, written, cost, upper):
    calls = []

    def post(suffix, payload, key, deadline):
        calls.append((suffix, payload))
        return {"input_tokens": 1000} if suffix else _response(written)

    monkeypatch.setattr(astra, "_post", post)
    output = generate(
        "cube_lifting",
        "Lift red and hold it.",
        _PNG,
        {"table_height": 0.18, "cube_size": 0.04},
        "dummy-secret-key",
    )

    assert [suffix for suffix, _ in calls] == ["/input_tokens", ""]
    assert calls[0][1]["input"] == calls[1][1]["input"]
    parts = calls[1][1]["input"][0]["content"]
    assert base64.b64decode(parts[1]["image_url"].split(",", 1)[1]) == _PNG
    assert "Table height: 0.18 m." in parts[0]["text"]
    assert "midpoint between the two gripper finger pads" in parts[0]["text"]
    assert calls[1][1]["store"] is False
    assert output["program"] == "robot.observe()\n"
    assert output["model"] == "gpt-6.3-astra"
    assert output["served_model"] == "gpt-6.3-astra-2026-12-11"
    assert output["api_cost_is_upper_bound"] is upper
    assert output["api_cost_usd"] == pytest.approx(cost)
    assert output["llm_calls"] == 1


def test_generation_rgb_incompatibility_and_cost_budget_prevent_generation(monkeypatch):
    calls = []

    def post(suffix, payload, key, deadline):
        calls.append(suffix)
        return {"input_tokens": 1000}

    monkeypatch.setattr(astra, "_post", post)
    with pytest.raises(GenerationError) as raised:
        generate("cube_lifting", "Lift red", _PNG, {"model": "deepseek-v4-pro"}, "dummy-key")
    assert raised.value.code == "unsupported_model_modality"
    assert raised.value.record["llm_calls"] == 0
    assert calls == []
    with pytest.raises(GenerationError) as raised:
        generate("cube_lifting", "Lift red", _PNG, {"max_cost_usd": "0.0001"}, "dummy-key")
    assert raised.value.code == "cost_budget"
    assert raised.value.record["llm_calls"] == 0
    assert raised.value.record["api_cost_usd"] == 0
    assert calls == ["/input_tokens"]


def test_generation_failure_preserves_unknown_spend_without_retry(monkeypatch):
    calls = []

    def post(suffix, payload, key, deadline):
        calls.append(suffix)
        if suffix:
            return {"input_tokens": 1000}
        raise GenerationError("transport_error", "Test request failed.")

    monkeypatch.setattr(astra, "_post", post)
    with pytest.raises(GenerationError) as raised:
        generate("cube_lifting", "Lift red", _PNG, {}, "dummy-key")
    assert raised.value.record["llm_calls"] == 1
    assert raised.value.record["api_cost_usd"] is None
    assert calls == ["/input_tokens", ""]
