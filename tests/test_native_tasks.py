"""Independent scoring and feedback behavior for the native manipulation tasks."""

from copy import deepcopy

import pytest

from recoverability.errors import ConfigurationError
from recoverability.native.tasks import TASK_NAMES, evaluate, get_task, load_settings, run_baseline


def _object(position, *, table=False, fingers=(False, False), linear=(0.0, 0.0, 0.0)):
    return {
        "position": position,
        "linvel": linear,
        "angvel": (0.0, 0.0, 0.0),
        "table_contact": table,
        "finger_contacts": fingers,
    }


@pytest.fixture
def config():
    return load_settings()


@pytest.fixture
def tabletop():
    return {
        "objects": {
            "red": _object((0.46, -0.105, 0.20), table=True),
            "green": _object((0.46, 0.105, 0.20), table=True),
        },
        "contacts": {"red_green": False},
        "gripper_width": 0.08,
    }


@pytest.fixture
def stable_stack(tabletop):
    state = deepcopy(tabletop)
    state["objects"]["red"] = _object((0.46, 0.105, 0.24))
    state["contacts"]["red_green"] = True
    return state


def test_registers_three_distinct_native_tasks(config):
    assert TASK_NAMES == ("cube_lifting", "cube_stack", "cube_restack")
    assert all(get_task(task).instruction for task in TASK_NAMES)
    assert config["cube_size"] > 0
    with pytest.raises(ConfigurationError, match="Unknown native task"):
        get_task("cube_throw")


def test_lift_uses_measured_height_and_bilateral_grasp(config, tabletop):
    final = deepcopy(tabletop)
    final["objects"]["red"] = _object((0.46, -0.105, 0.32), fingers=(True, True))
    measured = evaluate("cube_lifting", tabletop, final, config)
    assert measured["success"] and measured["reason"] is None
    assert measured["metrics"]["red_height_above_table_m"] == pytest.approx(0.12)

    final["objects"]["red"]["finger_contacts"] = (True, False)
    measured = evaluate("cube_lifting", tabletop, final, config)
    assert not measured["success"] and measured["reason"] == "red_not_grasped"


@pytest.mark.parametrize(
    ("part", "field", "value", "reason"),
    [
        ("red", "finger_contacts", (True, True), "cubes_not_released"),
        ("red", "linvel", (0.25, 0.0, 0.0), "stack_unstable"),
        ("green", "table_contact", False, "green_unsupported"),
        ("red", "position", (0.49, 0.105, 0.24), "stack_xy_misaligned"),
    ],
)
def test_stack_checks_release_stability_support_and_alignment(
    config, tabletop, stable_stack, part, field, value, reason
):
    assert evaluate("cube_stack", tabletop, stable_stack, config)["success"]
    stable_stack["objects"][part][field] = value
    measured = evaluate("cube_stack", tabletop, stable_stack, config)
    assert not measured["success"] and measured["reason"] == reason


def test_stack_requires_contact_even_when_object_centers_line_up(config, tabletop, stable_stack):
    stable_stack["contacts"]["red_green"] = False
    measured = evaluate("cube_stack", tabletop, stable_stack, config)
    assert not measured["success"] and measured["reason"] == "red_unsupported"


def test_restack_checks_initial_and_final_stack_orders(config, tabletop, stable_stack):
    assert evaluate("cube_restack", tabletop, stable_stack, config)["reason"] == (
        "initial_stack_order_invalid"
    )
    reversed_initial = deepcopy(stable_stack)
    reversed_initial["objects"]["red"], reversed_initial["objects"]["green"] = (
        reversed_initial["objects"]["green"],
        reversed_initial["objects"]["red"],
    )
    assert evaluate("cube_restack", reversed_initial, stable_stack, config)["success"]
    assert not evaluate("cube_restack", reversed_initial, reversed_initial, config)["success"]


class _FeedbackRobot:
    """A recording double that never exposes oracle state to the policy."""

    def __init__(self, misses):
        self.red = [0.46, -0.105, 0.20]
        self.tcp = [0.46, 0.0, 0.50]
        self.events = []
        self.misses = misses
        self.held = False
        self.close_count = 0
        self.first_view = True

    def locate(self, color):
        assert color == "red"
        if self.first_view:
            self.first_view = False
            return None
        return self.red.copy()

    def observe(self):
        return {"tcp_xyz": self.tcp.copy()}

    def move_to(self, position):
        if self.held:
            self.red = [
                cube + target - old
                for cube, target, old in zip(self.red, position, self.tcp, strict=True)
            ]
        self.tcp = position.copy()
        return {"success": True, "message": "reached"}

    def open_gripper(self):
        self.held = False
        return {"success": True, "message": "opened"}

    def close_gripper(self):
        self.close_count += 1
        self.held = self.close_count > self.misses
        return {"success": True, "message": "closed"}

    def wait(self, seconds):
        return {"success": True, "message": "settled"}

    def note(self, event, **fields):
        self.events.append((event, fields))


def test_feedback_reacquires_occlusion_and_retries_an_empty_grasp(config):
    robot = _FeedbackRobot(misses=1)
    result = run_baseline(robot, "cube_lifting", config)
    assert result["success"] and robot.close_count == 2
    assert robot.red[2] > 0.30
    strategies = [fields["strategy"] for event, fields in robot.events if event == "recovery"]
    assert strategies == ["move_for_visibility", "relocalize_and_regrasp"]
    follow = [
        fields["success"]
        for event, fields in robot.events
        if event == "monitor" and fields["check"] == "grasp_follow"
    ]
    assert follow == [False, True]


def test_successful_action_receipts_do_not_confirm_an_empty_grasp(config):
    robot = _FeedbackRobot(misses=99)
    result = run_baseline(robot, "cube_lifting", config)
    assert result == {"success": False, "reason": "red_lift_failed"}
    assert robot.close_count == len(config["baseline"]["grasp_offsets"])
