"""PMR roles interpret bounded JSON without a simulator or host capability."""

import ast

import pytest

from recoverability.native.program import ProgramError as NativeProgramError
from recoverability.pmr import language
from recoverability.pmr.language import ProgramError, evaluate_role, validate_role


def test_role_program_builds_dynamic_list_and_updates_local_dict_and_list():
    source = """
selected = []
for item in ctx["items"]:
    if item["score"] >= 0:
        selected = selected + [item]
candidate = [{"score": 0, "name": "fallback"}]
candidate[0] = selected[0]
summary = {"score": abs(ctx["penalty"]), "moves": 0}
summary["moves"] = len(selected + candidate)
out = {"summary": summary, "candidate": candidate, "selection": selected}
"""
    inputs = {"items": [{"score": 4, "name": "red"}, {"score": -2, "name": "blue"}], "penalty": -3}
    result, steps = evaluate_role(source, inputs)
    assert validate_role(source) is None
    assert steps > 0
    assert result == {
        "summary": {"score": 3, "moves": 2},
        "candidate": [{"score": 4, "name": "red"}],
        "selection": [{"score": 4, "name": "red"}],
    }


def test_role_value_copies_isolate_ctx_locals_and_returned_json():
    shared = [1]
    original = {"first": shared, "second": shared}
    source = """
changed = ctx["first"]
untouched = changed
changed[0] = 9
out = {"new": changed, "previous": untouched, "input": ctx["second"]}
"""
    result, _ = evaluate_role(source, original)
    assert result == {"new": [9], "previous": [1], "input": [1]}
    result["new"][0] = 10
    result["input"][0] = 11
    assert original == {"first": [1], "second": [1]}
    assert evaluate_role(source, original)[0]["new"] == [9]


def test_divisions_and_numeric_builtins_reuse_native_runtime():
    source = """
values = range(2, 6)
total = 0
for index in values:
    total += index
out = {"n": len(values), "answer": round(total / 4, 1), "extreme": max(3, 5)}
"""
    assert evaluate_role(source, {})[0] == {"n": 4, "answer": 3.5, "extreme": 5}
    assert ProgramError is NativeProgramError


@pytest.mark.parametrize(
    ("snippet", "code"),
    [
        ("if False:\n    robot.move_to([0, 0, 0])", "host_access_denied"),
        ("out = Oracle", "host_access_denied"),
        ("out = ctx.__class__", "host_access_denied"),
        ("import os", "host_access_denied"),
        ('out = open("state.json")', "host_access_denied"),
        ('out = ctx["callback"]()', "host_access_denied"),
        ('ctx["secret"] = 3', "invalid_program"),
        ("ctx = {}", "invalid_program"),
        ('a = {}; a["x"]["y"] = 1', "invalid_program"),
        ("out = [x for x in range(3)]", "invalid_program"),
        ("while True:\n    pass", "invalid_program"),
        ("out = {", "syntax_error"),
    ],
)
def test_static_validation_rejects_forbidden_syntax_and_host_references(snippet, code):
    with pytest.raises(ProgramError) as caught:
        validate_role(snippet)
    assert caught.value.code == code
    assert caught.value.line == (2 if snippet.startswith("if ") else 1)


@pytest.mark.parametrize("value", [(1, 2), {1: True}, float("inf"), object(), b"not JSON"])
def test_inputs_reject_non_json_values(value):
    with pytest.raises(ProgramError) as caught:
        evaluate_role("out = {}", {"value": value})
    assert caught.value.code == "invalid_role_input"


def test_inputs_bound_nesting_cycles_and_shared_expansion():
    nested = []
    for _ in range(language.MAX_JSON_DEPTH + 2):
        nested = [nested]
    cyclic = []
    cyclic.append(cyclic)
    repeated = [[0] * 128] * 128
    for value in (nested, cyclic, repeated):
        with pytest.raises(ProgramError, match="node or nesting") as caught:
            evaluate_role("out = {}", {"value": value})
        assert caught.value.code == "invalid_role_input"


@pytest.mark.parametrize(
    ("source", "code"),
    [
        ("x = 1", "invalid_role_output"),
        ("out = range(4)", "invalid_role_output"),
        ("items = [0]; items[10] = 1; out = {}", "invalid_assignment"),
        ("items = [0]; items[True] = 1; out = {}", "invalid_assignment"),
        ("data = {}; data[1] = 2; out = {}", "invalid_assignment"),
    ],
)
def test_output_and_mutation_shape_are_enforced(source, code):
    with pytest.raises(ProgramError) as caught:
        evaluate_role(source, {})
    assert caught.value.code == code


def test_json_self_assignment_references_a_detached_old_value():
    result, _ = evaluate_role('local = [1]\nlocal[0] = local\nout = {"value": local}', {})
    assert result == {"value": [[1]]}


def test_collection_loop_and_aggregate_budgets_apply_during_execution():
    cases = [
        ('items = ctx["many"] + ctx["many"]\nout = {}', "value_budget", {"many": [0] * 129}),
        (
            "items = [1]\nfor i in range(20):\n    items = [items, items]\nout = {}",
            "value_budget",
            {},
        ),
        ("out = {}\nfor i in range(129):\n    pass", "loop_budget", {}),
    ]
    for source, code, inputs in cases:
        with pytest.raises(ProgramError) as caught:
            evaluate_role(source, inputs)
        assert caught.value.code == code
        assert caught.value.record["robot_calls"] == 0


def test_role_steps_still_apply_when_using_the_cached_program():
    source = 'out = {}\nfor i in range(12):\n    out["number"] = i'
    validate_role(source)
    with pytest.raises(ProgramError) as caught:
        evaluate_role(source, {}, max_steps=12)
    assert caught.value.code == "language_budget"
    assert caught.value.record["language_steps"] == 12


def test_accepts_handlers_beyond_native_ast_limit_but_enforces_role_source_limits():
    source = "x = 0\n" * 1_350 + "out = {}"
    assert 5_000 < sum(1 for _ in ast.walk(ast.parse(source))) < language.MAX_AST_NODES
    assert evaluate_role(source, {})[0] == {}
    for too_large in ("x = 0\n" * 1_600 + "out = {}", "#" * 32_769 + "\nout = {}"):
        with pytest.raises(ProgramError) as caught:
            validate_role(too_large)
        assert caught.value.code == "source_budget"


def test_validation_cache_is_private_bounded_and_reuses_successful_parse(monkeypatch):
    original = language._RoleValidator.visit
    validated = []

    def visit(self, node):
        if isinstance(node, ast.Module):
            validated.append(node)
        return original(self, node)

    monkeypatch.setattr(language._RoleValidator, "visit", visit)
    source = 'out = {"cache_reuse": ctx["value"]}'
    assert validate_role(source) is None
    assert evaluate_role(source, {"value": 1})[0] == {"cache_reuse": 1}
    assert evaluate_role(source, {"value": 2})[0] == {"cache_reuse": 2}
    assert len(validated) == 1
    for index in range(20):
        validate_role(f'out = {{"cache_fill": {index}}}')
    assert language._parse_role.cache_info().currsize == 16
