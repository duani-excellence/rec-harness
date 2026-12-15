"""Pure JSON role handlers interpreted by the native restricted Python language."""

import ast
import operator
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from typing import Any

from recoverability.native import program as _native
from recoverability.native.program import ProgramError as ProgramError

MAX_SOURCE_BYTES = 32_768
MAX_AST_NODES = 6_000
MAX_JSON_NODES = 16_384
MAX_JSON_DEPTH = 16
DEFAULT_MAX_STEPS = 20_000

_MAX_LOCAL_NODES = 65_536
_MAX_LOCAL_NAMES = 128
_MAX_TEXT_BYTES = 262_144
_MAX_WALL_SECONDS = 2.0
_HOST_NAMES = frozenset({"robot", "oracle", "host"})


def _deny(node: ast.AST, message: str) -> ProgramError:
    return ProgramError("host_access_denied", message, getattr(node, "lineno", None))


class _RoleValidator(_native._Validator):
    def generic_visit(self, node: ast.AST) -> None:
        if isinstance(node, (ast.Attribute, ast.Import, ast.ImportFrom)):
            raise _deny(node, "Role handlers cannot access attributes or import modules.")
        super().generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id.lower() in _HOST_NAMES:
            raise _deny(
                node, "Robot, host, and Oracle references are unavailable to role handlers."
            )
        if node.id == "ctx" and isinstance(node.ctx, ast.Store):
            raise _native._reject(node, "ctx is read-only. Assign to a local value instead.")
        super().visit_Name(node)

    def visit_Call(self, node: ast.Call) -> None:
        if not isinstance(node.func, ast.Name) or node.func.id not in _native._BUILTINS:
            raise _deny(node, "Role handlers may call only abs, len, min, max, range and round.")
        super().visit_Call(node)

    def _target(self, node: ast.AST) -> None:
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            if node.value.id == "ctx":
                raise _native._reject(node, "ctx is read-only. Assign to a local value instead.")
            self.visit(node.value)
            self.visit(node.slice)
            return
        super()._target(node)


def _role_tree(source: str) -> ast.Module:
    if type(source) is not str or not source:
        raise ProgramError("invalid_program", "A role handler must contain Python source.")
    if len(source) > MAX_SOURCE_BYTES:
        raise ProgramError("source_budget", "Role source exceeds 32768 bytes.")
    return _parse_role(source)


@lru_cache(maxsize=16)
def _parse_role(source: str) -> ast.Module:
    if not source.strip():
        raise ProgramError("invalid_program", "A role handler must contain Python source.")
    try:
        if len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
            raise ProgramError("source_budget", "Role source exceeds 32768 bytes.")
        tree = ast.parse(source, mode="exec")
        if sum(1 for _ in ast.walk(tree)) > MAX_AST_NODES:
            raise ProgramError("source_budget", "Role source exceeds 6000 AST nodes.")
        _RoleValidator().visit(tree)
    except SyntaxError as exc:
        raise ProgramError("syntax_error", exc.msg, exc.lineno) from exc
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ProgramError("invalid_program", "Role source could not be parsed safely.") from exc
    return tree


def validate_role(source: str) -> None:
    """Validate all branches and prime the private read-only interpreter cache."""

    _role_tree(source)


@dataclass(slots=True)
class _CopyBudget:
    nodes: int = 0
    text_bytes: int = 0

    def text(self, value: str, code: str) -> str:
        if len(value) > _native._MAX_TEXT:
            raise ProgramError(code, "A JSON string or key exceeds the length limit.")
        try:
            self.text_bytes += len(value.encode("utf-8"))
        except UnicodeError as exc:
            raise ProgramError(code, "A JSON string or key is invalid UTF-8.") from exc
        if self.text_bytes > _MAX_TEXT_BYTES:
            raise ProgramError(code, "JSON values exceed the total text limit.")
        return value

    def copy(self, value: Any, code: str, depth: int = 0) -> Any:
        self.nodes += 1
        if self.nodes > MAX_JSON_NODES or depth > MAX_JSON_DEPTH:
            raise ProgramError(code, "JSON values exceed the node or nesting limit.")
        if value is None or type(value) is bool:
            return value
        if type(value) in (int, float):
            if not -_native._MAX_NUMBER <= value <= _native._MAX_NUMBER or not isfinite(value):
                raise ProgramError(code, "JSON numbers must be finite and bounded.")
            return value
        if type(value) is str:
            return self.text(value, code)
        if type(value) is list and len(value) <= _native._MAX_COLLECTION:
            return [self.copy(item, code, depth + 1) for item in value]
        if type(value) is dict and len(value) <= _native._MAX_COLLECTION:
            result = {}
            for key, item in value.items():
                if type(key) is not str:
                    raise ProgramError(code, "JSON dictionary keys must be strings.")
                result[self.text(key, code)] = self.copy(item, code, depth + 1)
            return result
        raise ProgramError(code, "Expected bounded JSON values in the role handler.")


class _RoleExecutor(_native._Executor):
    def __init__(self, inputs: dict, max_steps: int) -> None:
        super().__init__(
            robot=None, max_calls=0, max_seconds=_MAX_WALL_SECONDS, max_steps=max_steps
        )
        self._value_sizes: dict[str, int] = {}
        self._local_nodes = 0
        self._store("ctx", inputs, "invalid_role_input")

    def _store(self, name: str, value: Any, code: str = "value_budget") -> None:
        if name not in self.locals and len(self.locals) >= _MAX_LOCAL_NAMES:
            raise ProgramError("value_budget", "The role uses too many local variables.")
        if type(value) is range:
            copied, nodes = value, 1  # A bounded range is internal and cannot be returned as JSON.
        else:
            budget = _CopyBudget()
            copied = budget.copy(value, code)
            nodes = budget.nodes
        total = self._local_nodes - self._value_sizes.get(name, 0) + nodes
        if total > _MAX_LOCAL_NODES:
            raise ProgramError("value_budget", "The role exceeds its total local data limit.")
        self.locals[name] = copied
        self._value_sizes[name] = nodes
        self._local_nodes = total

    def assign(self, target: ast.Name | ast.List | ast.Tuple | ast.Subscript, value: Any) -> None:
        if isinstance(target, ast.Name):
            if target.id == "ctx":
                raise ProgramError("invalid_assignment", "ctx is read-only.")
            self._store(target.id, value)
            return
        if not isinstance(target, ast.Subscript):
            super().assign(target, value)
            return

        owner = target.value
        if not isinstance(owner, ast.Name) or owner.id == "ctx":
            raise ProgramError("invalid_assignment", "Use a single index on a writable local.")
        original = self.get(owner.id)
        key = self.evaluate(target.slice)
        if type(original) is dict and type(key) is str:
            candidate = {**original, key: value}
        elif type(original) is list and type(key) is int and -len(original) <= key < len(original):
            candidate = original.copy()
            candidate[key] = value
        else:
            raise ProgramError(
                "invalid_assignment", "Use a string dictionary key or an existing list index."
            )
        self._store(owner.id, candidate)

    @staticmethod
    def binary(operation: Callable, left: Any, right: Any) -> Any:
        if operation is operator.add and type(left) is list and type(right) is list:
            if len(left) + len(right) > _native._MAX_COLLECTION:
                raise ProgramError("value_budget", "A concatenated list exceeds the size limit.")
            return _CopyBudget().copy(left + right, "value_budget")
        return _native._Executor.binary(operation, left, right)

    def robot_call(self, name: str, arguments: list[Any]) -> Any:
        raise ProgramError("host_access_denied", "Role handlers cannot dispatch robot calls.")


def evaluate_role(
    source: str, inputs: dict, *, max_steps: int = DEFAULT_MAX_STEPS
) -> tuple[dict, int]:
    """Run one handler against a copied read-only ctx and return a detached out dictionary."""

    if type(max_steps) is not int or not 0 < max_steps <= 1_000_000:
        raise ProgramError("invalid_budget", "Instruction limit must be in [1, 1000000].")
    tree = _role_tree(source)
    if type(inputs) is not dict:
        raise ProgramError("invalid_role_input", "Role context must be a plain JSON dictionary.")
    interpreter = _RoleExecutor(inputs, max_steps)
    try:
        interpreter.block(tree.body)
        interpreter.wall_clock()
        output = interpreter.locals.get("out")
        if type(output) is not dict:
            raise ProgramError("invalid_role_output", "Set out to a JSON dictionary.")
        result = _CopyBudget().copy(output, "invalid_role_output")
        interpreter.wall_clock()
    except ProgramError as exc:
        exc.record = interpreter.result()
        raise
    return result, interpreter.steps
