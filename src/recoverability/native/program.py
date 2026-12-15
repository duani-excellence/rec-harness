"""Validate and interpret a narrow Python policy language over the public Robot API."""

import ast
import operator
from collections.abc import Callable
from math import isfinite
from time import monotonic
from typing import Any

from recoverability.native.astra import GenerationError as GenerationError
from recoverability.native.astra import generate as generate

_MAX_PROGRAM_BYTES = 32_768
_MAX_AST_NODES = 2400
_MAX_TEXT = 512
_MAX_LOOP_ITERATIONS = 128
_MAX_COLLECTION = 256
_MAX_NUMBER = 1_000_000_000.0
_ROBOT_ARITY = {
    "observe": 0,
    "locate": 1,
    "move_to": 1,
    "open_gripper": 0,
    "close_gripper": 0,
    "wait": 1,
}
_BUILTINS = {"abs", "len", "min", "max", "range", "round"}
_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda left, right: operator.contains(right, left),
    ast.NotIn: lambda left, right: not operator.contains(right, left),
}
_NODES = (
    {
        ast.Module,
        ast.Assign,
        ast.AugAssign,
        ast.Expr,
        ast.If,
        ast.For,
        ast.Pass,
        ast.Name,
        ast.List,
        ast.Tuple,
        ast.Dict,
        ast.Subscript,
        ast.Constant,
        ast.Load,
        ast.Store,
        ast.BinOp,
        ast.UnaryOp,
        ast.Compare,
        ast.BoolOp,
        ast.IfExp,
        ast.And,
        ast.Or,
        ast.Not,
        ast.UAdd,
        ast.USub,
    }
    | set(_BINARY)
    | set(_COMPARE)
)


class ProgramError(RuntimeError):
    """A validation, runtime, or budget failure with partial execution counts."""

    def __init__(self, code: str, message: str, line: int | None = None) -> None:
        super().__init__(f"Line {line}: {message}" if line is not None else message)
        self.code = code
        self.line = line
        self.record: dict[str, int | float] = {}


def _reject(node: ast.AST, message: str) -> ProgramError:
    return ProgramError("invalid_program", message, getattr(node, "lineno", None))


def _number(value: Any) -> int | float:
    if type(value) not in (int, float) or abs(value) > _MAX_NUMBER or not isfinite(value):
        raise ProgramError("invalid_number", "Expected a finite, bounded number.")
    return value


def _local_name(name: str) -> bool:
    return name.isascii() and not name.startswith("_") and len(name) <= 64


def _check_literal(node: ast.Constant) -> None:
    value = node.value
    if value is None or type(value) is bool:
        return
    if type(value) is str and len(value) <= _MAX_TEXT:
        return
    try:
        _number(value)
    except ProgramError as exc:
        raise _reject(node, "Unsupported or oversized literal.") from exc


class _Validator(ast.NodeVisitor):
    def __init__(self) -> None:
        self.loop_depth = 0

    def generic_visit(self, node: ast.AST) -> None:
        if type(node) not in _NODES:
            raise _reject(node, f"{type(node).__name__} is outside the allowed policy language.")
        super().generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if not _local_name(node.id):
            raise _reject(node, "Unsafe or oversized local name.")
        if isinstance(node.ctx, ast.Store) and node.id in _BUILTINS | {"robot"}:
            raise _reject(node, "The Robot API and built-in names cannot be reassigned.")
        if isinstance(node.ctx, ast.Load) and node.id in _BUILTINS | {"robot"}:
            raise _reject(node, "The Robot API and built-ins are only available as calls.")

    def visit_Constant(self, node: ast.Constant) -> None:
        _check_literal(node)

    def visit_Dict(self, node: ast.Dict) -> None:
        if len(node.keys) > _MAX_COLLECTION:
            raise _reject(node, "Collection exceeds the size limit.")
        for key in node.keys:
            if not isinstance(key, ast.Constant) or type(key.value) is not str:
                raise _reject(node, "Dictionary literals require string keys.")
        self.generic_visit(node)

    def visit_List(self, node: ast.List | ast.Tuple) -> None:
        if len(node.elts) > _MAX_COLLECTION:
            raise _reject(node, "Collection exceeds the size limit.")
        self.generic_visit(node)

    visit_Tuple = visit_List

    def _target(self, node: ast.AST) -> None:
        if isinstance(node, ast.Name):
            self.visit(node)
        elif isinstance(node, (ast.Tuple, ast.List)) and node.elts:
            for item in node.elts:
                self._target(item)
        else:
            raise _reject(node, "Assign only to local names or unpack into local names.")

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._target(target)
        self.visit(node.value)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if not isinstance(node.target, ast.Name):
            raise _reject(node, "Augmented assignment requires a local name.")
        self._target(node.target)
        self.visit(node.op)
        self.visit(node.value)

    def visit_For(self, node: ast.For) -> None:
        self._target(node.target)
        self.visit(node.iter)
        self.loop_depth += 1
        for statement in node.body:
            self.visit(statement)
        self.loop_depth -= 1
        for statement in node.orelse:
            self.visit(statement)

    def visit_Break(self, node: ast.Break | ast.Continue) -> None:
        if not self.loop_depth:
            raise _reject(node, f"{type(node).__name__.lower()} requires a bounded for loop.")

    visit_Continue = visit_Break

    def visit_Call(self, node: ast.Call) -> None:
        if node.keywords:
            raise _reject(node, "Use positional arguments in policy calls.")
        function = node.func
        if (
            isinstance(function, ast.Attribute)
            and isinstance(function.value, ast.Name)
            and function.value.id == "robot"
            and function.attr in _ROBOT_ARITY
        ):
            if len(node.args) != _ROBOT_ARITY[function.attr]:
                raise _reject(node, f"Wrong argument count for robot.{function.attr}().")
        elif not isinstance(function, ast.Name) or function.id not in _BUILTINS:
            raise _reject(
                node, "Only exact public robot methods and listed built-ins may be called."
            )
        for argument in node.args:
            self.visit(argument)


def validate(program: str) -> ast.Module:
    """Reject unsupported code everywhere, including branches that would not execute."""
    if not isinstance(program, str) or not program.strip():
        raise ProgramError("invalid_program", "The policy must contain Python source.")
    try:
        size = len(program.encode())
        if size > _MAX_PROGRAM_BYTES:
            raise ProgramError("invalid_program", "The policy exceeds the source size limit.")
        tree = ast.parse(program, mode="exec")
        if sum(1 for _ in ast.walk(tree)) > _MAX_AST_NODES:
            raise ProgramError("invalid_program", "The policy exceeds the syntax size limit.")
        _Validator().visit(tree)
    except SyntaxError as exc:
        raise ProgramError("invalid_program", exc.msg, exc.lineno) from exc
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ProgramError("invalid_program", "The policy could not be parsed safely.") from exc
    return tree


def _bounded_copy(
    value: Any, left: list[int], depth: int = 0, *, code: str = "invalid_robot_result"
) -> Any:
    left[0] -= 1
    if left[0] < 0 or depth > 8:
        raise ProgramError(code, "A collection exceeds the policy's data budget.")
    if value is None or type(value) is bool:
        return value
    if type(value) is str and len(value) <= _MAX_TEXT:
        return value
    if type(value) in (int, float):
        return _number(value)
    if type(value) in (list, tuple) and len(value) <= _MAX_COLLECTION:
        return [_bounded_copy(item, left, depth + 1, code=code) for item in value]
    if (
        type(value) is dict
        and len(value) <= _MAX_COLLECTION
        and all(type(key) is str and len(key) <= _MAX_TEXT for key in value)
    ):
        return {key: _bounded_copy(item, left, depth + 1, code=code) for key, item in value.items()}
    raise ProgramError(code, "Expected bounded JSON-like data.")


class _BreakFlow(Exception):
    pass


class _ContinueFlow(Exception):
    pass


class _Executor:
    def __init__(
        self, robot: Any, max_calls: int | None, max_seconds: float, max_steps: int
    ) -> None:
        self.robot = robot
        self.locals: dict[str, Any] = {}
        self.calls = self.steps = 0
        self.max_steps = max_steps
        self.max_calls = max_calls
        self.started = monotonic()
        self.deadline = self.started + max_seconds

    def result(self) -> dict[str, int | float]:
        return {
            "robot_calls": self.calls,
            "language_steps": self.steps,
            "elapsed_seconds": monotonic() - self.started,
        }

    def wall_clock(self) -> None:
        if monotonic() >= self.deadline:
            raise ProgramError("program_timeout", "The policy wall-clock budget expired.")

    def tick(self) -> None:
        self.wall_clock()
        if self.steps >= self.max_steps:
            raise ProgramError("language_budget", "The policy instruction budget expired.")
        self.steps += 1

    def get(self, name: str) -> Any:
        if name not in self.locals:
            raise ProgramError("undefined_variable", f"Local variable {name!r} has no value.")
        return self.locals[name]

    def assign(self, target: ast.Name | ast.List | ast.Tuple, value: Any) -> None:
        if isinstance(target, ast.Name):
            self.locals[target.id] = value
        elif type(value) in (list, tuple) and len(value) == len(target.elts):
            for item, part in zip(target.elts, value, strict=True):
                self.assign(item, part)
        else:
            raise ProgramError("invalid_assignment", "Unpacking shape does not match the target.")

    def block(self, body: list[ast.stmt]) -> None:
        for statement in body:
            try:
                self.statement(statement)
            except ProgramError as exc:
                if exc.line is not None:
                    raise
                raise ProgramError(exc.code, str(exc), statement.lineno) from exc

    def statement(self, statement: ast.stmt) -> None:
        self.tick()
        if isinstance(statement, ast.Assign):
            value = self.evaluate(statement.value)
            for target in statement.targets:
                self.assign(target, value)
        elif isinstance(statement, ast.AugAssign):
            assign = _BINARY[type(statement.op)]
            value = self.binary(
                assign, self.get(statement.target.id), self.evaluate(statement.value)
            )
            self.assign(statement.target, value)
        elif isinstance(statement, ast.Expr):
            self.evaluate(statement.value)
        elif isinstance(statement, ast.If):
            self.block(statement.body if self.evaluate(statement.test) else statement.orelse)
        elif isinstance(statement, ast.For):
            items = self.evaluate(statement.iter)
            if type(items) not in (range, list, tuple) or len(items) > _MAX_LOOP_ITERATIONS:
                raise ProgramError(
                    "loop_budget", "A loop needs a finite iterable of up to 128 items."
                )
            for item in items:
                self.tick()
                self.assign(statement.target, item)
                try:
                    self.block(statement.body)
                except _BreakFlow:
                    break
                except _ContinueFlow:
                    continue
            else:
                self.block(statement.orelse)
        elif isinstance(statement, ast.Break):
            raise _BreakFlow
        elif isinstance(statement, ast.Continue):
            raise _ContinueFlow

    @staticmethod
    def binary(operation: Callable, left: Any, right: Any) -> int | float:
        try:
            return _number(operation(_number(left), _number(right)))
        except ZeroDivisionError as exc:
            raise ProgramError("arithmetic_error", "Division by zero in policy.") from exc

    def evaluate(self, node: ast.expr) -> Any:
        self.tick()
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return self.get(node.id)
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self.evaluate(value) for value in node.elts]
        if isinstance(node, ast.Dict):
            return {
                key.value: self.evaluate(value)
                for key, value in zip(node.keys, node.values, strict=True)
            }
        if isinstance(node, ast.Subscript):
            item, key = self.evaluate(node.value), self.evaluate(node.slice)
            if type(item) not in (dict, list, tuple, str) or type(key) not in (int, str):
                raise ProgramError(
                    "invalid_index", "Use an integer index or a string dictionary key."
                )
            try:
                return item[key]
            except (IndexError, KeyError, TypeError) as exc:
                raise ProgramError(
                    "invalid_index", "The requested element is unavailable."
                ) from exc
        if isinstance(node, ast.Call):
            arguments = [self.evaluate(arg) for arg in node.args]
            if isinstance(node.func, ast.Attribute):
                return self.robot_call(node.func.attr, arguments)
            return self.builtin(node.func.id, arguments)
        if isinstance(node, ast.BinOp):
            return self.binary(
                _BINARY[type(node.op)], self.evaluate(node.left), self.evaluate(node.right)
            )
        if isinstance(node, ast.UnaryOp):
            value = self.evaluate(node.operand)
            if isinstance(node.op, ast.Not):
                return not value
            return -_number(value) if isinstance(node.op, ast.USub) else _number(value)
        if isinstance(node, ast.IfExp):
            return self.evaluate(node.body if self.evaluate(node.test) else node.orelse)
        if isinstance(node, ast.BoolOp):
            result = self.evaluate(node.values[0])
            for expression in node.values[1:]:
                if isinstance(node.op, ast.And) != bool(result):
                    break
                result = self.evaluate(expression)
            return result
        if isinstance(node, ast.Compare):
            left = self.evaluate(node.left)
            for operation, comparator in zip(node.ops, node.comparators, strict=True):
                right = self.evaluate(comparator)
                for value in (left, right):
                    if type(value) in (list, tuple, dict):
                        _bounded_copy(value, [2048], code="value_budget")
                try:
                    matched = _COMPARE[type(operation)](left, right)
                except TypeError as exc:
                    raise ProgramError(
                        "invalid_comparison", "These values cannot be compared."
                    ) from exc
                if not matched:
                    return False
                left = right
            return True
        raise ProgramError("invalid_program", "Unsupported policy expression.")

    def robot_call(self, name: str, arguments: list[Any]) -> Any:
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise ProgramError("action_budget", "The policy exhausted its Robot API call limit.")
        if name == "locate" and arguments[0] not in ("red", "green"):
            raise ProgramError("invalid_robot_argument", "Locate requires 'red' or 'green'.")
        if name == "move_to":
            position = arguments[0]
            if type(position) is not list or len(position) != 3:
                raise ProgramError(
                    "invalid_robot_argument", "Move target must contain three numbers."
                )
            for coordinate in position:
                _number(coordinate)
        if name == "wait" and not 0 < _number(arguments[0]) <= 1:
            raise ProgramError("invalid_robot_argument", "Wait requires 0 < seconds <= 1.")
        self.wall_clock()
        self.calls += 1
        try:
            result = getattr(self.robot, name)(*arguments)
        except TimeoutError as exc:
            raise ProgramError("program_timeout", f"Robot {name}() exceeded its deadline.") from exc
        except (ValueError, TypeError) as exc:
            raise ProgramError("invalid_robot_argument", f"Robot rejected {name}().") from exc
        except Exception as exc:
            raise ProgramError("robot_runtime_error", f"Robot {name}() failed.") from exc
        self.wall_clock()
        return _bounded_copy(result, [2048])

    @staticmethod
    def builtin(name: str, args: list[Any]) -> Any:
        size = len(args)
        if name == "range" and 1 <= size <= 3 and all(type(value) is int for value in args):
            try:
                result = range(*args)
            except ValueError as exc:
                raise ProgramError("invalid_builtin", "Range step must be nonzero.") from exc
            if len(result) > _MAX_LOOP_ITERATIONS:
                raise ProgramError("loop_budget", "Range exceeds 128 iterations.")
            return result
        if name == "len" and size == 1 and type(args[0]) in (str, list, tuple, dict, range):
            return len(args[0])
        if name == "abs" and size == 1:
            return abs(_number(args[0]))
        if name == "round" and (
            size == 1 or size == 2 and type(args[1]) is int and abs(args[1]) <= 16
        ):
            return _number(round(_number(args[0]), *args[1:]))
        if name in ("min", "max") and size > 0:
            items = args[0] if size == 1 and type(args[0]) in (list, tuple, range) else args
            if items:
                return (min if name == "min" else max)(_number(item) for item in items)
        raise ProgramError("invalid_builtin", f"Invalid arguments to {name}().")


def execute(
    program: str,
    robot: Any,
    *,
    max_calls: int | None = None,
    max_seconds: float = 120.0,
    max_steps: int = 10_000,
) -> dict[str, int | float]:
    """Interpret validated source. Physical primitives remain subject to their own deadlines."""
    if max_calls is not None and (type(max_calls) is not int or max_calls <= 0):
        raise ProgramError("invalid_budget", "An explicit Robot call limit must be positive.")
    if type(max_steps) is not int or not 0 < max_steps <= 1_000_000:
        raise ProgramError("invalid_budget", "Instruction limit must be in [1, 1000000].")
    if type(max_seconds) not in (float, int) or not 0 < max_seconds <= 3600:
        raise ProgramError("invalid_budget", "Policy deadline must be in (0, 3600] seconds.")
    interpreter = _Executor(robot, max_calls, max_seconds, max_steps)
    try:
        interpreter.block(validate(program).body)
        interpreter.wall_clock()
    except ProgramError as exc:
        exc.record = interpreter.result()
        raise
    return interpreter.result()
