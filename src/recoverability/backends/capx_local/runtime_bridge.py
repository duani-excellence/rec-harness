"""Evaluate a bounded Python policy using only named robot callbacks and JSON values."""

import ast
import math
import operator
from collections.abc import Callable, Collection
from typing import Any


class PolicyError(ValueError):
    pass


class BudgetExceeded(RuntimeError):
    pass


BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
}
COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
FUNCTIONS = {"abs": abs, "min": min, "max": max, "round": round, "len": len}
METHODS = {"observe", "move_to_joints", "open_gripper", "close_gripper", "wait"}
_COMPUTATION_BUDGET = 5000


def number(value: Any) -> float | int:
    if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e12:
        raise PolicyError("Expected a bounded finite number")
    return value


class ProgramRunner:
    """No eval, exec, Python attribute lookup on policy values, or imported modules."""

    def __init__(self, dispatch: Callable[..., Any], methods: Collection[str] = METHODS) -> None:
        self._dispatch = dispatch
        self._methods = frozenset(methods)
        self._vars: dict[str, Any] = {}
        self._fuel = _COMPUTATION_BUDGET

    def run(self, source: str) -> None:
        if len(source) > 32000:
            raise PolicyError("Program exceeds 32000 characters")
        try:
            tree = ast.parse(source)
            if sum(1 for _ in ast.walk(tree)) > 2000:
                raise PolicyError("Program exceeds 2000 AST nodes")
            self._block(tree.body)
        except (
            SyntaxError,
            KeyError,
            IndexError,
            TypeError,
            ArithmeticError,
            RecursionError,
        ) as exc:
            raise PolicyError(f"Invalid policy: {type(exc).__name__}") from exc

    def _consume(self) -> None:
        self._fuel -= 1
        if self._fuel < 0:
            raise BudgetExceeded("Policy instruction budget exhausted")

    def _block(self, statements: list[ast.stmt]) -> None:
        for stmt in statements:
            self._consume()
            if isinstance(stmt, ast.Expr):
                self._value(stmt.value)
            elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                self._assign(stmt.targets[0], self._value(stmt.value))
            elif isinstance(stmt, ast.If):
                self._block(stmt.body if self._value(stmt.test) else stmt.orelse)
            elif isinstance(stmt, ast.For) and not stmt.orelse:
                it = stmt.iter
                if not (
                    isinstance(it, ast.Call)
                    and isinstance(it.func, ast.Name)
                    and it.func.id == "range"
                    and not it.keywords
                ):
                    raise PolicyError("For loops require range(...)")
                seq = range(*(self._value(arg) for arg in it.args))
                if len(seq) > 128:
                    raise BudgetExceeded("Loop exceeds 128 iterations")
                for i in seq:
                    self._consume()
                    self._assign(stmt.target, i)
                    self._block(stmt.body)
            elif not isinstance(stmt, ast.Pass):
                raise PolicyError(f"Unsupported statement {type(stmt).__name__}")

    def _assign(self, target: ast.expr, value: Any) -> None:
        if isinstance(target, ast.Name):
            self._vars[target.id] = value
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            obj = self._vars[target.value.id]
            if type(obj) is not list or type(value) not in (int, float):
                raise PolicyError("Only individual numeric list elements may be updated")
            obj[self._value(target.slice)] = number(value)
        else:
            raise PolicyError("Unsupported assignment target")

    def _value(self, node: ast.expr) -> Any:
        self._consume()
        if isinstance(node, ast.Constant):
            if type(node.value) in (int, float):
                return number(node.value)
            if type(node.value) in (str, bool, type(None)):
                return node.value
        if isinstance(node, ast.Name):
            return self._vars[node.id]
        if isinstance(node, (ast.List, ast.Tuple)):
            # Flat vectors prevent exponential nested-container expansion in RPC.
            result = [self._value(item) for item in node.elts]
            if len(result) > 128 or any(type(item) not in (int, float, bool) for item in result):
                raise PolicyError("Expected a numeric vector of at most 128 elements")
            return result
        if isinstance(node, ast.Subscript):
            return self._value(node.value)[self._value(node.slice)]
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            return number(
                BINARY[type(node.op)](
                    number(self._value(node.left)), number(self._value(node.right))
                )
            )
        if isinstance(node, ast.UnaryOp):
            value = self._value(node.operand)
            if isinstance(node.op, ast.Not):
                return not value
            if isinstance(node.op, ast.USub):
                return -number(value)
            if isinstance(node.op, ast.UAdd):
                return number(value)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARE:
            return COMPARE[type(node.ops[0])](
                self._value(node.left), self._value(node.comparators[0])
            )
        if isinstance(node, ast.Call):
            target = node.func
            if isinstance(target, ast.Name) and target.id in FUNCTIONS and not node.keywords:
                args = [self._value(arg) for arg in node.args]
                if target.id == "len":
                    return len(*args)
                return number(FUNCTIONS[target.id](*(number(arg) for arg in args)))
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "robot"
                and target.attr in self._methods
                and all(kw.arg for kw in node.keywords)
            ):
                args = [self._value(arg) for arg in node.args]
                kwargs = {kw.arg: self._value(kw.value) for kw in node.keywords}
                result = self._dispatch(target.attr, args, kwargs)
                # Bound consecutive policy computation between robot callbacks.
                self._fuel = _COMPUTATION_BUDGET
                return result
        raise PolicyError(f"Unsupported expression {type(node).__name__}")
