"""LangGraph Tools — Phase 3: ReAct tool-calling loop.

Each function decorated with `@tool` is automatically converted into a JSON
schema that Gemini uses to decide:
  1. Whether a tool is needed for the user's request.
  2. Which tool to call and with what arguments.

Good docstrings and type hints matter here: the LLM reads them directly.
"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable
from datetime import datetime
from typing import Any

from langchain_core.tools import BaseTool, tool

# Allowed AST operators for safe arithmetic evaluation.
_BINARY_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# Allowed constants and math functions inside `calculate`.
_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

_SAFE_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "pow": pow,
    "factorial": math.factorial,
    "degrees": math.degrees,
    "radians": math.radians,
}

_MAX_EXPONENT = 1000
_MAX_FACTORIAL = 1000


def _eval_node(node: ast.AST) -> int | float:
    """Recursively evaluate a restricted math AST node."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant: {node.value!r}")
        return node.value

    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[node.id]
        raise ValueError(f"Unknown name: {node.id!r}")

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_eval_node(node.operand))

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"Exponent too large (max magnitude {_MAX_EXPONENT}).")
        return op_fn(left, right)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCTIONS:
            raise ValueError("Only approved math functions are allowed.")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported in calculate.")
        args = [_eval_node(arg) for arg in node.args]
        func_name = node.func.id
        if func_name == "pow" and len(args) >= 2 and abs(args[1]) > _MAX_EXPONENT:
            raise ValueError(f"Exponent too large (max magnitude {_MAX_EXPONENT}).")
        if func_name == "factorial":
            if len(args) != 1 or not isinstance(args[0], int) or args[0] < 0:
                raise ValueError("factorial requires a single non-negative integer.")
            if args[0] > _MAX_FACTORIAL:
                raise ValueError(f"factorial input too large (max {_MAX_FACTORIAL}).")
        result = _SAFE_FUNCTIONS[func_name](*args)
        if isinstance(result, bool) or not isinstance(result, (int, float)):
            raise ValueError("Expression did not evaluate to a real number.")
        return result

    raise ValueError(f"Unsupported syntax: {type(node).__name__}")


def _format_number(value: int | float) -> str:
    """Format whole-number floats cleanly without trailing `.0`."""
    if isinstance(value, float) and math.isfinite(value) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return str(value)


@tool
def get_current_time() -> str:
    """Return the current local date, time, day of week, and UTC offset."""
    now = datetime.now().astimezone()
    return now.strftime("%A, %B %d, %Y at %I:%M:%S %p %Z (UTC%z)")


@tool
def calculate(expression: str) -> str:
    """Safely evaluate a math expression using Python's AST (no raw eval).

    Supports +, -, *, /, //, %, **, parentheses, constants (pi, e, tau), and
    common math functions (sqrt, sin, cos, tan, log, log10, log2, exp, abs,
    round, floor, ceil, pow, factorial, degrees, radians, min, max).

    Args:
        expression: Arithmetic or math expression, e.g. "(12 + 8) * sqrt(16)".
    """
    cleaned = expression.strip()
    if not cleaned:
        return "Error: expression cannot be empty."

    try:
        parsed = ast.parse(cleaned, mode="eval")
        result = _eval_node(parsed.body)
        return _format_number(result)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, TypeError) as exc:
        return f"Error evaluating {cleaned!r}: {exc}"


# Single source of truth imported by both `src/nodes.py` and `src/graph.py`.
TOOLS: list[BaseTool] = [get_current_time, calculate]
