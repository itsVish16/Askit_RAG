"""Safe AST-based financial calculator & unit scale normalizer (never uses eval())."""

import ast
import operator
import re
from typing import Callable

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large.")
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError("Division by zero.")
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        if node.keywords:
            raise ValueError("Keyword arguments are not permitted.")
        args = [_eval_node(a) for a in node.args]
        if node.func.id == "round" and len(args) == 2:
            if not float(args[1]).is_integer():
                raise ValueError("round() precision must be an integer.")
            return float(round(args[0], int(args[1])))
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise ValueError(f"Unsupported expression node: {type(node).__name__}")


_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")


def safe_eval_expr(expression: str) -> float:
    """Safely evaluate a pure arithmetic expression using Python's AST module."""
    cleaned = _THOUSANDS_COMMA_RE.sub("", expression).strip()
    if not cleaned or len(cleaned) > 256:
        raise ValueError("Invalid expression length.")
    tree = ast.parse(cleaned, mode="eval")
    return _eval_node(tree)


def detect_table_scale(text: str) -> tuple[str, float]:
    """Detect common SEC table unit scales from header text."""
    lower = text.lower()
    if re.search(r"\bin\s+billions\b|\(\s*\$?\s*billions?\s*\)", lower):
        return "billions", 1e9
    if re.search(r"\bin\s+millions\b|\(\s*\$?\s*millions?\s*\)", lower):
        return "millions", 1e6
    if re.search(r"\bin\s+thousands\b|\(\s*\$?\s*thousands?\s*\)", lower):
        return "thousands", 1e3
    return "units", 1.0


def percent_change(old_value: float, new_value: float) -> float:
    if old_value == 0:
        raise ZeroDivisionError("Cannot compute percent change from zero.")
    return round(((new_value - old_value) / abs(old_value)) * 100.0, 2)


def ratio(numerator: float, denominator: float, precision: int = 4) -> float:
    if denominator == 0:
        raise ZeroDivisionError("Denominator cannot be zero.")
    return round(numerator / denominator, precision)
