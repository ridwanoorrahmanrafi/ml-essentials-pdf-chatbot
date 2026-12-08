import ast
import math
import operator
from typing import Any


_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def sigmoid(z: float) -> float:
    """Logistic sigmoid function 1 / (1 + e^-z) from Eq. (4.1.1)."""
    if z < -700:
        return 0.0
    if z > 700:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def softmax(*scores: float) -> list[float]:
    """Numerically stable softmax probabilities from Section 4.3."""
    if not scores:
        raise ValueError("softmax requires at least one score.")
    max_score = max(scores)
    exps = [math.exp(s - max_score) for s in scores]
    total = sum(exps)
    return [val / total for val in exps]


def odds(p: float) -> float:
    """Compute odds p / (1 - p) from Section 4.1."""
    if not 0.0 <= p < 1.0:
        raise ValueError("Probability p must be in [0, 1) to compute odds.")
    return p / (1.0 - p)


def prob_from_odds(o: float) -> float:
    """Convert odds back to probability o / (1 + o)."""
    if o < 0:
        raise ValueError("Odds must be non-negative.")
    return o / (1.0 + o)


def bayes_posterior(
    prior: float,
    likelihood_given_true: float,
    likelihood_given_false: float,
) -> float:
    """Bayes' theorem posterior probability (Eq. 2.2.1)."""
    numerator = likelihood_given_true * prior
    evidence = numerator + likelihood_given_false * (1.0 - prior)
    if evidence == 0:
        raise ValueError("Total evidence probability cannot be zero.")
    return numerator / evidence


def precision(tp: float, fp: float) -> float:
    """Precision = TP / (TP + FP) from Table 5.3.2."""
    denom = tp + fp
    if denom == 0:
        raise ValueError("TP + FP cannot be zero.")
    return tp / denom


def recall(tp: float, fn: float) -> float:
    """Recall = TP / (TP + FN) from Table 5.3.2."""
    denom = tp + fn
    if denom == 0:
        raise ValueError("TP + FN cannot be zero.")
    return tp / denom


def f1_score(p: float, r: float) -> float:
    """Harmonic mean of precision and recall from Table 5.3.2."""
    if p + r == 0:
        return 0.0
    return 2.0 * p * r / (p + r)


def accuracy(tp: float, tn: float, fp: float, fn: float) -> float:
    """Accuracy = (TP + TN) / (TP + TN + FP + FN) from Table 5.3.2."""
    total = tp + tn + fp + fn
    if total == 0:
        raise ValueError("Total sample count cannot be zero.")
    return (tp + tn) / total


def specificity(tn: float, fp: float) -> float:
    """Specificity = TN / (TN + FP) from Table 5.3.2."""
    denom = tn + fp
    if denom == 0:
        raise ValueError("TN + FP cannot be zero.")
    return tn / denom


def binary_entropy(p: float) -> float:
    """Binary entropy in bits from Section 7.1 / Figure 7.1.2."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


def gini_index(p: float) -> float:
    """Binary Gini index 2 * p * (1 - p) from Section 7.1."""
    return 2.0 * p * (1.0 - p)


def mse(*residuals: float) -> float:
    """Mean squared error from Section 3.2."""
    if not residuals:
        raise ValueError("mse requires at least one residual.")
    return sum(r * r for r in residuals) / len(residuals)


def rmse(*residuals: float) -> float:
    """Root mean squared error from Section 3.6."""
    return math.sqrt(mse(*residuals))


def mae(*residuals: float) -> float:
    """Mean absolute error from Section 3.6."""
    if not residuals:
        raise ValueError("mae requires at least one residual.")
    return sum(abs(r) for r in residuals) / len(residuals)


_SAFE_FUNCTIONS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "exp": math.exp,
    "log": math.log,
    "ln": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "sqrt": math.sqrt,
    "pow": pow,
    "sigmoid": sigmoid,
    "softmax": softmax,
    "odds": odds,
    "prob_from_odds": prob_from_odds,
    "bayes_posterior": bayes_posterior,
    "precision": precision,
    "recall": recall,
    "f1_score": f1_score,
    "accuracy": accuracy,
    "specificity": specificity,
    "binary_entropy": binary_entropy,
    "gini_index": gini_index,
    "mse": mse,
    "rmse": rmse,
    "mae": mae,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "e": math.e,
    "pi": math.pi,
}


def _eval_node(node: ast.AST, variables: dict[str, float]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, variables)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")

    if isinstance(node, ast.Name):
        if node.id in variables:
            return variables[node.id]
        if node.id in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[node.id]
        raise ValueError(f"Unknown variable or constant: '{node.id}'")

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_eval_node(node.operand, variables))

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_node(node.left, variables)
        right = _eval_node(node.right, variables)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent magnitude exceeds safe limit (1000).")
        return op_fn(left, right)

    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_node(elt, variables) for elt in node.elts]

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only direct function calls are allowed.")
        fn_name = node.func.id
        fn = _SAFE_FUNCTIONS.get(fn_name)
        if fn is None:
            raise ValueError(f"Unknown function: '{fn_name}'")
        if node.keywords:
            kwargs = {kw.arg: _eval_node(kw.value, variables) for kw in node.keywords if kw.arg}
        else:
            kwargs = {}
        args = [_eval_node(arg, variables) for arg in node.args]
        return fn(*args, **kwargs)

    raise ValueError(f"Disallowed expression element: {type(node).__name__}")


def _eval_program(normalized: str, variables: dict[str, float]) -> Any:
    """Safely evaluate either a single expression or semicolon/newline assignments ending in an expression."""
    env = dict(variables)
    mod = ast.parse(normalized, mode="exec")
    if not mod.body:
        raise ValueError("Empty expression.")
    for stmt in mod.body[:-1]:
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                raise ValueError("Only simple variable assignments are allowed.")
            val = _eval_node(stmt.value, env)
            env[stmt.targets[0].id] = val
        else:
            raise ValueError(f"Disallowed statement: {type(stmt).__name__}")

    last = mod.body[-1]
    if isinstance(last, ast.Expr):
        return _eval_node(last.value, env)
    if isinstance(last, ast.Assign) and len(last.targets) == 1 and isinstance(last.targets[0], ast.Name):
        return _eval_node(last.value, env)
    raise ValueError("Program must end with a value expression.")


def evaluate_math_expression(
    expression: str,
    variables: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Safely evaluate a mathematical expression in Python using an AST allow-list.

    Supports standard arithmetic (+, -, *, /, **), math functions (exp, ln, log, sqrt),
    semicolon-separated local assignments, and textbook ML functions: sigmoid(z),
    softmax(s1, s2, ...), odds(p), bayes_posterior(prior, likelihood_given_true, likelihood_given_false),
    precision(tp, fp), recall(tp, fn), f1_score(p, r), accuracy(tp, tn, fp, fn),
    specificity(tn, fp), binary_entropy(p), gini_index(p), mse(...), rmse(...), mae(...).
    """
    if not expression or not expression.strip():
        return {"ok": False, "error": "Empty expression.", "expression": expression}

    normalized = expression.strip().replace("^", "**").replace("×", "*").replace("−", "-")
    vars_dict = {k: float(v) for k, v in (variables or {}).items()}

    try:
        result = _eval_program(normalized, vars_dict)
    except Exception as exc:
        return {
            "ok": False,
            "expression": expression,
            "variables": vars_dict,
            "error": str(exc),
        }

    if isinstance(result, list):
        formatted = [round(float(x), 6) for x in result]
    else:
        val = float(result)
        formatted = int(val) if val.is_integer() else round(val, 6)

    return {
        "ok": True,
        "expression": expression,
        "variables": vars_dict,
        "result": formatted,
    }
