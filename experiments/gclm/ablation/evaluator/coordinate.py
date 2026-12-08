"""Coordinator-chosen compactified coordinate s(q, beta), q = x**2.

The coordinate is the only free-form text a coordinator may supply. It is a
fixed map, not a correction: it has no fitted coefficients, it must equal 1 at
the origin, stay in [0, 1], be non-increasing in q and compactify the half-line
(s(q) <= 0.1 at x = 1e12). It is a function of q = x**2, so the profile stays
odd. Grammar: q, beta, pi, fixed numbers, + - * / **, unary minus and the
functions exp, log, log1p, sqrt, tanh, atan; at most MAX_NODES syntax nodes.
"""

import ast
import math

import torch

MAX_NODES = 16
FUNCTIONS = {"exp": torch.exp, "log": torch.log, "log1p": torch.log1p,
             "sqrt": torch.sqrt, "tanh": torch.tanh, "atan": torch.atan}
OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
CHECK_BETAS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0)


def _count(node):
    if isinstance(node, (ast.Expression,)):
        return _count(node.body)
    if isinstance(node, ast.BinOp):
        return 1 + _count(node.left) + _count(node.right)
    if isinstance(node, ast.UnaryOp):
        return 1 + _count(node.operand)
    if isinstance(node, ast.Call):
        return 1 + sum(_count(a) for a in node.args)
    return 1


def _check_syntax(node):
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, OPERATORS):
            raise ValueError(f"Operator {type(node.op).__name__} is not in the coordinate grammar")
        _check_syntax(node.left)
        _check_syntax(node.right)
    elif isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.USub, ast.UAdd)):
            raise ValueError("Only unary plus/minus are allowed")
        _check_syntax(node.operand)
    elif isinstance(node, ast.Call):
        if (not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS
                or len(node.args) != 1 or node.keywords):
            raise ValueError("Only exp, log, log1p, sqrt, tanh, atan of one argument are allowed")
        _check_syntax(node.args[0])
    elif isinstance(node, ast.Name):
        if node.id not in ("q", "beta", "pi"):
            raise ValueError(f"Name {node.id!r} is not allowed; use q (=x**2), beta, pi")
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)) \
                or not math.isfinite(float(node.value)):
            raise ValueError("Only finite real number literals are allowed")
    else:
        raise ValueError(f"Unsupported syntax {type(node).__name__}")


class Coordinate:
    def __init__(self, text):
        if not isinstance(text, str) or len(text) > 200:
            raise ValueError("Coordinate must be a string of at most 200 characters")
        tree = ast.parse(text.replace("^", "**"), mode="eval")
        _check_syntax(tree.body)
        self.nodes = _count(tree)
        if self.nodes > MAX_NODES:
            raise ValueError(f"Coordinate has {self.nodes} syntax nodes; the cap is {MAX_NODES}")
        if not any(isinstance(n, ast.Name) and n.id == "q" for n in ast.walk(tree)):
            raise ValueError("Coordinate must depend on q")
        self.text = ast.unparse(tree.body)
        self.tree = tree.body
        self.certify()

    def __call__(self, q, beta):
        def ev(node):
            if isinstance(node, ast.Constant):
                return q * 0 + float(node.value)
            if isinstance(node, ast.Name):
                return q if node.id == "q" else (q * 0 + beta if node.id == "beta" else q * 0 + math.pi)
            if isinstance(node, ast.UnaryOp):
                value = ev(node.operand)
                return -value if isinstance(node.op, ast.USub) else value
            if isinstance(node, ast.Call):
                return FUNCTIONS[node.func.id](ev(node.args[0]))
            left, right = ev(node.left), ev(node.right)
            op = node.op
            if isinstance(op, ast.Add):
                return left + right
            if isinstance(op, ast.Sub):
                return left - right
            if isinstance(op, ast.Mult):
                return left * right
            if isinstance(op, ast.Div):
                return left / right
            return left ** right

        return ev(self.tree)

    def certify(self):
        """Numerical admission on a dense grid; rejection only, never repair."""
        q = torch.cat([torch.zeros(1, dtype=torch.float64),
                       torch.logspace(-8, 24, 1601, dtype=torch.float64)])
        for beta in CHECK_BETAS:
            with torch.no_grad():
                s = self(q, torch.tensor(beta, dtype=torch.float64))
            if s.shape != q.shape or not bool(torch.isfinite(s).all()):
                raise ValueError(f"Coordinate is not finite on the check grid (beta={beta})")
            if abs(float(s[0]) - 1) > 1e-12:
                raise ValueError(f"Coordinate must equal 1 at the origin (got {float(s[0])}, beta={beta})")
            if float(s.min()) < 0 or float(s.max()) > 1 + 1e-12:
                raise ValueError(f"Coordinate leaves [0, 1] (beta={beta})")
            if bool((s[1:] - s[:-1] > 1e-12).any()):
                raise ValueError(f"Coordinate is not non-increasing in q (beta={beta})")
            if float(s[-1]) > 0.1:
                raise ValueError(f"Coordinate does not compactify: s(x=1e12)={float(s[-1]):.3g} > 0.1 (beta={beta})")
        # Smoothness at the origin: finite first derivative in q.
        q0 = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        value = self(q0, torch.tensor(1.0, dtype=torch.float64))
        (grad,) = torch.autograd.grad(value.sum(), q0)
        if not bool(torch.isfinite(grad).all()):
            raise ValueError("Coordinate must have a finite q-derivative at the origin")
        return True

    def of_x(self, x, beta):
        return self(x.square(), beta)
