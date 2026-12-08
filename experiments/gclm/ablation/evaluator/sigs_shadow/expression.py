"""SIGS expression adapter with the coordinator-declared coordinate.

Re-exports the unchanged `Expression` of the tail-capable SIGS adaptation and
replaces only the coordinate inside `Profile`: s = s(q, beta) read from the
spec file named by ABLATION_SPEC instead of the fixed (1+x^2)^(-1/(2 beta)).
The correction stays E(s) - E(s(0)) inside the supplied envelope.
"""
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
_spec = importlib.util.spec_from_file_location(
    "_sigs_original_expression", HERE.parents[1] / "tail_capable" / "sigs" / "expression.py")
_original = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_original)
Expression = _original.Expression
FUNCTIONS = _original.FUNCTIONS

from coordinate import Coordinate  # noqa: E402


def declared():
    return json.loads(Path(os.environ["ABLATION_SPEC"]).read_text())


class Profile(torch.nn.Module):
    def __init__(self, expression, beta=1.0):
        super().__init__()
        self.expression = Expression(expression)
        self.log_beta = torch.nn.Parameter(torch.tensor(math.log(beta), dtype=torch.float64))
        self.coordinate_text = declared()["coordinate"]
        self._coordinate = Coordinate(self.coordinate_text)

    def beta(self):
        return self.log_beta.exp()

    def forward(self, x):
        s = self._coordinate.of_x(x, self.beta())
        origin = self._coordinate(torch.zeros_like(x[:1]), self.beta())
        correction = self.expression(s) - self.expression(origin.expand_as(s))
        return x * torch.exp(-(1 + 1 / self.beta()) / 2 * torch.log1p(x.square()) + correction)
