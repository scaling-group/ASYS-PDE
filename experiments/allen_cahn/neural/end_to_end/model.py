"""The neural control's field with a configurable correction network.

The prescribed two-interface field, window and input scaling are those of
`../sources/neural_template.py`; only the depth and width of the tanh
correction network can change. Depth 4 and width 64 is the template itself.
"""
import importlib.util
from pathlib import Path

from torch import nn

TEMPLATE = Path(__file__).resolve().parent.parent / 'sources/neural_template.py'
_spec = importlib.util.spec_from_file_location('_ac_neural_template', TEMPLATE)
_template = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_template)


class Candidate(_template.Candidate):
    def __init__(self, config):
        depth, width = int(config.get('depth', 4)), int(config.get('width', 64))
        super().__init__({})
        if (depth, width) == (4, 64):
            return
        layers, size = [], 3
        for _ in range(depth):
            layers.extend((nn.Linear(size, width), nn.Tanh()))
            size = width
        layers.append(nn.Linear(size, 1))
        self.correction = nn.Sequential(*layers)
        for layer in self.correction:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.correction[-1].weight)
