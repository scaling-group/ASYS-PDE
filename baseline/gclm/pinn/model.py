"""Neural correction of the supplied gCLM starter envelope.

    h(x) = x * exp(-(1 + 1/beta)/2 * log(1 + x^2) + N(x))

N is a sum of stages; every stage is a network of an even input coordinate, so
h is exactly odd with h(0) = 0. The first stage's output starts at zero, so the
untrained model is the supplied beta = 1 starter. A later (multi-stage) network
starts from a standard initialization scaled by its magnitude prefactor, as in
Wang & Lai (2024). beta is trainable through log(beta).

Input coordinates (both are supplied by the starter; neither depends on beta):
  s    = 1/(1 + x^2), the starter's compactified coordinate. N(s) tends to N(0)
         with corrections in integer powers of x^-2.
  logr = log(1 + x^2), the logarithmic radius. Each first-layer tanh unit
         saturates, so N tends to a finite limit with corrections in powers
         x^(-4|w|) set by the trained first-layer weights w.
"""
import math

import torch

COORDINATES = ("s", "logr")


def coordinate(name, x):
    x2 = x.square()
    if name == "s":
        return 1 / (1 + x2)
    if name == "logr":
        return torch.log1p(x2)
    raise ValueError("Unknown input coordinate " + repr(name))


class MLP(torch.nn.Module):
    """tanh MLP; optional Fourier-feature first layer; zero or Xavier output layer."""

    def __init__(self, width, depth, fourier_sigma=None, fourier_features=None,
                 zero_output=True):
        super().__init__()
        layers = []
        if fourier_sigma is None:
            first = 1
        else:
            features = fourier_features or width
            self.register_buffer("fourier", torch.randn(features, 1) * fourier_sigma)
            first = 2 * features
        self.fourier_sigma = fourier_sigma
        sizes = [first] + [width] * depth
        for a, b in zip(sizes, sizes[1:]):
            layer = torch.nn.Linear(a, b)
            torch.nn.init.xavier_normal_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
            layers.append(layer)
        self.hidden = torch.nn.ModuleList(layers)
        self.out = torch.nn.Linear(width, 1)
        if zero_output:
            torch.nn.init.zeros_(self.out.weight)
        else:
            torch.nn.init.xavier_normal_(self.out.weight)
        torch.nn.init.zeros_(self.out.bias)

    def forward(self, z):
        h = z.reshape(-1, 1)
        if self.fourier_sigma is not None:
            p = h @ self.fourier.T
            h = torch.cat((torch.cos(p), torch.sin(p)), dim=1)
        for layer in self.hidden:
            h = torch.tanh(layer(h))
        return self.out(h).reshape(z.shape)


class Stage(torch.nn.Module):
    """One stage: scale * MLP(z), z = stretch*(coordinate(x) - shift), optionally tanh(z)."""

    def __init__(self, spec):
        super().__init__()
        self.spec = dict(spec)
        self.net = MLP(spec["width"], spec["depth"], spec.get("fourier_sigma"),
                       spec.get("fourier_features"), spec.get("zero_output", True))
        self.register_buffer("scale", torch.tensor(float(spec.get("scale", 1.0))))
        self.register_buffer("shift", torch.tensor(float(spec.get("input_shift", 0.0))))
        self.register_buffer("stretch", torch.tensor(float(spec.get("input_stretch", 1.0))))

    def forward(self, x):
        z = (coordinate(self.spec["coordinate"], x) - self.shift) * self.stretch
        if self.spec.get("bounded"):
            # Keeps Fourier features bounded with a limit as x -> infinity.
            z = torch.tanh(z)
        return self.scale * self.net(z)


class Model(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        self.log_beta = torch.nn.Parameter(torch.tensor(math.log(config["initial_beta"]),
                                                        dtype=torch.float64))
        self.stages = torch.nn.ModuleList()
        for spec in config["stages"]:
            torch.manual_seed(spec["seed"])
            self.stages.append(Stage(spec))

    def beta(self):
        return self.log_beta.exp()

    def correction(self, x):
        total = torch.zeros_like(x)
        for stage in self.stages:
            total = total + stage(x)
        return total

    def forward(self, x):
        power = (1 + 1 / self.beta()) / 2
        return x * torch.exp(-power * torch.log1p(x.square()) + self.correction(x))


def build_model(config):
    return Model(config).double()


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())
