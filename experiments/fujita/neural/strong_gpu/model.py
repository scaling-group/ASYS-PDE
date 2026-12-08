"""The ``../strong/`` network with a second ansatz option; otherwise unchanged.

ansatz ``seed`` (as ``../strong/model.py`` and ``../standard/model.py``):

    u(r, t) = u_start(r, t; T_s, b) * exp[(t / t_f) N(features)],
    u_start = 5 cos(pi r / 10) sqrt((T_s + b r^2) / (T_s - t + b r^2)),
    T_s = t_f + T_c softplus(theta_T),  b = exp(theta_b),

with the same trainable ``theta_T`` and ``theta_b`` and their initial values, and a zero output
layer so every fit starts from u_start.

ansatz ``free`` drops the supplied seed: u(r, t) = 5 cos(pi r / 10) exp[(t / t_f) N(features)].
It keeps the initial value (t = 0), the zero outer value (cos vanishes at r = 5) and the
symmetry at the origin (N is even in r), and starts from the initial field held constant in
time. It has no theta_T or theta_b.

The network N, for both:

* inputs ``base``: z = (r/5)^2 and log time eta = -log(1 - t/T_c) / -log(1 - t_f/T_c) (as before);
  inputs ``similarity`` add zeta = log(1 + r^2/(T_c - t)) / log(1 + 25/(T_c - t_f)), the
  self-similar blow-up variable r^2/(T - t) (Giga & Kohn 1985) on a log scale;
* random Fourier features gamma(x) = [cos(2 pi B x), sin(2 pi B x)], B ~ N(0, sigma^2), fixed
  (Tancik et al. 2020, NeurIPS; used in PINNs by Wang, Wang & Perdikaris 2021, CMAME);
* the modified MLP of Wang, Teng & Perdikaris (2021, SIAM J. Sci. Comput.):
  U = tanh(gamma W_U + b_U), V = tanh(gamma W_V + b_V), H_1 = tanh(gamma W_1 + b_1),
  Z_k = tanh(H_k W_k + b_k), H_{k+1} = (1 - Z_k) * U + Z_k * V, k = 1..depth-1, N = H W + b.

z depends on r only through r^2, so N is even in r and the symmetry condition at r = 0 holds;
u_start vanishes at r = 5. No reference data are used.
"""
import math

import torch

TF = .020385594
TC = .020406
ETA_SCALE = -math.log1p(-TF / TC)
ZETA_SCALE = math.log1p(25 / (TC - TF))


class StrongNeural(torch.nn.Module):
    def __init__(self, seed, depth=4, width=32, inputs='base', fourier_scale=1., ansatz='seed'):
        super().__init__()
        assert inputs in ('base', 'similarity') and width % 2 == 0 and depth >= 1
        assert ansatz in ('seed', 'free')
        torch.manual_seed(seed)
        self.inputs, self.ansatz = inputs, ansatz
        dim = 3 if inputs == 'similarity' else 2
        self.register_buffer('fourier', fourier_scale * torch.randn(dim, width // 2, dtype=torch.float64))
        self.encode_u = torch.nn.Linear(width, width)
        self.encode_v = torch.nn.Linear(width, width)
        self.first = torch.nn.Linear(width, width)
        self.gates = torch.nn.ModuleList(torch.nn.Linear(width, width) for _ in range(depth - 1))
        self.out = torch.nn.Linear(width, 1)
        torch.nn.init.zeros_(self.out.weight)
        torch.nn.init.zeros_(self.out.bias)
        if ansatz == 'seed':
            self.clock = torch.nn.Parameter(torch.tensor(math.log(math.expm1((TC - TF) / TC))))
            self.width = torch.nn.Parameter(torch.tensor(math.log(.01)))

    @staticmethod
    def eta(t):
        return -torch.log1p(-t / TC) / ETA_SCALE

    def features(self, r, t):
        columns = [(r / 5).square(), self.eta(t)]
        if self.inputs == 'similarity':
            columns.append(torch.log1p(r.square() / (TC - t)) / ZETA_SCALE)
        return torch.cat(columns, 1)

    def network(self, x):
        phase = 2 * math.pi * x @ self.fourier
        g = torch.cat([torch.cos(phase), torch.sin(phase)], 1)
        u, v = torch.tanh(self.encode_u(g)), torch.tanh(self.encode_v(g))
        h = torch.tanh(self.first(g))
        for gate in self.gates:
            z = torch.tanh(gate(h))
            h = (1 - z) * u + z * v
        return self.out(h)

    def forward(self, points):
        r, t = points[:, :1], points[:, 1:]
        correction = torch.exp((t / TF) * self.network(self.features(r, t)))
        if self.ansatz == 'free':
            return 5 * torch.cos(math.pi * r / 10) * correction
        T = TF + TC * torch.nn.functional.softplus(self.clock)
        b = self.width.exp()
        seed = 5 * torch.cos(math.pi * r / 10) * torch.sqrt((T + b * r * r) / (T - t + b * r * r))
        return seed * correction


def parameter_count(depth, width, ansatz='seed'):
    return (3 * (width * width + width) + (depth - 1) * (width * width + width) + width + 1
            + (2 if ansatz == 'seed' else 0))
