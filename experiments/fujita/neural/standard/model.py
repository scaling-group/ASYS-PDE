"""Supplied concentrating seed times a neural exponential correction of configurable size.

Ansatz: u_start(r,t;T_s,b) * exp[(t/t_f) N(z, eta)], with
z=(r/5)^2, eta=-log(1-t/T_c)/(-log(1-t_f/T_c)), T_s=t_f+T_c*softplus(theta_T), b=exp(theta_b).
Hidden layers use PyTorch's default uniform initialization; the output layer is zero, so
every fit starts from u_start.
"""
import math

import torch

TF = .020385594
TC = .020406


class Neural(torch.nn.Module):
    def __init__(self, seed, depth=4, width=64):
        super().__init__()
        torch.manual_seed(seed)
        layers = [torch.nn.Linear(2, width), torch.nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([torch.nn.Linear(width, width), torch.nn.Tanh()])
        layers.append(torch.nn.Linear(width, 1))
        self.net = torch.nn.Sequential(*layers)
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)
        self.clock = torch.nn.Parameter(torch.tensor(math.log(math.expm1((TC - TF) / TC))))
        self.width = torch.nn.Parameter(torch.tensor(math.log(.01)))

    def forward(self, points):
        r, t = points[:, :1], points[:, 1:]
        T = TF + TC * torch.nn.functional.softplus(self.clock)
        b = self.width.exp()
        seed = 5 * torch.cos(math.pi * r / 10) * torch.sqrt((T + b * r * r) / (T - t + b * r * r))
        z = (r / 5).square()
        eta = -torch.log1p(-t / TC) / (-math.log1p(-TF / TC))
        return seed * torch.exp((t / TF) * self.net(torch.cat([z, eta], 1)))


def parameter_count(depth, width):
    return 2 * width + width + (depth - 1) * (width * width + width) + width + 1 + 2
