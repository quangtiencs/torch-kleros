"""Candidate random Fourier feature maps of design 0012. Prototype, not library code."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def mean_pairwise_distance(features: Tensor, rows: int = 1000, seed: int = 0) -> float:
    """Mean distance between at most ``rows`` rows, in float64 (as ``init_inducing_``)."""
    g = torch.Generator().manual_seed(seed)
    pick = torch.randperm(len(features), generator=g)[:rows]
    return float(torch.pdist(features[pick].double()).mean())


class RFF(nn.Module):
    """``sqrt(2) [cos(z), sin(z)]`` (paired) or ``sqrt(2) cos(z + b)`` (phase).

    ``z = W (x - loc) / lengthscale`` with ``W`` standard normal, fixed. Every feature
    has mean square 1, so the squared norm of the output is about ``out_features``
    (exactly, for the paired map).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        lengthscale: float,
        *,
        paired: bool = True,
        unit_norm: bool = False,
        learn: bool = False,
        loc: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        self.paired = paired
        # sqrt(2): every feature has mean square 1. sqrt(2 / out_features): the output
        # has norm 1, the scaling of Rahimi and Recht.
        self.gain = math.sqrt(2.0 / out_features) if unit_norm else math.sqrt(2.0)
        k = out_features // 2 if paired else out_features
        self.register_buffer("weight", torch.randn(k, in_features, generator=generator))
        self.register_buffer("phase", torch.rand(k, generator=generator) * 2 * math.pi)
        self.register_buffer("loc", torch.zeros(in_features) if loc is None else loc.clone())
        rho = torch.tensor(math.log(math.expm1(lengthscale)))
        if learn:
            self.rho = nn.Parameter(rho)
        else:
            self.register_buffer("rho", rho)

    @property
    def lengthscale(self) -> Tensor:
        return F.softplus(self.rho)

    def forward(self, x: Tensor) -> Tensor:
        z = ((x - self.loc) / self.lengthscale.to(x.dtype)) @ self.weight.to(x.dtype).T
        if self.paired:
            return self.gain * torch.cat([torch.cos(z), torch.sin(z)], -1)
        return self.gain * torch.cos(z + self.phase.to(x.dtype))
