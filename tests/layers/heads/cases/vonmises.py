"""The cases of the heads in ``kleros.layers.heads.vonmises``."""

import math

import numpy as np
import torch
import torch.distributions as td
from scipy import stats

import kleros
from cases._case import Case, Params, _np


class _VonMisesReference:
    """scipy densities (torch approximates log I0 to about 1e-7) and torch samples, with
    the mean direction wrapped to [-pi, pi) as the head serves it."""

    def __init__(self, p: Params) -> None:
        self.d = td.VonMises(p["loc"], p["concentration"])
        self.q = _np(p)
        self.mean = torch.remainder(p["loc"] + math.pi, 2 * math.pi) - math.pi

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        v = y.detach().double().numpy()
        return torch.as_tensor(stats.vonmises.logpdf(v, self.q["concentration"], self.q["loc"]))

    def sample(self) -> torch.Tensor:
        return self.d.sample()


def _vonmises_cdf(p: dict[str, np.ndarray], y: np.ndarray) -> np.ndarray:
    # scipy cuts the circle opposite loc; the head cuts it opposite the mean direction m.
    m = np.remainder(p["loc"] + np.pi, 2 * np.pi) - np.pi
    d = -(np.remainder(m - y + np.pi, 2 * np.pi) - np.pi)  # in (-pi, pi]
    return stats.vonmises.cdf(m + d, p["concentration"], loc=m)


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (3,)):
        out.append(
            Case(
                kleros.layers.IndependentVonMises,
                {"event_shape": e},
                _VonMisesReference,
                _vonmises_cdf,
                None,
                False,
            )
        )
    return out


CASES = _cases()
