"""The cases of the heads in ``kleros.layers.heads.gaussian_copula``."""

import math

import numpy as np
import torch
from scipy import special, stats

import kleros
from cases._case import Case, Params, _np


class _CopulaReference:
    """The Gaussian copula from scipy's marginal and multivariate normal, in float64."""

    def __init__(self, p: Params, marginal) -> None:
        q = _np(p)
        self.dist = marginal(q)
        w, d = q["cov_factor"], q["scale_diag"]
        norm = np.sqrt((w * w).sum(-1) + d * d)
        w, d = w / norm[..., None], d / norm
        eye = np.eye(d.shape[-1])
        self.corr = w @ np.swapaxes(w, -1, -2) + eye * (d * d)[..., None, :]

    def _scores(self, y: np.ndarray) -> np.ndarray:
        log_f, log_s = self.dist.logcdf(y), self.dist.logsf(y)
        return np.where(log_f < log_s, special.ndtri_exp(log_f), -special.ndtri_exp(log_s))

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        yy = y.detach().double().numpy()
        z = self._scores(yy)
        # minus sum_i log phi(z_i) = |z|^2 / 2 + E log sqrt(2 pi)
        out = (
            self.dist.logpdf(yy).sum(-1)
            + 0.5 * (z * z).sum(-1)
            + z.shape[-1] * 0.5 * math.log(2 * math.pi)
        )
        for i in np.ndindex(out.shape):
            out[i] += stats.multivariate_normal.logpdf(z[i], cov=self.corr[i])
        return torch.as_tensor(out)

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        lower = np.linalg.cholesky(self.corr)
        z = (lower @ rng.standard_normal(self.corr.shape[:-1])[..., None])[..., 0]
        return torch.as_tensor(self.dist.ppf(special.ndtr(z)))

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor(self.dist.mean())

    @property
    def stddev(self) -> torch.Tensor:
        return torch.as_tensor(self.dist.std())


def _cases() -> list[Case]:
    out: list[Case] = []
    for marginal, rank, scipy_marginal, positive in (
        (
            lambda: kleros.layers.IndependentGamma(event_shape=3),
            1,
            lambda q: stats.gamma(q["concentration"], scale=q["scale"]),
            True,
        ),
        (
            lambda: kleros.layers.IndependentStudentT(event_shape=4, df=3.0),
            2,
            lambda q: stats.t(3.0, q["loc"], q["scale"]),
            False,
        ),
    ):
        out.append(
            Case(
                kleros.layers.GaussianCopulaLowRank,
                {"marginal": marginal(), "rank": rank},
                lambda p, f=scipy_marginal: _CopulaReference(p, f),
                lambda p, y, f=scipy_marginal: f(p).cdf(y),
                lambda p, q, f=scipy_marginal: f(p).ppf(q),
                True,
                torch_equivalent=False,
                positive_support=positive,
                root_finding_sampler=True,
            )
        )
    return out


CASES = _cases()
