"""The cases of the heads in ``kleros.layers.heads.student_t_copula``."""

import numpy as np
import torch
from scipy import stats

import kleros
from cases._case import Case, Params, _np


class _StudentTCopulaReference:
    """Student-t copula reference from scipy.stats.multivariate_t."""

    def __init__(self, p: Params, marginal, df: float) -> None:
        q = _np(p)
        w, d = q.pop("cov_factor"), q.pop("scale_diag")
        norm = np.sqrt((w * w).sum(-1) + d * d)
        self.w, self.d = w / norm[..., None], d / norm
        self.corr = self.w @ np.swapaxes(self.w, -1, -2) + np.einsum(
            "...i,ij->...ij", self.d**2, np.eye(self.d.shape[-1])
        )
        self.marginal = marginal(q)
        self.df = df

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        yy = y.detach().double().numpy()
        lp = self.marginal.logpdf(yy).sum(-1)
        u = np.clip(self.marginal.cdf(yy), 1e-15, 1 - 1e-15)
        t = stats.t.ppf(u, self.df)
        out = np.empty(yy.shape[:-1])
        for i in np.ndindex(out.shape):
            joint_t = stats.multivariate_t.logpdf(t[i], shape=self.corr[i], df=self.df)
            marg_t = stats.t.logpdf(t[i], self.df).sum()
            out[i] = lp[i] + joint_t - marg_t
        return torch.as_tensor(out)

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        f = rng.standard_normal(self.w.shape[:-2] + (self.w.shape[-1],))
        g = rng.standard_normal(self.d.shape)
        w = rng.gamma(self.df / 2, 2 / self.df, self.d.shape[:-1])
        t = ((self.w @ f[..., None])[..., 0] + self.d * g) / np.sqrt(w)[..., None]
        return torch.as_tensor(self.marginal.ppf(stats.t.cdf(t, self.df)))

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor(self.marginal.mean())

    @property
    def stddev(self) -> torch.Tensor:
        return torch.as_tensor(self.marginal.std())


def _cases() -> list[Case]:
    out: list[Case] = []
    for marginal, rank, df, scipy_marginal, positive in (
        (
            lambda: kleros.layers.IndependentWeibull(event_shape=3),
            1,
            5.0,
            lambda q: stats.weibull_min(q["concentration"], scale=q["scale"]),
            True,
        ),
        (
            lambda: kleros.layers.IndependentNormal(event_shape=4),
            2,
            4.0,
            lambda q: stats.norm(q["loc"], q["scale"]),
            False,
        ),
    ):
        out.append(
            Case(
                kleros.layers.StudentTCopulaLowRank,
                {"marginal": marginal(), "df": df, "rank": rank},
                lambda p, f=scipy_marginal, df=df: _StudentTCopulaReference(p, f, df),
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
