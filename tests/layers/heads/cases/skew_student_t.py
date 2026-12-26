"""The cases of the heads in ``kleros.layers.heads.skew_student_t``."""

import numpy as np
import torch
from scipy import stats

import kleros
from cases._case import Case, Params, _np


class _SkewStudentTReference:
    """Fernandez-Steel skew Student-t reference from scipy.stats.t."""

    def __init__(self, p: Params, df: float) -> None:
        q = _np(p)
        self.loc, self.scale, self.g, self.df = q["loc"], q["scale"], q["asymmetry"], df

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        v = y.detach().double().numpy()
        z = (v - self.loc) / self.scale
        u = np.where(z >= 0, z / self.g, z * self.g)
        lp = np.log(2 * self.g / (1 + self.g**2)) - np.log(self.scale) + stats.t.logpdf(u, self.df)
        return torch.as_tensor(lp)

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        p0 = 1 / (1 + self.g**2)
        u = rng.random(self.loc.shape)
        t = np.abs(stats.t.rvs(self.df, size=self.loc.shape, random_state=rng))
        z = np.where(u < p0, -t / self.g, self.g * t)
        return torch.as_tensor(self.loc + self.scale * z)

    @property
    def mean(self) -> torch.Tensor:
        nu = self.df
        c = stats.t.pdf(0.0, nu)
        m1 = 2 * nu * c / (nu - 1)
        return torch.as_tensor(self.loc + self.scale * m1 * (self.g - 1 / self.g))

    def entropy(self) -> torch.Tensor:
        stretch = np.log((1 + self.g**2) / (2 * self.g))
        return torch.as_tensor(np.log(self.scale) + stretch + stats.t.entropy(self.df))

    @property
    def stddev(self) -> torch.Tensor:
        nu = self.df
        c = stats.t.pdf(0.0, nu)
        m1 = 2 * nu * c / (nu - 1)
        m2 = nu / (nu - 2)
        var = (m2 - m1**2) * (self.g - 1 / self.g) ** 2 + m2
        return torch.as_tensor(self.scale * np.sqrt(var))


def _skew_student_t_cdf(p: dict[str, np.ndarray], y: np.ndarray, df: float) -> np.ndarray:
    z = (y - p["loc"]) / p["scale"]
    g = p["asymmetry"]
    p0 = 1 / (1 + g**2)
    lower = 2 * p0 * stats.t.cdf(g * z, df)
    upper = 1 - 2 * (1 - p0) * stats.t.sf(z / g, df)
    return np.where(z < 0, lower, upper)


def _skew_student_t_ppf(p: dict[str, np.ndarray], q: float, df: float) -> np.ndarray:
    g = p["asymmetry"]
    p0 = 1 / (1 + g**2)
    lower = p["loc"] + p["scale"] / g * stats.t.ppf(np.minimum(q / (2 * p0), 0.5), df)
    upper = p["loc"] + p["scale"] * g * stats.t.isf(np.minimum((1 - q) / (2 * (1 - p0)), 0.5), df)
    return np.where(q <= p0, lower, upper)


def _cases() -> list[Case]:
    out: list[Case] = []
    for e, df in (((), 4.0), ((3,), 4.0), ((), 1.5)):
        out.append(
            Case(
                kleros.layers.IndependentSkewStudentT,
                {"event_shape": e, "df": df},
                lambda p, df=df: _SkewStudentTReference(p, df),
                lambda p, y, df=df: _skew_student_t_cdf(p, y, df),
                lambda p, q, df=df: _skew_student_t_ppf(p, q, df),
                False,
                torch_equivalent=False,
                quantile_tol=1e-4,
            )
        )
    return out


CASES = _cases()
