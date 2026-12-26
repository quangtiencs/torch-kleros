"""The cases of the heads in ``kleros.layers.heads.multivariate_student_t``."""

import numpy as np
import torch
from scipy import stats

import kleros
from cases._case import Case, Params, _lowrank_sigma, _np, _row_norm


def _lowrank_tril(q: dict[str, np.ndarray]) -> np.ndarray:
    """Cholesky factor of W W' + diag(d^2), in float64."""
    w, d = q["cov_factor"], q["scale_diag"]
    eye = np.eye(d.shape[-1])
    return np.linalg.cholesky(w @ np.swapaxes(w, -1, -2) + eye * (d * d)[..., None, :])


class _MultivariateTReference:
    """scipy's multivariate t, row by row, with the methods the tests use."""

    def __init__(self, p: Params, df: float, lower: np.ndarray) -> None:
        self.loc, self.df, self.lower = _np(p)["loc"], df, lower

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        yy = y.detach().double().numpy()
        out = np.empty(yy.shape[:-1])
        for i in np.ndindex(out.shape):
            shape = self.lower[i] @ self.lower[i].T
            out[i] = stats.multivariate_t.logpdf(yy[i], self.loc[i], shape, df=self.df)
        return torch.as_tensor(out)

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        eps = rng.standard_normal(self.loc.shape)
        w = rng.gamma(self.df / 2, 2 / self.df, self.loc.shape[:-1])
        x = (self.lower @ eps[..., None])[..., 0] / np.sqrt(w)[..., None]
        return torch.as_tensor(self.loc + x)

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor(self.loc)

    @property
    def stddev(self) -> torch.Tensor:
        sigma = np.sqrt((self.lower**2).sum(-1))
        return torch.as_tensor(sigma * np.sqrt(self.df / (self.df - 2)))


def _cases() -> list[Case]:
    out: list[Case] = []
    for size, df in ((3, 4.0), (2, 1.5)):
        out.append(
            Case(
                kleros.layers.MultivariateStudentTTriL,
                {"event_shape": (size,), "df": df},
                lambda p, df=df: _MultivariateTReference(p, df, _np(p)["scale_tril"]),
                lambda p, y, df=df: stats.t.cdf(y, df, p["loc"], _row_norm(p["scale_tril"])),
                lambda p, q, df=df: stats.t.ppf(q, df, p["loc"], _row_norm(p["scale_tril"])),
                True,
                torch_equivalent=False,
            )
        )
    for size, rank, df in ((4, 2, 5.0),):
        out.append(
            Case(
                kleros.layers.MultivariateStudentTLowRank,
                {"event_shape": (size,), "df": df, "rank": rank},
                lambda p, df=df: _MultivariateTReference(p, df, _lowrank_tril(_np(p))),
                lambda p, y, df=df: stats.t.cdf(y, df, p["loc"], _lowrank_sigma(p)),
                lambda p, q, df=df: stats.t.ppf(q, df, p["loc"], _lowrank_sigma(p)),
                True,
                torch_equivalent=False,
            )
        )
    return out


CASES = _cases()
