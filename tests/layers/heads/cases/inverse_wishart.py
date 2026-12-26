"""The cases of the heads in ``kleros.layers.heads.inverse_wishart``."""

import numpy as np
import torch
from scipy import stats

import kleros
from cases._case import Case, Params, _no_cdf, _np


class _InverseWishartReference:
    """scipy's invwishart, matrix by matrix."""

    def __init__(self, p: Params, df: float) -> None:
        self.lower = _np(p)["scale_tril"]
        self.df = df
        self.dim = self.lower.shape[-1]

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        yy = y.detach().double().numpy()
        out = np.empty(yy.shape[:-2])
        for i in np.ndindex(out.shape):
            psi = self.lower[i] @ self.lower[i].T
            out[i] = stats.invwishart.logpdf(yy[i], df=self.df, scale=psi)
        return torch.as_tensor(out)

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        out = np.empty(self.lower.shape)
        for i in np.ndindex(self.lower.shape[:-2]):
            psi = self.lower[i] @ self.lower[i].T
            out[i] = stats.invwishart.rvs(df=self.df, scale=psi, random_state=rng)
        return torch.as_tensor(out)

    @property
    def mean(self) -> torch.Tensor:
        psi = self.lower @ np.swapaxes(self.lower, -1, -2)
        return torch.as_tensor(psi / (self.df - self.dim - 1))

    @property
    def stddev(self) -> torch.Tensor:
        psi = self.lower @ np.swapaxes(self.lower, -1, -2)
        diag = np.diagonal(psi, axis1=-2, axis2=-1)
        nu, dim = self.df, self.dim
        denom = (nu - dim) * (nu - dim - 1) ** 2 * (nu - dim - 3)
        var = (
            (nu - dim + 1) * psi**2 + (nu - dim - 1) * diag[..., :, None] * diag[..., None, :]
        ) / denom
        return torch.as_tensor(np.sqrt(var))


def _cases() -> list[Case]:
    out: list[Case] = []
    for shape, df in (((2, 2), 12.0), ((3, 3), 14.0)):
        out.append(
            Case(
                kleros.layers.InverseWishart,
                {"event_shape": shape, "df": df},
                lambda p, df=df: _InverseWishartReference(p, df),
                _no_cdf,
                None,
                False,
                torch_equivalent=False,
                matrix=True,
            )
        )
    return out


CASES = _cases()
