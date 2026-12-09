"""Candidate kernels and frequency draws of design 0014. Prototype, not library code.

``kernel(d2, kind)`` is the correlation at squared distance ``d2`` (in lengthscales);
``frequencies(...)`` draws the frequencies of random Fourier features, independent
(Rahimi and Recht) or orthogonal in blocks of ``D`` rows (Yu et al.). ``GPReg`` and
``GPCls`` are the library's sparse GP heads with the kernel swapped.
"""

import math

import torch
from torch import Tensor

import kleros
from kleros.layers.last_layer._base import quadratic
from kleros.layers.last_layer._gp import JITTER, _sq_dist

KINDS = ("rbf", "matern32", "matern52")
NU = {"matern32": 1.5, "matern52": 2.5}
# Floor of d2 before the square root: the gradient of sqrt is infinite at 0, and the
# Matérn kernels have zero slope there, so the product is NaN without it.
TINY = 1e-30


def kernel(d2: Tensor, kind: str, safe: bool = True) -> Tensor:
    """Correlation at squared distance ``d2``, measured in lengthscales."""
    if kind == "rbf":
        return torch.exp(-0.5 * d2)
    r = torch.sqrt(torch.clamp(d2, min=TINY) if safe else d2)
    if kind == "matern32":
        a = math.sqrt(3.0) * r
        return (1 + a) * torch.exp(-a)
    a = math.sqrt(5.0) * r
    return (1 + a + a * a / 3) * torch.exp(-a)


def radii(n: int, D: int, kind: str, g: torch.Generator) -> Tensor:
    """Norms of ``n`` frequencies: chi with ``D`` dof, times sqrt(2 nu / chi2(2 nu))."""
    r = torch.randn(n, D, generator=g, dtype=torch.float64).norm(dim=1)
    if kind == "rbf":
        return r
    nu = NU[kind]
    u = 2 * torch._standard_gamma(torch.full((n,), nu, dtype=torch.float64), generator=g)
    return r * torch.sqrt(2 * nu / u)


def frequencies(n: int, D: int, kind: str, orthogonal: bool, g: torch.Generator) -> Tensor:
    """``n`` frequencies at lengthscale 1, ``[n, D]``, float64.

    Independent: a uniform direction times the radius. Orthogonal: the rows of uniformly
    random orthogonal matrices (QR of a Gaussian matrix, signs of R's diagonal fixed), in
    blocks of ``D``, the last block cut, times independent radii. Every row has the same
    distribution in both cases, so both estimates are unbiased.
    """
    if orthogonal:
        blocks = []
        for _ in range(math.ceil(n / D)):
            q, r = torch.linalg.qr(torch.randn(D, D, generator=g, dtype=torch.float64))
            blocks.append((q * torch.sign(torch.diagonal(r))).T)
        direction = torch.cat(blocks)[:n]
    else:
        w = torch.randn(n, D, generator=g, dtype=torch.float64)
        direction = w / w.norm(dim=1, keepdim=True)
    return direction * radii(n, D, kind, g)[:, None]


def rff(in_features: int, out_features: int, kind: str, orthogonal: bool, seed: int,
        lengthscale: float | None = None) -> kleros.layers.RandomFourierFeatures:  # fmt: skip
    """The library's layer with its frequencies replaced."""
    layer = kleros.layers.RandomFourierFeatures(
        in_features=in_features, out_features=out_features, lengthscale=lengthscale
    )
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        layer.frequencies.copy_(frequencies(out_features // 2, in_features, kind, orthogonal, g))
    return layer


class _Kernel:
    """Replaces the RBF of ``_SparseGP._inverse`` and ``_SparseGP._gp``."""

    kind = "rbf"

    def _inverse(self) -> Tensor:
        if self._frozen_inverse is not None:
            return self._frozen_inverse
        dtype = self._cholesky_dtype()
        z = self.inducing_points.to(dtype)
        z = z - z.mean(0)
        ell, s0 = self._lengthscale().to(dtype), self._outputscale().to(dtype)
        eye = torch.eye(self.num_inducing, dtype=dtype, device=z.device)
        kzz = s0 * kernel(_sq_dist(z, z) / (ell * ell), self.kind) + JITTER[dtype] * s0 * eye
        chol = torch.linalg.cholesky(kzz)
        return torch.linalg.solve_triangular(chol, eye, upper=False)

    def _gp(self, phi: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        dtype = phi.dtype
        z = self.inducing_points.to(dtype)
        centre = z.mean(0)
        ell, s0 = self._lengthscale().to(dtype), self._outputscale().to(dtype)
        d2 = _sq_dist((phi - centre)[..., None, :], z - centre)[..., 0, :]
        kxz = s0 * kernel(d2 / (ell * ell), self.kind)
        a = kxz @ self._inverse().to(dtype).T
        mean = self.constant.to(dtype) + a @ self.inducing_loc.to(dtype).T
        spread = quadratic(a, self._scale_tril().to(dtype)[None], True)[..., 0]
        var = torch.clamp(s0 - a.pow(2).sum(-1) + spread, min=0)
        return mean, var, s0


class GPReg(_Kernel, kleros.layers.SparseGPRegressionNormal):
    pass


class GPCls(_Kernel, kleros.layers.SparseGPClassificationCategorical):
    pass


def gp_head(cls: type, kind: str, **kwargs: object):  # noqa: ANN201
    head = cls(**kwargs)
    head.kind = kind
    return head


def mean_pairwise_distance(features: Tensor, rows: int = 1000, seed: int = 0) -> float:
    g = torch.Generator().manual_seed(seed)
    pick = torch.randperm(len(features), generator=g)[:rows]
    return float(torch.pdist(features[pick].double()).mean())


def auroc(inside: Tensor, outside: Tensor) -> float:
    """Probability that an outside score exceeds an inside one (ties count half)."""
    a, b = inside.double().flatten(), outside.double().flatten()
    above = (b[:, None] > a[None]).double().mean()
    ties = (b[:, None] == a[None]).double().mean()
    return float(above + 0.5 * ties)
