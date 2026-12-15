"""Posterior fits of the last-layer heads for fixed features (designs 0016 and 0020).

For fixed features and a fixed noise level, the bound that ``ELBOLoss`` maximises is a
quadratic in the posterior mean and a convex function of its covariance, so its maximiser
is closed form: the posterior of Bayesian linear regression, or the optimal ``q(u)`` of
the sparse variational GP, with the prior scaled by ``kl_weight``. The Student-t head adds
the Gamma posterior of its noise precision, whose optimum alternates with the weights
(variational EM). The classification heads have a closed-form covariance and a convex
problem in the means, solved by majorize-minimize steps with Boehning's bound on the
Hessian of the cross-entropy, accelerated by SQUAREM (design 0020). Everything here works
in whitened coordinates (``v ~ N(0, I)`` a priori) on float64 statistics on the CPU, and
never forms an inverse: the covariance factor comes from the Cholesky factor of the
precision, reversed (design 0016, D4).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros import _math, constraints
from kleros.layers.heads._base import _expand_per_element, _shape_str
from kleros.layers.last_layer._base import TRIL_FLOOR

if TYPE_CHECKING:
    from kleros.layers.last_layer._base import _LastLayerHead
    from kleros.layers.last_layer.classification import (
        SparseGPClassificationCategorical,
        VariationalDiscriminativeClassificationCategorical,
    )
    from kleros.layers.last_layer.regression import (
        SparseGPRegressionNormal,
        _RegressionHead,
        _RegressionOutputs,
    )

F64 = torch.float64
CPU = torch.device("cpu")
# EM on the noise stops when no noise standard deviation moves by more than this, relative.
NOISE_TOL = 1e-9
NOISE_ROUNDS = 200
# The fixed point of the shared covariance's output scales c_j stops at this change of log c.
SHARED_TOL = 1e-12
SHARED_ROUNDS = 500
# Rows per float64 chunk of the majorize-minimize steps of the classification fits.
CHUNK = 16_384


def check_fit_args(
    name: str, num_train: object, kl_weight: object, fit_noise: object = False
) -> None:
    """Raise ``ValueError`` for an invalid ``num_train``, ``kl_weight`` or ``fit_noise``."""
    if num_train is not None and (
        isinstance(num_train, bool) or not isinstance(num_train, int) or num_train < 1
    ):
        raise ValueError(
            f"{name}.fit_posterior_ takes num_train=None (the rows of batches) or an int >= 1, "
            f"as ELBOLoss, got {num_train!r}"
        )
    if not (
        isinstance(kl_weight, int | float)
        and not isinstance(kl_weight, bool)
        and math.isfinite(kl_weight)
        and kl_weight > 0
    ):
        raise ValueError(
            f"{name}.fit_posterior_ takes a finite kl_weight > 0, as ELBOLoss, got "
            f"{kl_weight!r}; with kl_weight=0 the posterior has no optimum"
        )
    if not isinstance(fit_noise, bool):
        raise ValueError(f"{name}.fit_posterior_ takes fit_noise=True or False, got {fit_noise!r}")


def check_mm_args(name: str, max_iter: object, tol: object) -> None:
    """Raise ``ValueError`` for an invalid ``max_iter`` or ``tol``."""
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError(f"{name}.fit_posterior_ takes an int max_iter >= 1, got {max_iter!r}")
    if not (
        isinstance(tol, int | float)
        and not isinstance(tol, bool)
        and math.isfinite(tol)
        and tol > 0
    ):
        raise ValueError(f"{name}.fit_posterior_ takes a finite tol > 0, got {tol!r}")


def batch_rows(
    head: _LastLayerHead, batches: Iterable[object]
) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
    """Yield ``(features [B, D], y [B, E], observed [B, E])`` per batch, on the CPU.

    The features keep their dtype, at least float32; ``y`` is float64. Raises for a batch
    that is not a pair or a triple of tensors of matching shapes, or a non-finite observed
    target.
    """
    name = type(head).__name__
    D = head.in_features
    event = head.event_shape
    for batch in batches:
        if not isinstance(batch, tuple | list) or len(batch) not in (2, 3):
            raise ValueError(
                f"{name}.fit_posterior_ takes batches of (features, y) or (features, y, mask), "
                f"for example [(backbone(x), y)], got an item of type {type(batch).__name__}"
                + (f" with {len(batch)} entries" if isinstance(batch, tuple | list) else "")
                + "; per-row statistics and weights are not supported"
            )
        features, y = batch[0], batch[1]
        mask = batch[2] if len(batch) == 3 else None
        if not isinstance(features, Tensor) or not isinstance(y, Tensor):
            raise ValueError(f"{name}.fit_posterior_ takes tensors (features, y[, mask])")
        lead = tuple(features.shape[:-1])
        if features.shape[-1:] != (D,) or tuple(y.shape) != lead + event:
            raise ValueError(
                f"{name}.fit_posterior_ expects features of shape [B..., {D}] and y of shape "
                f"[B..., *event_shape] = {_shape_str(lead + event)}, got "
                f"{_shape_str(features.shape)} and {_shape_str(y.shape)}"
            )
        full = lead + event
        if mask is None:
            observed = torch.ones(full, dtype=torch.bool)
        else:
            if not isinstance(mask, Tensor):
                raise ValueError(f"{name}.fit_posterior_ takes a bool tensor mask")
            observed = _expand_per_element(mask, full, len(event), "mask").detach().to(CPU)
        yd = y.detach().to(CPU).to(F64)
        bad = observed & ~torch.isfinite(yd)
        if bool(bad.any()):
            raise ValueError(
                f"{name}.fit_posterior_ found {int(bad.sum())} observed targets that are NaN or "
                "infinite; set those entries to False in mask"
            )
        n = math.prod(lead)
        dtype = torch.promote_types(features.dtype, torch.float32)
        yield (
            features.detach().to(CPU).to(dtype).reshape(n, D),
            yd.reshape(n, -1),
            observed.reshape(n, -1),
        )


def standardised_batches(
    head: _RegressionOutputs, batches: Iterable[object]
) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
    """Yield ``(features [B, D], y~ [B, E], observed [B, E])`` per batch, float64 on the CPU.

    ``y~`` is standardised with the head's statistics and 0 where not observed.
    """
    event = head.event_shape
    E = math.prod(event)
    loc = torch.broadcast_to(head.target_loc.detach().to(CPU).to(F64), event).reshape(-1)
    scale = torch.broadcast_to(head.target_scale.detach().to(CPU).to(F64), event).reshape(-1)
    for phi, yd, observed in batch_rows(head, batches):
        ys = torch.where(observed, (yd - loc) / scale, torch.zeros_like(yd))
        yield phi.to(F64), ys.reshape(-1, E), observed.reshape(-1, E)


class Statistics:
    """Per-output sums over the observed rows: ``G = sum u u^T``, ``b = sum u y~``, ...

    Rows with every output observed add to one matrix shared by all outputs; the others
    add to a per-output correction, allocated only when a row is partly observed.
    """

    def __init__(self, n: int, E: int) -> None:
        self.n, self.E = n, E
        self.full = torch.zeros(n, n, dtype=F64)
        self.part: Tensor | None = None
        self.b = torch.zeros(E, n, dtype=F64)
        self.r = torch.zeros(E, dtype=F64)
        self.count = torch.zeros(E, dtype=F64)
        self.extra = torch.zeros(E, dtype=F64)  # sum of a per-row constant, see add()
        self.rows = 0

    def add(self, u: Tensor, ys: Tensor, observed: Tensor, constant: Tensor | None = None) -> None:
        """Add rows ``u [B, n]`` with targets ``ys [B, E]``; ``constant [B]`` sums per output."""
        w = observed.to(F64)
        whole = observed.all(-1)
        uw = u[whole]
        self.full += uw.T @ uw
        if not bool(whole.all()):
            if self.part is None:
                self.part = torch.zeros(self.E, self.n, self.n, dtype=F64)
            some = ~whole
            for e in range(self.E):
                ue = u[some & observed[:, e]]
                self.part[e] += ue.T @ ue
        self.b += (w * ys).T @ u
        self.r += (w * ys * ys).sum(0)
        self.count += w.sum(0)
        if constant is not None:
            self.extra += (w * constant[:, None]).sum(0)
        self.rows += u.shape[0]

    def gram(self) -> Tensor:
        """Return ``G [E, n, n]``."""
        G = self.full.expand(self.E, self.n, self.n)
        return G + self.part if self.part is not None else G.clone()

    def scaled(self, num_train: int | None) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return ``G, b, r, count, extra`` scaled by ``num_train / rows``."""
        k = 1.0 if num_train is None else num_train / self.rows
        return self.gram() * k, self.b * k, self.r * k, self.count * k, self.extra * k


def inverse_factor(A: Tensor) -> Tensor:
    """Return the lower ``L`` with ``L L^T = A^-1``, from the Cholesky factor of ``A``.

    With ``P`` the reversal permutation and ``R R^T = P A P``, ``L = P R^-T P`` is lower
    triangular. Forming ``A^-1`` and factoring it fails for an ill-conditioned ``A``.
    """
    R = torch.linalg.cholesky(A.flip(-1, -2))
    eye = torch.eye(A.shape[-1], dtype=A.dtype).expand_as(A)
    Rinv: Tensor = torch.linalg.solve_triangular(R, eye, upper=False)
    return Rinv.transpose(-1, -2).flip(-1, -2)


def check_floor(name: str, smallest: Tensor) -> None:
    """Raise if a whitened conditional standard deviation is below what the head can store.

    ``smallest`` holds the diagonal of the Cholesky factor of the whitened covariance:
    the standard deviation of each weight given the ones before it, which is the marginal
    one for a diagonal covariance. The head stores that diagonal with a floor.
    """
    low = float(smallest.min())
    if not low > 2 * TRIL_FLOOR:
        raise ValueError(
            f"{name}.fit_posterior_ found a posterior narrower than the head can store: a "
            f"conditional standard deviation (a diagonal entry of the Cholesky factor of the "
            f"covariance) of {low:.1e} times its prior scale, below {2 * TRIL_FLOOR:g}; "
            "pass a smaller prior_scale to the head or a larger kl_weight"
        )


def write_dense_factor(param: Tensor, factors: Tensor) -> None:
    """Write lower factors ``[count, n, n]`` into a packed ``lower_cholesky`` raw tensor."""
    c = constraints.get("lower_cholesky")
    n = factors.shape[-1]
    raw = torch.stack([c.flatten(c.inverse(f, TRIL_FLOOR), (n, n)) for f in factors])
    param.copy_(raw.to(param.dtype))


def noise_std(head: _RegressionOutputs, sigma: Tensor, count: Tensor) -> None:
    """Set ``head.noise_rho`` to standard deviations ``sigma [E]``, where ``count > 0``."""
    rho = head.noise_rho
    floor = float(head.min_positive)
    sigma = sigma.clamp_min(2 * floor)
    raw = _math.inverse_softplus(sigma - floor)
    current = rho.detach().to(CPU).to(F64)
    rho.copy_(torch.where(count > 0, raw, current).to(rho.dtype))


def em(
    head: _RegressionOutputs,
    solve: Callable[[Tensor], Tensor],
    count: Tensor,
    fit_noise: bool,
    noise_prior: tuple[float, float] = (0.0, 0.0),
) -> None:
    """Run ``solve(sigma^2) -> E_q[sum of squared residuals]`` to a fixed point of the noise.

    ``noise_prior = (2 beta a0, 2 beta b0)`` adds the Gamma prior of the noise precision
    (the Student-t head): the optimal ``sigma^2`` is ``(R + 2 beta b0) / (n + 2 beta a0)``.
    """
    shape, rate = noise_prior
    for _ in range(NOISE_ROUNDS if fit_noise else 1):
        sigma = head._noise().detach().to(CPU).to(F64)
        resid = solve(sigma * sigma)
        if not fit_noise:
            return
        weight = count + shape
        new = torch.sqrt((resid.clamp_min(0) + rate) / weight.clamp_min(1e-300))
        noise_std(head, new, weight)
        moved = head._noise().detach().to(CPU).to(F64)
        if float(((moved - sigma).abs() / sigma).max()) < NOISE_TOL:
            break
    solve(head._noise().detach().to(CPU).to(F64) ** 2)


@torch.no_grad()
def fit_regression(
    head: _RegressionHead,
    batches: Iterable[object],
    num_train: int | None,
    kl_weight: float,
    fit_noise: bool,
    noise_prior: tuple[float, float] = (0.0, 0.0),
) -> None:
    """Set the posterior of a linear regression head to the optimum of the bound.

    ``noise_prior`` is the Gamma prior ``(a0, b0)`` of the noise precision of the
    Student-t head, ``(0, 0)`` for the Normal head.
    """
    name = type(head).__name__
    D = head.in_features
    E = math.prod(head.event_shape)
    bias = head._layer_bias
    s = head._prior_scales(F64, CPU)
    n = D + int(bias)
    stats = Statistics(n, E)
    for phi, ys, observed in standardised_batches(head, batches):
        u = torch.cat([phi, torch.ones(len(phi), 1, dtype=F64)], -1) if bias else phi
        stats.add(u * s, ys, observed)
    if stats.rows == 0:
        raise ValueError(f"{name}.fit_posterior_ got no rows in batches")
    G, b, r, count, _ = stats.scaled(num_train)
    beta = float(kl_weight)
    dense = head._layer_covariance == "dense"
    shared = head._layer_shared
    eye = torch.eye(n, dtype=F64)
    out: dict[str, Tensor] = {}

    def solve(sigma2: Tensor) -> Tensor:
        # A_j = G_j / (beta sigma_j^2) + I is the precision of q(v_j) for c_j = 1.
        A = G / (beta * sigma2)[:, None, None] + eye
        mu = torch.cholesky_solve(
            (b / (beta * sigma2)[:, None])[..., None], torch.linalg.cholesky(A)
        )[..., 0]
        diag_a = torch.diagonal(A, dim1=-2, dim2=-1)
        c = torch.ones(E, dtype=F64)
        if not shared:
            factor = inverse_factor(A) if dense else 1 / diag_a  # [E, n, n] or variances [E, n]
        else:
            # S^-1 = sum_j c_j A_j / E and c_j = n / tr(S A_j): the optimum of the shared
            # family, a fixed point (design 0016); c is normalised to geometric mean 1.
            for _ in range(SHARED_ROUNDS if E > 1 else 0):
                B = (c[:, None, None] * A).sum(0) / E
                if dense:
                    solved = torch.cholesky_solve(A, torch.linalg.cholesky(B))
                    t = torch.diagonal(solved, dim1=-2, dim2=-1).sum(-1)
                else:
                    t = (diag_a / torch.diagonal(B)).sum(-1)
                new = n / t
                new = new / torch.exp(torch.log(new).mean())
                done = float((torch.log(new) - torch.log(c)).abs().max()) < SHARED_TOL
                c = new
                if done:
                    break
            B = (c[:, None, None] * A).sum(0) / E
            factor = (inverse_factor(B) if dense else 1 / torch.diagonal(B))[None]
        out.update(mu=mu, factor=factor, c=c)
        # E_q[sum (y~ - u v)^2] = r - 2 b.mu + mu^T G mu + tr(G Sigma_j), Sigma_j = c_j L L^T
        if dense:
            fj = factor.expand(E, n, n) * c.sqrt()[:, None, None]
            trace = ((G @ fj) * fj).sum((-1, -2))
        else:
            dg = torch.diagonal(G, dim1=-2, dim2=-1)
            trace = (dg * factor.expand(E, n) * c[:, None]).sum(-1)
        quad = torch.einsum("ei,eik,ek->e", mu, G, mu)
        return r - 2 * (b * mu).sum(-1) + quad + trace

    a0, b0 = noise_prior
    em(head, solve, count, fit_noise, (2 * beta * a0, 2 * beta * b0))
    mu, factor, c = out["mu"], out["factor"], out["c"]
    check_floor(name, torch.diagonal(factor, dim1=-2, dim2=-1) if dense else factor.sqrt())
    w = mu * s
    head.weight_loc.copy_(w[:, :D].to(head.weight_loc.dtype))
    if head.bias_loc is not None:
        head.bias_loc.copy_(w[:, D].to(head.bias_loc.dtype))
    if dense:
        write_dense_factor(head.scale_tril_raw, factor)
    else:
        raw = _math.inverse_softplus(factor.sqrt() - TRIL_FLOOR)
        head.scale_tril_raw.copy_(raw.to(head.scale_tril_raw.dtype))
    if head.cov_log_scale is not None:
        head.cov_log_scale.copy_(torch.log(c).to(head.cov_log_scale.dtype))


@torch.no_grad()
def fit_sparse_gp(
    head: SparseGPRegressionNormal,
    batches: Iterable[object],
    num_train: int | None,
    kl_weight: float,
    fit_noise: bool,
) -> None:
    """Set ``q(u)`` and ``constant`` of a ``SparseGPRegressionNormal`` to the optimum."""
    name = type(head).__name__
    J = math.prod(head.event_shape)
    M = head.num_inducing
    device = head.inducing_points.device
    dtype = head._cholesky_dtype()
    s0 = float(head._outputscale())
    stats = Statistics(M + 1, J)
    for phi, ys, observed in standardised_batches(head, batches):
        a = head._basis(phi.to(device, dtype))[0].to(CPU).to(F64)  # rows L^-1 k(Z, phi)
        u = torch.cat([a, torch.ones(len(a), 1, dtype=F64)], -1)  # the constant's column
        stats.add(u, ys, observed, constant=s0 - (a * a).sum(-1))
    if stats.rows == 0:
        raise ValueError(f"{name}.fit_posterior_ got no rows in batches")
    G, b, r, count, extra = stats.scaled(num_train)
    if bool((count == 0).any()):
        missing = (count == 0).nonzero().flatten().tolist()[:5]
        raise ValueError(
            f"{name}.fit_posterior_ found no observed target for outputs {missing}: their "
            "constant has no prior; pass rows where they are observed"
        )
    beta = float(kl_weight)
    prior = torch.full((M + 1,), beta, dtype=F64)
    prior[M] = 0.0  # the constant is a point estimate without prior
    eye = torch.eye(M, dtype=F64)
    out: dict[str, Tensor] = {}

    def solve(sigma2: Tensor) -> Tensor:
        A = G / sigma2[:, None, None] + torch.diag(prior)
        mu = torch.cholesky_solve((b / sigma2[:, None])[..., None], torch.linalg.cholesky(A))[
            ..., 0
        ]
        # S^-1 = I + sum_j G_j / (beta J sigma_j^2) over the inducing block, one S for all.
        inner = G[:, :M, :M]
        factor = inverse_factor(eye + (inner / sigma2[:, None, None]).sum(0) / (beta * J))
        out.update(mu=mu, factor=factor)
        trace = ((inner @ factor) * factor).sum((-1, -2))
        quad = torch.einsum("ei,eik,ek->e", mu, G, mu)
        return r - 2 * (b * mu).sum(-1) + quad + trace + extra

    em(head, solve, count, fit_noise)
    mu, factor = out["mu"], out["factor"]
    check_floor(name, torch.diagonal(factor))
    head.inducing_loc.copy_(mu[:, :M].to(head.inducing_loc.dtype))
    head.constant.copy_(mu[:, M].to(head.constant.dtype))
    write_dense_factor(head.scale_tril_raw, factor[None])


# ---------------------------------------------------------------- classification (design 0020)


def class_rows(
    head: _LastLayerHead, batches: Iterable[object], K: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``features [N, D]``, ``labels [N, E]`` (int64) and ``observed [N, E]``.

    One pass over ``batches``; the features keep their dtype, at least float32. Raises for
    an observed label that is not a class index ``0, ..., K - 1``.
    """
    name = type(head).__name__
    feats, labels, masks = [], [], []
    for phi, yd, observed in batch_rows(head, batches):
        bad = observed & ((yd != torch.round(yd)) | (yd < 0) | (yd > K - 1))
        if bool(bad.any()):
            value = float(yd[bad][0])
            raise ValueError(
                f"{name}.fit_posterior_ expects class indices 0, ..., {K - 1} in y, got "
                f"{value:g}; set unobserved entries to False in mask"
            )
        feats.append(phi)
        labels.append(torch.where(observed, yd, torch.zeros_like(yd)).long())
        masks.append(observed)
    if not feats:
        raise ValueError(f"{name}.fit_posterior_ got no rows in batches")
    dtype = feats[0].dtype
    for f in feats[1:]:
        dtype = torch.promote_types(dtype, f.dtype)
    return torch.cat([f.to(dtype) for f in feats]), torch.cat(labels), torch.cat(masks)


def _helmert(K: int) -> Tensor:
    """Return an orthonormal ``Q [K, K]`` whose first column is ``1 / sqrt(K)``."""
    A = torch.eye(K, dtype=F64)
    A[:, 0] = 1.0
    Q: Tensor = torch.linalg.qr(A)[0]
    return Q if float(Q[0, 0]) > 0 else -Q


class _Multinomial:
    """``f(V) = k sum_{n,e} o_ne CE(V_e u_n, y_ne) + beta/2 sum prior * V^2`` and its MM step.

    ``U [N, n]`` holds the whitened rows (with the bias or constant column), ``V [E, K, n]``
    the whitened means of the logits, ``prior [n]`` is 1 for a column with a standard
    normal prior and 0 for one without (the constant of the GP head). The step minimises
    the quadratic majorizer given by Boehning's bound ``(I - 1 1^T / K) / 2`` on the
    Hessian of the cross-entropy in the logits: in a Helmert basis its first direction (a
    constant added to every logit) has curvature 0, the others 1/2, so the majorizer of
    output ``e`` has the fixed matrix ``G_e / 2 + beta diag(prior)`` on those, factored
    once.
    """

    def __init__(
        self, U: Tensor, Y: Tensor, mask: Tensor, K: int, prior: Tensor, beta: float, k: float
    ) -> None:
        self.U, self.Y, self.mask = U, Y, mask
        self.K, self.prior, self.beta, self.k = K, prior, beta, k
        self.Q = _helmert(K)
        n = U.shape[1]
        E = Y.shape[1]
        self.gram = torch.zeros(E, n, n, dtype=F64)
        for start in range(0, U.shape[0], CHUNK):
            u = U[start : start + CHUNK].to(F64)
            o = mask[start : start + CHUNK].to(F64)
            for e in range(E):
                self.gram[e] += (u * o[:, e : e + 1]).T @ u
        self.gram *= k
        self.chol = torch.linalg.cholesky(0.5 * self.gram + beta * torch.diag(prior))

    def value_grad(self, V: Tensor) -> tuple[float, Tensor]:
        """Return ``f(V)`` and its gradient ``[E, K, n]``."""
        total = torch.zeros((), dtype=F64)
        grad = torch.zeros_like(V)
        for start in range(0, self.U.shape[0], CHUNK):
            u = self.U[start : start + CHUNK].to(F64)
            y = self.Y[start : start + CHUNK]
            o = self.mask[start : start + CHUNK].to(F64)
            logp = torch.log_softmax(torch.einsum("nd,ekd->nek", u, V), -1)
            total -= (torch.gather(logp, -1, y[..., None])[..., 0] * o).sum()
            resid = (logp.exp() - F.one_hot(y, self.K).to(F64)) * o[..., None]
            grad += torch.einsum("nek,nd->ekd", resid, u)
        penalty = 0.5 * self.beta * (V * V * self.prior).sum()
        return float(total * self.k + penalty), grad * self.k + self.beta * V * self.prior

    def step(self, V: Tensor, grad: Tensor) -> Tensor:
        """Return the minimiser of the majorizer at ``V``."""
        gq = torch.einsum("kj,ekd->ejd", self.Q, grad)
        dq = torch.empty_like(gq)
        dq[:, 0] = -torch.einsum("kj,ekd->ejd", self.Q, V)[:, 0] * self.prior
        rhs = gq[:, 1:].transpose(-1, -2)  # [E, n, K - 1]
        dq[:, 1:] = -torch.cholesky_solve(rhs, self.chol).transpose(-1, -2)
        return V + torch.einsum("kj,ejd->ekd", self.Q, dq)

    def minimise(self, V: Tensor, max_iter: int, tol: float) -> tuple[Tensor, bool]:
        """Run SQUAREM-accelerated MM steps from ``V``; the bound never rises.

        Returns the last iterate and whether the relative change of the bound fell below
        ``tol`` within ``max_iter`` steps.
        """
        f, g = self.value_grad(V)
        for _ in range(max_iter):
            V1 = self.step(V, g)
            _, g1 = self.value_grad(V1)
            V2 = self.step(V1, g1)
            f2, g2 = self.value_grad(V2)
            r, v = V1 - V, V2 - 2 * V1 + V
            vv = float((v * v).sum())
            alpha = -math.sqrt(float((r * r).sum()) / vv) if vv > 0 else -1.0
            if alpha < -1.0:  # an extrapolation, kept only if it lowers the bound
                Vx = V - 2 * alpha * r + alpha * alpha * v
                fx, gx = self.value_grad(Vx)
                if fx < f2:
                    V2, f2, g2 = Vx, fx, gx
            done = abs(f - f2) <= tol * max(1.0, abs(f2))
            V, f, g = V2, f2, g2
            if done:
                return V, True
        return V, False


def warn_not_converged(name: str, max_iter: int, tol: float) -> None:
    """Warn that the majorize-minimize steps stopped at ``max_iter``."""
    warnings.warn(
        f"{name}.fit_posterior_ stopped after max_iter={max_iter} steps before the bound "
        f"changed by less than tol={tol:g}, relative; the posterior is the last step, never "
        "worse than the start. Pass a larger max_iter",
        UserWarning,
        stacklevel=3,
    )


@torch.no_grad()
def fit_discriminative(
    head: VariationalDiscriminativeClassificationCategorical,
    batches: Iterable[object],
    num_train: int | None,
    kl_weight: float,
    max_iter: int,
    tol: float,
) -> bool:
    """Set the posterior of the discriminative head to the optimum of its Jensen bound.

    Returns whether the steps converged.
    """
    name = type(head).__name__
    K, D = head.num_categories, head.in_features
    E = math.prod(head.event_shape)
    bias = head._layer_bias
    phi, labels, observed = class_rows(head, batches, K)
    s = torch.full((D + int(bias),), head._layer_prior_scale, dtype=F64)
    if bias:
        s[D] = head._layer_bias_prior_scale
    U = phi * s[:D].to(phi.dtype)
    if bias:
        U = torch.cat([U, U.new_full((len(U), 1), head._layer_bias_prior_scale)], -1)
    k = 1.0 if num_train is None else num_train / len(U)
    beta = float(kl_weight)
    n = U.shape[1]
    problem = _Multinomial(U, labels, observed, K, torch.ones(n, dtype=F64), beta, k)
    # All E K rows share one covariance: C^-1 = I + sum_e G_e / (beta E K).
    A = torch.eye(n, dtype=F64) + problem.gram.sum(0) / (beta * E * K)
    dense = head._layer_covariance == "dense"
    factor = inverse_factor(A[None]) if dense else 1 / torch.diagonal(A)[None]
    check_floor(name, torch.diagonal(factor, dim1=-2, dim2=-1) if dense else factor.sqrt())
    W = head.weight_loc.detach().to(CPU).to(F64)
    if bias:
        assert head.bias_loc is not None
        W = torch.cat([W, head.bias_loc.detach().to(CPU).to(F64)[..., None]], -1)
    V, converged = problem.minimise(W / s, max_iter, tol)
    V = V * s
    head.weight_loc.copy_(V[..., :D].to(head.weight_loc.dtype))
    if head.bias_loc is not None:
        head.bias_loc.copy_(V[..., D].to(head.bias_loc.dtype))
    if dense:
        write_dense_factor(head.scale_tril_raw, factor)
    else:
        raw = _math.inverse_softplus(factor.sqrt() - TRIL_FLOOR)
        head.scale_tril_raw.copy_(raw.to(head.scale_tril_raw.dtype))
    return converged


@torch.no_grad()
def fit_sparse_gp_classification(
    head: SparseGPClassificationCategorical,
    batches: Iterable[object],
    num_train: int | None,
    kl_weight: float,
    max_iter: int,
    tol: float,
) -> bool:
    """Set ``q(u)`` and ``constant`` of the sparse GP classifier to the optimum (Jensen).

    Returns whether the steps converged.
    """
    name = type(head).__name__
    K, M = head.num_categories, head.num_inducing
    device = head.inducing_points.device
    dtype = head._cholesky_dtype()
    phi, labels, observed = class_rows(head, batches, K)
    rows = []
    for start in range(0, len(phi), CHUNK):
        chunk = phi[start : start + CHUNK].to(device, dtype)
        rows.append(head._basis(chunk)[0].to(CPU).to(phi.dtype))  # L^-1 k(Z, phi)
    a = torch.cat(rows)
    U = torch.cat([a, a.new_ones(len(a), 1)], -1)  # the constant's column, without prior
    k = 1.0 if num_train is None else num_train / len(U)
    beta = float(kl_weight)
    prior = torch.ones(M + 1, dtype=F64)
    prior[M] = 0.0
    if not bool(observed.any()):
        raise ValueError(
            f"{name}.fit_posterior_ found no observed label: the constant has no prior; pass "
            "rows where the label is observed"
        )
    problem = _Multinomial(U, labels, observed, K, prior, beta, k)
    # One whitened S for the K latent functions: S^-1 = I + G_a / (beta K).
    eye = torch.eye(M, dtype=F64)
    factor = inverse_factor((eye + problem.gram[0, :M, :M] / (beta * K))[None])
    check_floor(name, torch.diagonal(factor, dim1=-2, dim2=-1))
    V = torch.cat(
        [
            head.inducing_loc.detach().to(CPU).to(F64),
            head.constant.detach().to(CPU).to(F64)[:, None],
        ],
        -1,
    )[None]
    V, converged = problem.minimise(V, max_iter, tol)
    head.inducing_loc.copy_(V[0, :, :M].to(head.inducing_loc.dtype))
    head.constant.copy_(V[0, :, M].to(head.constant.dtype))
    write_dense_factor(head.scale_tril_raw, factor)
    return converged
