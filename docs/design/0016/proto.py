"""Prototype of design 0016: the closed-form posterior of the Gaussian last layers.

``fit_vll(head, batches, ...)`` and ``fit_gp(head, batches, ...)`` set the variational
posterior of ``VariationalRegressionNormal`` and ``SparseGPRegressionNormal`` to the
maximiser of the bound of ``ELBOLoss(head, model, num_train, kl_weight)`` for the features
in ``batches``, with everything else held fixed. ``noise_steps > 0`` alternates with the
closed-form noise (EM) for that many rounds.

Whitened coordinates throughout: the head's weights of output j are ``w_j = D_s v_j`` with
the prior ``v_j ~ N(0, I)``, so the features enter as ``u = D_s phi`` (with the bias
column). Sufficient statistics per output: ``G_j = sum m w u u^T``, ``b_j = sum m w u y~``,
``r_j = sum m w y~^2``, ``n_j = sum m w``, in float64.

Run ``python proto.py`` for the checks: the gradient of the bound with respect to every
posterior parameter vanishes after the fit, and it matches the exact posterior.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch

import kleros
from kleros import _math, constraints
from kleros.layers.last_layer._base import TRIL_FLOOR
from kleros.layers.last_layer._gp import _sq_dist, correlation

F64 = torch.float64


# ---------------------------------------------------------------------------- statistics


def _standardise(head, y: torch.Tensor) -> torch.Tensor:
    loc = head.target_loc.to(F64)
    scale = head.target_scale.to(F64)
    return ((y.to(F64) - loc) / scale).reshape(y.shape[0], -1)


def _accumulate(rows: Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], E: int):
    """Sum ``G [E, n, n]``, ``b [E, n]``, ``r [E]``, ``n [E]`` and the row count."""
    G = b = r = cnt = None
    total = 0
    for u, ys, m in rows:  # u [B, n], ys [B, E] (NaN where masked), m [B, E] bool
        mw = m.to(F64)
        ys = torch.where(m, ys, torch.zeros_like(ys))
        uu = torch.einsum("be,bi,bk->eik", mw, u, u)
        ub = torch.einsum("be,bi->ei", mw * ys, u)
        if G is None:
            G, b = uu, ub
            r, cnt = (mw * ys * ys).sum(0), mw.sum(0)
        else:
            G, b = G + uu, b + ub
            r, cnt = r + (mw * ys * ys).sum(0), cnt + mw.sum(0)
        total += u.shape[0]
    assert G is not None, "no batches"
    return G, b, r, cnt, total


def _mask(y: torch.Tensor) -> torch.Tensor:
    return ~torch.isnan(y)


# ---------------------------------------------------------------------------- VLL


def _vll_rows(head, batches):
    s = head._prior_scales(F64, torch.device("cpu"))
    for phi, y in batches:
        u = phi.to(F64)
        if head._layer_bias:
            u = torch.cat([u, torch.ones(u.shape[0], 1, dtype=F64)], -1)
        ys = _standardise(head, y)
        yield u * s, ys, _mask(ys)


@torch.no_grad()
def _set_noise(head, sigma: torch.Tensor) -> None:
    raw = _math.inverse_softplus((sigma - head.min_positive).to(F64))
    head.noise_rho.copy_(raw.to(head.noise_rho.dtype))


def _inv_factor(A: torch.Tensor) -> torch.Tensor:
    """Lower ``L`` with ``L L^T = A^-1`` from the Cholesky factor of ``A``; no inverse.

    With ``P`` the reversal permutation and ``R R^T = P A P``, ``L = P R^-T P`` is lower
    triangular. Forming ``A^-1`` and factoring it fails for an ill-conditioned ``A``.
    """
    Af = A.flip(-1, -2)
    R = torch.linalg.cholesky(Af)
    eye = torch.eye(A.shape[-1], dtype=A.dtype).expand_as(A)
    Rinv = torch.linalg.solve_triangular(R, eye, upper=False)
    return Rinv.transpose(-1, -2).flip(-1, -2)


def _write_factor(head, L: torch.Tensor, dense: bool) -> None:
    """Write whitened factors ``L [count, n, n]`` (dense) or variances ``[count, n]``."""
    if dense:
        c = constraints.get("lower_cholesky")
        n = L.shape[-1]
        raw = torch.stack([c.flatten(c.inverse(f, TRIL_FLOOR), (n, n)) for f in L])
    else:
        raw = _math.inverse_softplus(L.sqrt() - TRIL_FLOOR)
    head.scale_tril_raw.copy_(raw.to(head.scale_tril_raw.dtype))


@torch.no_grad()
def fit_vll(head, batches, *, num_train=None, kl_weight=1.0, noise_steps=0, shared_iters=50):
    """Set the posterior of a ``VariationalRegressionNormal`` to the optimum of the bound."""
    batches = list(batches)
    E = head.noise_rho.shape[0]
    G, b, r, cnt, rows = _accumulate(_vll_rows(head, batches), E)
    k = (num_train if num_train is not None else rows) / rows
    G, b, r, cnt = G * k, b * k, r * k, cnt * k
    beta = float(kl_weight)
    n = G.shape[-1]
    eye = torch.eye(n, dtype=F64)
    dense = head._layer_covariance == "dense"
    s = head._prior_scales(F64, torch.device("cpu"))
    for step in range(noise_steps + 1):
        sigma2 = (head._noise().to(F64)) ** 2  # [E]
        A = G / (beta * sigma2[:, None, None]) + eye  # [E, n, n]: S_j^-1 for c_j = 1
        RA = torch.linalg.cholesky(A)
        mu = torch.cholesky_solve((b / (beta * sigma2[:, None]))[..., None], RA)[..., 0]
        diagA = torch.diagonal(A, dim1=-2, dim2=-1)
        c = torch.ones(E, dtype=F64)
        if not head._layer_shared:
            F = _inv_factor(A) if dense else 1 / diagA  # factor (dense) or variances (diag)
        else:
            for _ in range(shared_iters if E > 1 else 1):
                # S0^-1 = sum_j c_j A_j / E;  c_j = n / tr(S0 A_j)
                B = (c[:, None, None] * A).sum(0) / E
                if dense:
                    RB = torch.linalg.cholesky(B)
                    t = torch.diagonal(torch.cholesky_solve(A, RB), dim1=-2, dim2=-1).sum(-1)
                else:
                    t = (diagA / torch.diagonal(B)).sum(-1)
                c = n / t
            g = torch.exp(torch.log(c).mean())
            c = c / g
            B = (c[:, None, None] * A).sum(0) / E
            F = (_inv_factor(B) if dense else 1 / torch.diagonal(B))[None]  # S0 = B^-1
        if step < noise_steps:
            # sigma_j^2 = E_q[sum (y - u v)^2] / n_j with q(v_j) = N(mu_j, c_j S)
            if dense:
                Ff = F.expand(E, n, n) * c.sqrt()[:, None, None]
                trGS = (torch.linalg.matmul(G, Ff) * Ff).sum((-1, -2))
            else:
                trGS = (torch.diagonal(G, dim1=-2, dim2=-1) * F.expand(E, n) * c[:, None]).sum(-1)
            quad = torch.einsum("ei,eik,ek->e", mu, G, mu)
            resid = r - 2 * (b * mu).sum(-1) + quad + trGS
            _set_noise(head, (resid / cnt).clamp_min(1e-12).sqrt())
    w = mu * s  # back from whitened coordinates
    D = head.in_features
    head.weight_loc.copy_(w[:, :D].to(head.weight_loc.dtype))
    if head.bias_loc is not None:
        head.bias_loc.copy_(w[:, D].to(head.bias_loc.dtype))
    _write_factor(head, F, dense)
    if head.cov_log_scale is not None:
        head.cov_log_scale.copy_(torch.log(c).to(head.cov_log_scale.dtype))
    return head


# ---------------------------------------------------------------------------- sparse GP


def _gp_features(head, phi: torch.Tensor) -> torch.Tensor:
    """Rows ``a = L^-1 k(Z, phi)`` in float64, as ``_SparseGP._gp`` computes them."""
    z = head.inducing_points.to(F64)
    centre = z.mean(0)
    ell, s0 = head._lengthscale().to(F64), head._outputscale().to(F64)
    d2 = _sq_dist((phi.to(F64) - centre)[..., None, :], z - centre)[..., 0, :]
    kxz = s0 * correlation(d2 / (ell * ell), head.kernel)
    return kxz @ head._inverse().to(F64).T


@torch.no_grad()
def fit_gp(head, batches, *, num_train=None, kl_weight=1.0, noise_steps=0):
    """Set ``q(u)`` and ``constant`` of a ``SparseGPRegressionNormal`` to the optimum."""
    batches = list(batches)
    J = head.noise_rho.shape[0]

    def rows():
        for phi, y in batches:
            a = _gp_features(head, phi)
            u = torch.cat([a, torch.ones(a.shape[0], 1, dtype=F64)], -1)  # constant column
            ys = _standardise(head, y)
            yield u, ys, _mask(ys)

    G, b, r, cnt, nrows = _accumulate(rows(), J)
    k = (num_train if num_train is not None else nrows) / nrows
    G, b, r, cnt = G * k, b * k, r * k, cnt * k
    beta = float(kl_weight)
    M = head.num_inducing
    prior = torch.zeros(M + 1, dtype=F64)
    prior[:M] = beta  # no prior on the constant
    for step in range(noise_steps + 1):
        sigma2 = (head._noise().to(F64)) ** 2
        A = G / sigma2[:, None, None] + torch.diag(prior)
        mu = torch.linalg.solve(A, b / sigma2[:, None])  # [J, M + 1]; constant unregularised
        # S^-1 = I + (1 / (beta J)) sum_j G_j / sigma_j^2 over the inducing block
        Sinv = torch.eye(M, dtype=F64) + (G[:, :M, :M] / sigma2[:, None, None]).sum(0) / (beta * J)
        L = _inv_factor(Sinv)
        if step < noise_steps:
            extra = torch.zeros(J, dtype=F64)
            s0 = head._outputscale().to(F64)
            for phi, y in batches:
                a = _gp_features(head, phi)
                m = _mask(_standardise(head, y)).to(F64)
                extra = extra + (m * (s0 - (a * a).sum(-1))[:, None]).sum(0)
            trGS = (torch.linalg.matmul(G[:, :M, :M], L) * L).sum((-1, -2))
            quad = torch.einsum("ei,eik,ek->e", mu, G, mu)
            resid = r - 2 * (b * mu).sum(-1) + quad + trGS + extra * k
            _set_noise(head, (resid / cnt).clamp_min(1e-12).sqrt())
    head.inducing_loc.copy_(mu[:, :M].to(head.inducing_loc.dtype))
    head.constant.copy_(mu[:, M].to(head.constant.dtype))
    c = constraints.get("lower_cholesky")
    head.scale_tril_raw.copy_(c.flatten(c.inverse(L, TRIL_FLOOR), (M, M))[None])
    return head


# ---------------------------------------------------------------------------- checks


def _bound_grads(head, phi, y, num_train, kl_weight):
    loss_fn = kleros.losses.ELBOLoss(head, head, num_train=num_train, kl_weight=kl_weight)
    head.zero_grad()
    loss = loss_fn(head(phi), y) * num_train
    loss.backward()
    return float(loss), {k: float(p.grad.abs().max()) for k, p in head.named_parameters()
                         if p.grad is not None}


def _check(name, head, phi, y, fit, posterior, **kw):
    fit(head, [(phi[:150], y[:150]), (phi[150:], y[150:])], **kw)
    loss, grads = _bound_grads(head, phi, y, len(phi), kw.get("kl_weight", 1.0))
    worst = max(v for k, v in grads.items() if k in posterior)
    print(f"{name:52s} bound {loss:12.6f}  max |grad| of posterior {worst:.1e}")
    assert worst < 1e-6, grads
    return head


def main() -> None:
    torch.manual_seed(0)
    N, D = 400, 5
    phi = torch.randn(N, D, dtype=F64)
    y = phi @ torch.randn(D, 3, dtype=F64) + torch.tensor([0.2, 1.0, 3.0]) * torch.randn(N, 3)
    y = y.to(F64)
    post = {"weight_loc", "bias_loc", "scale_tril_raw", "cov_log_scale"}
    for cov in ("dense", "diagonal"):
        for shared in (False, True):
            for beta in (1.0, 0.1):
                head = kleros.layers.VariationalRegressionNormal(
                    in_features=D, event_shape=3, covariance=cov, shared_covariance=shared,
                    target_loc=0.5, target_scale=2.0,
                ).double()
                _set_noise(head, torch.tensor([0.1, 0.5, 1.5], dtype=F64))
                _check(f"VLL {cov} shared={shared} kl_weight={beta}", head, phi, y, fit_vll,
                       post, kl_weight=beta)
    # masked targets
    ym = y.clone()
    ym[torch.rand(N, 3) < 0.3] = math.nan
    head = kleros.layers.VariationalRegressionNormal(in_features=D, event_shape=3).double()
    fit_vll(head, [(phi, ym)])
    mask = ~torch.isnan(ym)
    loss_fn = kleros.losses.ELBOLoss(head, head, num_train=N)
    head.zero_grad()
    (loss_fn(head(phi), ym, mask=mask) * N).backward()
    g = max(float(p.grad.abs().max()) for k, p in head.named_parameters() if k in post)
    print(f"{'VLL dense shared, 30 % masked':52s} max |grad| of posterior {g:.1e}")
    assert g < 1e-6
    # EM: the noise gradient vanishes too
    head = kleros.layers.VariationalRegressionNormal(in_features=D, event_shape=3,
                                                     shared_covariance=False).double()
    fit_vll(head, [(phi, y)], noise_steps=200)
    _, grads = _bound_grads(head, phi, y, N, 1.0)
    print(f"{'VLL per-output, EM 200 rounds: noise grad':52s} {grads['noise_rho']:.1e}")
    # sparse GP
    gpost = {"inducing_loc", "constant", "scale_tril_raw"}
    x = torch.rand(N, 2, dtype=F64) * 4 - 2
    yg = torch.stack([torch.sin(2 * x[:, 0]), x[:, 1] ** 2], -1) + 0.1 * torch.randn(N, 2)
    for kernel in ("rbf", "matern52"):
        for J in (1, 2):
            head = kleros.layers.SparseGPRegressionNormal(
                in_features=2, event_shape=J, num_inducing=20, kernel=kernel
            ).double()
            head.init_inducing_(x.float(), generator=torch.Generator().manual_seed(0))
            head.double()
            if J == 2:
                _set_noise(head, torch.tensor([0.1, 0.3], dtype=F64))
                _check(f"GP {kernel} J=2, distinct noise", head, x,
                       yg, fit_gp, gpost)
            else:
                _check(f"GP {kernel} J=1", head, x, yg[:, :1], fit_gp, gpost)


if __name__ == "__main__":
    main()
