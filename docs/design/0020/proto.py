"""Prototype of design 0020: EM-family fits of the remaining last-layer heads.

For fixed features, each function sets the posterior of a head to the optimum of the
bound that ``ELBOLoss(head, model, num_train, kl_weight)`` minimises, everything else
held fixed:

- ``fit_student_t``: ``VariationalRegressionStudentT``. For a fixed noise the bound in
  the weights is that of ``VariationalRegressionNormal`` (design 0016); with
  ``fit_noise`` the noise alternates with the closed-form update of the Gamma posterior
  of the precision (variational EM): ``sigma^2 = (R + 2 beta b0) / (n + 2 beta a0)``.
- ``fit_discriminative``: ``VariationalDiscriminativeClassificationCategorical``. The
  Jensen bound ``CE(m, y) + v / 2`` and the KL separate the means from the covariance.
  The covariance is closed form, ``Sigma^-1 = I + G / (beta E K)``; the means minimise a
  convex L2-penalised multinomial logistic loss, by majorize-minimize steps with
  Boehning's bound on the Hessian of the cross-entropy, ``B = (I - 1 1^T / K) / 2``:
  each step solves a quadratic exactly and never raises the bound (generalized EM).
- ``fit_sparse_gp_class``: ``SparseGPClassificationCategorical`` with
  ``expected_nll="jensen"``: the same on the basis ``a = L^-1 k(Z, phi)``, the constant
  without prior, ``S^-1 = I + G / (beta K)``.
- ``fit_generative_joint``: ``VariationalGenerativeClassificationCategorical``. Its
  bound is conditional, ``-log p(y | phi)``, and has no closed form; this fits the joint
  bound of ``log p(phi, y)`` instead (variational EM: ``q(mu_k)`` and the diagonal
  ``Sigma`` alternate in closed form), a different objective, measured only.
- ``eb_prior``: the M-step of empirical Bayes for ``prior_scale`` of a linear last layer,
  ``s^2 = E_q ||w||^2 / count``, alternated with a fit. Measured only.

Whitened coordinates, float64 statistics on the CPU, no inverse formed (design 0016, D4).
Run ``python proto.py`` for the checks: after each fit the gradient of the bound with
respect to every fitted parameter vanishes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch

import kleros
from kleros import _math
from kleros.layers.last_layer._base import TRIL_FLOOR
from kleros.layers.last_layer._fit import (
    CPU,
    F64,
    Statistics,
    inverse_factor,
    noise_std,
    standardised_batches,
    write_dense_factor,
)

NOISE_TOL, NOISE_ROUNDS = 1e-9, 200


# ---------------------------------------------------------------------------- Student-t


@torch.no_grad()
def fit_student_t(head, batches, *, fit_noise=False, rounds=NOISE_ROUNDS):
    """Fit ``VariationalRegressionStudentT``; ``num_train`` and ``kl_weight`` are the head's.

    Returns the number of noise rounds run.
    """
    batches = list(batches)
    D = head.in_features
    E = math.prod(head.event_shape)
    bias = head._layer_bias
    s = head._prior_scales(F64, CPU)
    n = D + int(bias)
    stats = Statistics(n, E)
    for phi, ys, observed in standardised_batches(head, batches):
        u = torch.cat([phi, torch.ones(len(phi), 1, dtype=F64)], -1) if bias else phi
        stats.add(u * s, ys, observed)
    G, b, r, count, _ = stats.scaled(head.num_train)
    beta = float(head.kl_weight)
    a0, b0 = head._a0, head._b0
    dense = head._layer_covariance == "dense"
    shared = head._layer_shared
    eye = torch.eye(n, dtype=F64)
    out = {}

    def solve(sigma2):
        A = G / (beta * sigma2)[:, None, None] + eye
        mu = torch.cholesky_solve((b / (beta * sigma2)[:, None])[..., None],
                                  torch.linalg.cholesky(A))[..., 0]
        diag_a = torch.diagonal(A, dim1=-2, dim2=-1)
        c = torch.ones(E, dtype=F64)
        if not shared:
            factor = inverse_factor(A) if dense else 1 / diag_a
        else:
            for _ in range(500 if E > 1 else 0):
                B = (c[:, None, None] * A).sum(0) / E
                if dense:
                    t = torch.diagonal(torch.cholesky_solve(A, torch.linalg.cholesky(B)),
                                       dim1=-2, dim2=-1).sum(-1)
                else:
                    t = (diag_a / torch.diagonal(B)).sum(-1)
                new = n / t
                new = new / torch.exp(torch.log(new).mean())
                done = float((torch.log(new) - torch.log(c)).abs().max()) < 1e-12
                c = new
                if done:
                    break
            B = (c[:, None, None] * A).sum(0) / E
            factor = (inverse_factor(B) if dense else 1 / torch.diagonal(B))[None]
        out.update(mu=mu, factor=factor, c=c)
        if dense:
            fj = factor.expand(E, n, n) * c.sqrt()[:, None, None]
            trace = ((G @ fj) * fj).sum((-1, -2))
        else:
            trace = (torch.diagonal(G, dim1=-2, dim2=-1) * factor.expand(E, n) * c[:, None]).sum(-1)
        quad = torch.einsum("ei,eik,ek->e", mu, G, mu)
        return r - 2 * (b * mu).sum(-1) + quad + trace

    done_rounds = 0
    for _ in range(rounds if fit_noise else 0):
        sigma = head._noise().detach().to(CPU).to(F64)
        resid = solve(sigma * sigma)
        # q(tau) = Gamma(alpha, alpha sigma^2) with alpha fixed: the optimal sigma^2 of
        # n/2 log sigma^2 + R/(2 sigma^2) + beta (a0 log sigma^2 + b0 / sigma^2).
        new = torch.sqrt((resid.clamp_min(0) + 2 * beta * b0) / (count + 2 * beta * a0))
        noise_std(head, new, torch.ones_like(count))
        done_rounds += 1
        moved = head._noise().detach().to(CPU).to(F64)
        if float(((moved - sigma).abs() / sigma).max()) < NOISE_TOL:
            break
    solve(head._noise().detach().to(CPU).to(F64) ** 2)
    mu, factor, c = out["mu"], out["factor"], out["c"]
    w = mu * s
    head.weight_loc.copy_(w[:, :D].to(head.weight_loc.dtype))
    if head.bias_loc is not None:
        head.bias_loc.copy_(w[:, D].to(head.bias_loc.dtype))
    if dense:
        write_dense_factor(head.scale_tril_raw, factor)
    else:
        head.scale_tril_raw.copy_(
            _math.inverse_softplus(factor.sqrt() - TRIL_FLOOR).to(head.scale_tril_raw.dtype))
    if head.cov_log_scale is not None:
        head.cov_log_scale.copy_(torch.log(c).to(head.cov_log_scale.dtype))
    return done_rounds


# ---------------------------------------------------------------------------- MM for the means


def _class_rows(batches, K, event):
    """Yield ``(features float64 [n, D], labels int64 [n, E], observed bool [n, E])``."""
    E = math.prod(event)
    for batch in batches:
        phi, y = batch[0], batch[1]
        mask = batch[2] if len(batch) == 3 else None
        lead = tuple(phi.shape[:-1])
        rows = math.prod(lead)
        yl = y.detach().to(CPU).reshape(rows, E).long()
        obs = torch.ones(rows, E, dtype=torch.bool) if mask is None else (
            mask.detach().to(CPU).reshape(rows, -1).expand(rows, E))
        obs = obs & (yl >= 0) & (yl < K)
        yield phi.detach().to(CPU).to(F64).reshape(rows, -1), yl.clamp(0, K - 1), obs


def _helmert(K):
    """Orthonormal ``Q [K, K]`` whose first column is ``1 / sqrt(K)``."""
    A = torch.eye(K, dtype=F64)
    A[:, 0] = 1.0
    Q, _ = torch.linalg.qr(A)
    if Q[0, 0] < 0:
        Q = -Q
    return Q


def mm_means(U, Y, O, V, prior, beta, k, *, max_iter=500, tol=1e-10, accel=False):
    """Minimise ``sum_n,e o_ne CE(V_e u_n, y_ne) * k + beta/2 sum ||sqrt(prior) * V||^2``.

    ``U [N, n]`` whitened rows, ``Y [N, E]`` labels, ``O [N, E]`` observed, ``V [E, K, n]``
    the start, ``prior [n]`` 1 for penalised columns and 0 for free ones (the constant of
    the GP head), ``k`` the scale ``num_train / rows``. Majorize-minimize with Boehning's
    bound: each step solves the quadratic surrogate exactly, so the objective never rises.
    ``accel``: a SQUAREM-style extrapolation, kept only if the objective falls.
    Returns ``V`` and the per-iteration objectives.
    """
    E, K, n = V.shape
    Q = _helmert(K)
    Pi = torch.diag(prior)
    history = []

    def objective_grad(V):
        logits = torch.einsum("nd,ekd->nek", U, V)
        logp = torch.log_softmax(logits, -1)
        ce = -(torch.gather(logp, -1, Y[..., None])[..., 0] * O).sum() * k
        p = logp.exp()
        p = p - torch.nn.functional.one_hot(Y, K).to(F64)
        g = torch.einsum("nek,nd->ekd", p * O[..., None], U) * k + beta * V * prior
        return float(ce + 0.5 * beta * (V * V * prior).sum()), g

    chols = []
    for e in range(E):
        Ge = (U * O[:, e : e + 1]).T @ U * k
        chols.append(torch.linalg.cholesky(0.5 * Ge + beta * Pi + 1e-300 * torch.eye(n, dtype=F64)))

    def step(V, g):
        new = torch.empty_like(V)
        for e in range(E):
            gq = Q.T @ g[e]  # [K, n] in the Helmert basis
            vq = Q.T @ V[e]
            dq = torch.empty_like(gq)
            # direction 1/sqrt(K): the cross-entropy is flat there; the penalty alone sets it
            dq[0] = -vq[0] * prior
            dq[1:] = -torch.cholesky_solve(gq[1:].T, chols[e]).T
            new[e] = V[e] + Q @ dq
        return new

    f, g = objective_grad(V)
    history.append(f)
    for _ in range(max_iter):
        V1 = step(V, g)
        if accel:
            f1, g1 = objective_grad(V1)
            V2 = step(V1, g1)
            r, v = V1 - V, V2 - 2 * V1 + V
            alpha = -math.sqrt(float((r * r).sum()) / max(float((v * v).sum()), 1e-300))
            alpha = min(alpha, -1.0)
            Vx = V - 2 * alpha * r + alpha * alpha * v
            fx, gx = objective_grad(Vx)
            f2, g2 = objective_grad(V2)
            V, f, g = (Vx, fx, gx) if fx < f2 else (V2, f2, g2)
        else:
            V = V1
            f, g = objective_grad(V)
        history.append(f)
        if abs(history[-2] - f) <= tol * max(1.0, abs(f)):
            break
    return V, history


def _write_factor(param, factor, dense):
    if dense:
        write_dense_factor(param, factor[None])
    else:
        param.copy_(_math.inverse_softplus(factor.sqrt() - TRIL_FLOOR)[None].to(param.dtype))


@torch.no_grad()
def fit_discriminative(head, batches, *, num_train=None, kl_weight=1.0, max_iter=500,
                       tol=1e-10, accel=False):
    """Fit ``VariationalDiscriminativeClassificationCategorical``. Returns the history."""
    K, D = head.num_categories, head.in_features
    E = math.prod(head.event_shape)
    s = torch.full((D + int(head._layer_bias),), head._layer_prior_scale, dtype=F64)
    if head._layer_bias:
        s[D] = head._layer_bias_prior_scale
    parts = list(_class_rows(batches, K, head.event_shape))
    U = torch.cat([p[0] for p in parts])
    if head._layer_bias:
        U = torch.cat([U, torch.ones(len(U), 1, dtype=F64)], -1)
    U = U * s
    Y = torch.cat([p[1] for p in parts])
    O = torch.cat([p[2] for p in parts]).to(F64)
    k = (num_train if num_train is not None else len(U)) / len(U)
    beta = float(kl_weight)
    n = U.shape[1]
    # covariance: Sigma^-1 = I + G / (beta E K), G = sum over observed elements of u u^T
    G = (U * O.sum(-1, keepdim=True)).T @ U * k
    A = torch.eye(n, dtype=F64) + G / (beta * E * K)
    dense = head._layer_covariance == "dense"
    factor = inverse_factor(A[None])[0] if dense else 1 / torch.diagonal(A)
    # means, warm-started at the head's
    W = head.weight_loc.detach().to(CPU).to(F64)  # [E, K, D]
    if head._layer_bias:
        W = torch.cat([W, head.bias_loc.detach().to(CPU).to(F64)[..., None]], -1)
    V = W / s
    V, hist = mm_means(U, Y, O, V, torch.ones(n, dtype=F64), beta, k, max_iter=max_iter,
                       tol=tol, accel=accel)
    W = V * s
    head.weight_loc.copy_(W[..., :D].to(head.weight_loc.dtype))
    if head._layer_bias:
        head.bias_loc.copy_(W[..., D].to(head.bias_loc.dtype))
    _write_factor(head.scale_tril_raw, factor, dense)
    return hist


@torch.no_grad()
def fit_sparse_gp_class(head, batches, *, num_train=None, kl_weight=1.0, max_iter=500,
                        tol=1e-10, accel=False):
    """Fit ``q(u)`` and ``constant`` of ``SparseGPClassificationCategorical`` (jensen)."""
    assert head._expected_nll == "jensen"
    K, M = head.num_categories, head.num_inducing
    parts = list(_class_rows(batches, K, ()))
    a = torch.cat([head._basis(p[0].to(head.inducing_points.device))[0].to(CPU).to(F64)
                   for p in parts])
    U = torch.cat([a, torch.ones(len(a), 1, dtype=F64)], -1)
    Y = torch.cat([p[1] for p in parts])
    O = torch.cat([p[2] for p in parts]).to(F64)
    k = (num_train if num_train is not None else len(U)) / len(U)
    beta = float(kl_weight)
    Ga = (a * O).T @ a * k
    factor = inverse_factor((torch.eye(M, dtype=F64) + Ga / (beta * K))[None])[0]
    V = torch.cat([head.inducing_loc.detach().to(CPU).to(F64),
                   head.constant.detach().to(CPU).to(F64)[:, None]], -1)[None]
    prior = torch.ones(M + 1, dtype=F64)
    prior[M] = 0.0
    V, hist = mm_means(U, Y, O, V, prior, beta, k, max_iter=max_iter, tol=tol, accel=accel)
    head.inducing_loc.copy_(V[0, :, :M].to(head.inducing_loc.dtype))
    head.constant.copy_(V[0, :, M].to(head.constant.dtype))
    write_dense_factor(head.scale_tril_raw, factor[None])
    return hist


# ---------------------------------------------------------------------------- generative


@torch.no_grad()
def fit_generative_joint(head, batches, *, num_train=None, kl_weight=1.0, rounds=200):
    """Fit the joint bound of ``log p(phi, y)``: q(mu_k) and the diagonal Sigma (EM)."""
    K, D = head.num_categories, head.in_features
    parts = list(_class_rows(batches, K, ()))
    X = torch.cat([p[0] for p in parts])
    Y = torch.cat([p[1] for p in parts])[:, 0]
    O = torch.cat([p[2] for p in parts])[:, 0]
    X, Y = X[O], Y[O]
    k = (num_train if num_train is not None else len(X)) / len(X)
    beta = float(kl_weight)
    s2 = head._layer_prior_scale ** 2
    onehot = torch.nn.functional.one_hot(Y, K).to(F64)
    nk = onehot.sum(0) * k  # [K]
    sx = onehot.T @ X * k  # [K, D]
    sxx = onehot.T @ (X * X) * k
    sig2 = torch.ones(D, dtype=F64)
    for _ in range(rounds):
        prec = nk[:, None] / (beta * sig2) + 1 / s2  # [K, D]
        S = 1 / prec
        m = S * sx / (beta * sig2)
        # Sigma_d = sum_k E_q sum_{n in k} (x - mu_k)^2 / N
        new = (sxx - 2 * m * sx + nk[:, None] * (m * m + S)).sum(0) / nk.sum()
        moved = float(((new - sig2).abs() / sig2).max())
        sig2 = new.clamp_min(1e-12)
        if moved < 1e-10:
            break
    floor = 1e-6  # _NOISE_FLOOR of the head
    head.class_loc.copy_(m.to(head.class_loc.dtype))
    rel = (S.sqrt() / head._layer_prior_scale - 1e-6).clamp_min(1e-12)
    head.class_scale_raw.copy_(_math.inverse_softplus(rel).to(head.class_scale_raw.dtype))
    head.noise_rho.copy_(_math.inverse_softplus((sig2.sqrt() - floor).clamp_min(1e-12))
                         .to(head.noise_rho.dtype))


# ---------------------------------------------------------------------------- empirical Bayes


def eb_prior(head, fit, batches, *, rounds=50, mackay=False, tol=1e-8, **kw):
    """Alternate ``fit`` with ``prior_scale = sqrt(E_q ||w||^2 / count)`` over the weights.

    ``mackay``: the update ``s^2 = ||m||^2 / gamma``, ``gamma = count - sum var / s^2``
    (MacKay's fixed point; the same stationary point, usually in fewer rounds).

    For the linear heads with a dense or diagonal factor (regression and discriminative);
    the bias keeps its own prior. Returns the history of the prior scale.
    """
    hist = [head._layer_prior_scale]
    for _ in range(rounds):
        fit(head, batches, **kw)
        with torch.no_grad():
            D = head.in_features
            s = head._layer_prior_scale
            W = head.weight_loc.detach().to(F64)
            rows = W.reshape(-1, D).shape[0]
            f = head._factor().detach().to(F64)
            if head._layer_covariance == "dense":
                var = torch.diagonal(f @ f.transpose(-1, -2), dim1=-2, dim2=-1)[..., :D]
            else:
                var = (f * f)[..., :D]
            if getattr(head, "cov_log_scale", None) is not None:
                c = torch.exp(head.cov_log_scale.detach().to(F64))
                var_rows = (c[:, None] * var).sum()  # one factor shared, scaled per output
            else:
                var_rows = var.sum() * (rows / var.shape[0])
            if mackay:
                gamma = rows * D - float(var_rows)
                new = math.sqrt(float((W * W).sum()) / max(gamma, 1e-12))
            else:
                total = float((W * W).sum() + s * s * var_rows)
                new = math.sqrt(total / (rows * D))
        head._layer_prior_scale = new
        hist.append(new)
        if abs(new - hist[-2]) / hist[-2] < tol:
            break
    return hist


# ---------------------------------------------------------------------------- checks


def _grads(head, phi, y, num_train, kl_weight, names):
    loss_fn = kleros.losses.ELBOLoss(head, head, num_train=num_train, kl_weight=kl_weight)
    head.zero_grad()
    loss = loss_fn(head(phi), y) * num_train
    loss.backward()
    return float(loss), max(float(p.grad.abs().max()) for k, p in head.named_parameters()
                            if k in names and p.grad is not None)


def main() -> None:
    torch.manual_seed(0)
    N, D = 400, 5
    phi = torch.randn(N, D, dtype=F64)
    # Student-t: the bound is stationary in the posterior and, with fit_noise, the noise
    y = (phi @ torch.randn(D, 2, dtype=F64) + torch.tensor([0.3, 1.0]) * torch.randn(N, 2)).to(F64)
    post = {"weight_loc", "bias_loc", "scale_tril_raw", "cov_log_scale"}
    for cov in ("dense", "diagonal"):
        for shared in (False, True):
            for beta in (1.0, 0.1):
                head = kleros.layers.VariationalRegressionStudentT(
                    in_features=D, num_train=N, kl_weight=beta, event_shape=2, covariance=cov,
                    shared_covariance=shared, target_loc=0.5, target_scale=2.0).double()
                rounds = fit_student_t(head, [(phi[:150], y[:150]), (phi[150:], y[150:])],
                                       fit_noise=True)
                _, g = _grads(head, phi, y, N, beta, post | {"noise_rho"})
                print(f"Student-t {cov:8s} shared={shared!s:5s} kl_weight={beta}: "
                      f"max |grad| {g:.1e} after {rounds} noise rounds")
                assert g < 1e-6
    # discriminative
    K = 4
    logits = phi @ torch.randn(D, K, dtype=F64) * 2
    yc = torch.distributions.Categorical(logits=logits).sample()
    for cov in ("dense", "diagonal"):
        for beta in (1.0, 0.1):
            for accel in (False, True):
                head = kleros.layers.VariationalDiscriminativeClassificationCategorical(
                    in_features=D, num_categories=K, covariance=cov).double()
                hist = fit_discriminative(head, [(phi, yc)], kl_weight=beta, accel=accel,
                                          max_iter=5000, tol=1e-15)
                mono = all(b <= a + 1e-9 * abs(a) for a, b in zip(hist, hist[1:], strict=False))
                _, g = _grads(head, phi, yc, N, beta, {"weight_loc", "bias_loc", "scale_tril_raw"})
                print(f"discriminative {cov:8s} kl_weight={beta} accel={accel!s:5s}: max |grad| "
                      f"{g:.1e}, {len(hist) - 1} steps, monotone {mono}")
                assert g < 1e-5
    # event_shape and masks
    y2 = torch.stack([yc, (yc + 1) % K], -1)
    m2 = torch.rand(N, 2) > 0.3
    head = kleros.layers.VariationalDiscriminativeClassificationCategorical(
        in_features=D, num_categories=K, event_shape=2).double()
    fit_discriminative(head, [(phi, y2, m2)], max_iter=5000, tol=1e-15)
    loss_fn = kleros.losses.ELBOLoss(head, head, num_train=N)
    head.zero_grad()
    (loss_fn(head(phi), y2, mask=m2) * N).backward()
    g = max(float(p.grad.abs().max()) for p in head.parameters() if p.grad is not None)
    print(f"discriminative event_shape=2, 30 % masked: max |grad| {g:.1e}")
    assert g < 1e-5
    # sparse GP classification
    x = torch.rand(N, 2, dtype=F64) * 4 - 2
    yg = (torch.atan2(x[:, 1], x[:, 0]) / (2 * math.pi) * 3 + 1.5).long().clamp(0, 2)
    for kernel in ("rbf", "matern52"):
        head = kleros.layers.SparseGPClassificationCategorical(
            in_features=2, num_categories=3, num_inducing=20, kernel=kernel)
        head.init_inducing_(x.float(), generator=torch.Generator().manual_seed(0))
        head.double()
        hist = fit_sparse_gp_class(head, [(x, yg)], max_iter=5000, tol=1e-15, accel=True)
        _, g = _grads(head, x, yg, N, 1.0, {"inducing_loc", "constant", "scale_tril_raw"})
        print(f"sparse GP classification {kernel}: max |grad| {g:.1e}, {len(hist) - 1} steps")
        assert g < 1e-5


if __name__ == "__main__":
    main()
