"""Prototype of design 0006: sparse GP last layers, soft spectral norm, backbones, metrics.

Not library code. Pure torch; kleros is used only for the baselines.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- spectral norm
class SoftSpectralNorm(nn.Module):
    """Parametrization W / max(1, sigma / coeff), sigma by power iteration (training only)."""

    def __init__(self, weight: torch.Tensor, coeff: float, n_power_iterations: int = 1):
        super().__init__()
        self.coeff = coeff
        self.n = n_power_iterations
        out_f = weight.shape[0]
        w = weight.reshape(out_f, -1)
        u = F.normalize(torch.randn(out_f, dtype=w.dtype), dim=0)
        v = F.normalize(torch.randn(w.shape[1], dtype=w.dtype), dim=0)
        self.register_buffer("u", u)
        self.register_buffer("v", v)

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        w = weight.reshape(weight.shape[0], -1)
        if self.training:
            with torch.no_grad():
                for _ in range(self.n):
                    self.v.copy_(F.normalize(w.t() @ self.u, dim=0))
                    self.u.copy_(F.normalize(w @ self.v, dim=0))
        sigma = self.u @ w @ self.v
        factor = torch.clamp(sigma / self.coeff, min=1.0)
        return weight / factor


def soft_spectral_norm(layer: nn.Linear, coeff: float) -> nn.Linear:
    torch.nn.utils.parametrize.register_parametrization(
        layer, "weight", SoftSpectralNorm(layer.weight.detach(), coeff)
    )
    return layer


class FCResNet(nn.Module):
    """DUE's FC-ResNet: Linear in, then x + act(W x) blocks; optional soft spectral norm."""

    def __init__(self, input_dim, features=128, depth=4, sn=True, coeff=0.95, act=F.relu):
        super().__init__()
        self.first = nn.Linear(input_dim, features)
        self.blocks = nn.ModuleList(nn.Linear(features, features) for _ in range(depth))
        if sn:
            soft_spectral_norm(self.first, coeff)
            for b in self.blocks:
                soft_spectral_norm(b, coeff)
        self.act = act
        self.out_features = features

    def forward(self, x):
        x = self.first(x)
        for b in self.blocks:
            x = x + self.act(b(x))
        return x


# --------------------------------------------------------------------------- sparse GP head
def _softplus_inv(x: float) -> float:
    return math.log(math.expm1(x))


class SparseGP(nn.Module):
    """Whitened sparse variational GP last layer (design 0006, section 3).

    J latent functions (outputs or classes). shared=True: one kernel and one S for all J
    (design); shared=False: kernel, S per J (DUE). Means m_j and constants c_j per J.
    """

    def __init__(self, in_features, num_latent, num_inducing, shared=True, jitter=1e-6):
        super().__init__()
        D, J, M = in_features, num_latent, num_inducing
        self.J, self.M, self.shared, self.jitter = J, M, shared, jitter
        nk = 1 if shared else J
        self.Z = nn.Parameter(torch.randn(M, D))
        self.raw_ls = nn.Parameter(torch.full((nk,), _softplus_inv(1.0)))
        self.raw_os = nn.Parameter(torch.full((nk,), _softplus_inv(1.0)))  # sigma0^2
        self.m = nn.Parameter(torch.zeros(J, M))
        self.c = nn.Parameter(torch.zeros(J))
        self.raw_LS = nn.Parameter(torch.zeros(nk, M, M))
        self.raw_LS_diag = nn.Parameter(torch.full((nk, M), _softplus_inv(1.0)))

    # -- parameters
    def lengthscale(self):
        return F.softplus(self.raw_ls) + 1e-6

    def outputscale(self):
        return F.softplus(self.raw_os) + 1e-6

    def L_S(self):
        return torch.tril(self.raw_LS, -1) + torch.diag_embed(F.softplus(self.raw_LS_diag) + 1e-6)

    @torch.no_grad()
    def init_inducing_(self, features, generator=None):
        n = features.shape[0]
        idx = torch.randperm(n, generator=generator)[: self.M]
        self.Z.copy_(features[idx])
        sub = features[torch.randperm(n, generator=generator)[:1000]].double()
        ls = torch.pdist(sub).mean().item()
        self.raw_ls.fill_(_softplus_inv(ls))

    @torch.no_grad()
    def init_inducing_kmeans_(self, features, seed=0, iters=50):
        """Baseline only (DUE): Lloyd's k-means from k-means++-free random start."""
        g = torch.Generator().manual_seed(seed)
        n = features.shape[0]
        x = features.double()
        C = x[torch.randperm(n, generator=g)[: self.M]].clone()
        for _ in range(iters):
            d = torch.cdist(x, C)
            a = d.argmin(1)
            for k in range(self.M):
                sel = a == k
                if sel.any():
                    C[k] = x[sel].mean(0)
        self.Z.copy_(C.to(self.Z.dtype))
        sub = x[torch.randperm(n, generator=g)[:1000]]
        self.raw_ls.fill_(_softplus_inv(torch.pdist(sub).mean().item()))

    # -- core
    def _kernel(self, a, b, ls, os):
        # a [..., P, D], b [..., Q, D]; direct differences (design D4)
        d2 = ((a.unsqueeze(-2) - b.unsqueeze(-3)) ** 2).sum(-1)
        return os[..., None, None] * torch.exp(-0.5 * d2 / ls[..., None, None] ** 2)

    def _Linv(self, dtype=torch.float64):
        ls, os = self.lengthscale().to(dtype), self.outputscale().to(dtype)
        Z = self.Z.to(dtype)
        nk = ls.shape[0]
        Kzz = self._kernel(Z.expand(nk, -1, -1), Z.expand(nk, -1, -1), ls, os)
        eye = torch.eye(self.M, dtype=dtype)
        Kzz = Kzz + self.jitter * os[:, None, None] * eye
        L = torch.linalg.cholesky(Kzz)
        return torch.linalg.solve_triangular(L, eye.expand(nk, -1, -1), upper=False)

    def forward(self, phi, chol_dtype=torch.float64):
        """Return mean [B, J], latent variance [B, J] (equal across J when shared), sigma0^2 [J]."""
        dt = torch.promote_types(phi.dtype, torch.float32)
        phi = phi.to(dt)
        ls, os = self.lengthscale().to(dt), self.outputscale().to(dt)
        Linv = self._Linv(chol_dtype).to(dt)  # [nk, M, M]
        Kxz = self._kernel(phi.unsqueeze(0), self.Z.to(dt).unsqueeze(0), ls, os)  # [nk, B, M]
        a = Kxz @ Linv.transpose(-1, -2)  # rows a_i = Linv k_zi  -> [nk, B, M]
        LS = self.L_S().to(dt)
        if self.shared:
            mean = self.c.to(dt) + a[0] @ self.m.to(dt).t()  # [B, J]
            var = os[0] - (a[0] ** 2).sum(-1) + ((a[0] @ LS[0]) ** 2).sum(-1)
            var = var.clamp_min(0).unsqueeze(-1).expand(-1, self.J)
            s0 = os.expand(self.J)
        else:
            mean = self.c.to(dt) + torch.einsum("jbm,jm->bj", a, self.m.to(dt))
            var = os[:, None] - (a**2).sum(-1) + ((a @ LS) ** 2).sum(-1)  # [J, B]
            var = var.clamp_min(0).t()
            s0 = os
        return mean, var, s0

    @torch.no_grad()
    def nystrom_score(self, phi):
        """1 - ||a||^2 / sigma0^2: distance to the inducing points only (no S), mean over groups."""
        dt = torch.promote_types(phi.dtype, torch.float32)
        phi = phi.to(dt)
        ls, os = self.lengthscale().to(dt), self.outputscale().to(dt)
        Linv = self._Linv().to(dt)
        Kxz = self._kernel(phi.unsqueeze(0), self.Z.to(dt).unsqueeze(0), ls, os)
        a = Kxz @ Linv.transpose(-1, -2)
        return (1 - (a**2).sum(-1) / os[:, None]).clamp(0, 1).mean(0)

    def kl(self):
        LS = self.L_S().double()
        diag = torch.diagonal(LS, dim1=-2, dim2=-1)
        # 1/2 (tr S - M - log|S|) per kernel group, centred: sum phi(d^2) + offdiag^2
        d2 = diag**2
        phi = d2 - 1 - torch.log(d2)
        off = (torch.tril(LS, -1) ** 2).sum((-1, -2))
        s_term = 0.5 * (phi.sum(-1) + off)  # [nk]
        reps = self.J if self.shared else 1
        return (reps * s_term.sum() + 0.5 * (self.m.double() ** 2).sum()).to(self.m.dtype)


# --------------------------------------------------------------------------- losses / predictions
def gp_regression_nll(mean, var, y, noise):
    # standardised units; exact expected log likelihood
    return (
        0.5 * math.log(2 * math.pi)
        + torch.log(noise)
        + 0.5 * ((y - mean) / noise) ** 2
        + 0.5 * var / noise**2
    ).sum(-1)


def gp_cls_jensen_nll(mean, var, y):
    # E log softmax >= mu_y - logsumexp(mu + var/2)
    return torch.logsumexp(mean + 0.5 * var, -1) - mean.gather(-1, y[:, None]).squeeze(-1)


def gp_cls_delta_nll(mean, var, y):
    # second-order (delta-method) approximation of -E log softmax(f)_y, deterministic
    p = torch.softmax(mean, -1)
    return F.cross_entropy(mean, y, reduction="none") + 0.5 * (var * p * (1 - p)).sum(-1)


def gp_cls_mc_nll(mean, var, y, S=10):
    eps = torch.randn(S, *mean.shape, dtype=mean.dtype)
    f = mean + var.sqrt() * eps
    return -(torch.log_softmax(f, -1).gather(-1, y[None, :, None].expand(S, -1, 1))).mean(0).squeeze(-1)


def meanfield_logits(mean, var):
    K = mean.shape[-1]
    lam = math.pi / 8 * K / (K - 1)
    return mean / torch.sqrt(1 + lam * var)


def mc_probs(mean, var, S=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    eps = torch.randn(S, *mean.shape, generator=g, dtype=mean.dtype)
    return torch.softmax(mean + var.sqrt() * eps, -1).mean(0)


def entropy_from_logits(z):
    return -(torch.softmax(z, -1) * torch.log_softmax(z, -1)).sum(-1)


def entropy_from_probs(p):
    return -(p * torch.log(p.clamp_min(1e-30))).sum(-1)


# --------------------------------------------------------------------------- metrics
def auroc(score_in, score_out):
    """P(score_out > score_in) + 1/2 P(tie): higher score = more OOD."""
    a = np.asarray(score_in, dtype=np.float64).ravel()
    b = np.asarray(score_out, dtype=np.float64).ravel()
    allv = np.concatenate([a, b])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sv = allv[order]
    i = 0
    n = len(allv)
    while i < n:
        j = i
        while j + 1 < n and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    rb = ranks[len(a) :].sum()
    return (rb - len(b) * (len(b) + 1) / 2) / (len(a) * len(b))


def ece(probs, y, bins=15):
    conf, pred = probs.max(-1)
    acc = (pred == y).double()
    e = torch.zeros((), dtype=torch.float64)
    edges = torch.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any():
            e += s.double().mean() * (conf[s].double().mean() - acc[s].mean()).abs()
    return e.item()
