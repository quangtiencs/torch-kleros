"""Design 0032 prototype: a histogram head with quantile borders and unbounded tails.

The head of design 0017 predicts the probabilities of K bins of equal width over a fixed
range ``[low, high]``; its log density is ``-inf`` outside the range, and training clamps
the targets there. This prototype measures two extensions, separately and together:

borders   ``uniform``: K equal bins over the range of the training targets widened by
          5 % on each side (the current ``bounds="auto"``), or over their 0.5 % and
          99.5 % quantiles (``robust``); ``quantile``: the edges are the ``j / K``
          quantiles of the training targets, so that every bin holds the same share of
          them and the bins are narrow where the targets are dense.
tails     ``none``: bounded, as today. Otherwise the outer two bins become tails, as in
          TabPFN's ``FullSupportBarDistribution``: the mass ``pi_0`` of the first bin is
          spread below ``b_1`` and the mass ``pi_{K-1}`` of the last above ``b_{K-1}``,
          with a fixed shape: ``halfnormal`` or ``exponential`` (scale fitted to the
          training targets beyond the edge by maximum likelihood), ``gpd`` (generalised
          Pareto, scale and shape fitted the same way, the shape clamped to
          ``[0, 0.75]``), or ``tabpfn`` (half-normal with half its mass within the
          width of the outer bin, TabPFN's rule). The shape is not learned: only the
          tail mass depends on the input, so the gradient of the loss in the logits stays
          that of a cross-entropy.

Training targets: ``nll`` (the bin of y: the likelihood up to a constant) or ``gauss``
(HL-Gauss at 0.75 bin widths, in bin units, so that the smoothing follows the local width
of the quantile bins; with tails, the masses beyond the inner edges go to the tails).

Tasks (1-d input x in [-2, 2]; 4000 training, 2000 validation, 10 000 test rows): the six
of design 0017, and three with heavier tails:

t2        sin(3x) + 0.3 t_2 (infinite variance)
lognormal sin(3x) + 0.5 exp(0.75 eps): a heavy right tail
pareto    sin(3x) + 0.3 (|eps| + 0.2) Lomax(xi = 0.4): a right tail whose scale grows
          with the input noise

Usage, from the repository root::

    .venv/bin/python docs/design/0032/bar.py check
    .venv/bin/python docs/design/0032/bar.py run --jobs 8
    .venv/bin/python docs/design/0032/bar.py report
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
import multiprocessing as mp
import statistics
import time
import warnings
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn

import kleros

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "bar.csv"
TASKS = (
    "hetero", "heavy", "bimodal", "skewed", "outliers", "sharp", "t2", "lognormal", "pareto",
)  # fmt: skip
CONFIGS = (
    "normal", "mixture", "spline",
    "uniform_none_gauss", "robust_none_gauss",
    "uniform_tabpfn_gauss",
    "quantile_none_gauss",
    "quantile_halfnormal_gauss", "quantile_halfnormal_nll",
    "quantile_exponential_gauss",
    "quantile_gpd_gauss", "quantile_gpd_nll",
)  # fmt: skip
SEEDS = (0, 1, 2, 3, 4)
K = 64
STEPS, BATCH, LR, EVERY = 10_000, 256, 1e-3, 250
N_TRAIN, N_VAL, N_TEST = 4000, 2000, 10_000
SMOOTH = 0.75
XI_MAX = 0.75
Z75 = 0.6744897501960817  # Phi^{-1}(0.75): half of a half-normal lies below Z75 sigma
FIELDS = (
    "task", "config", "seed", "step", "nll_all", "nll_inside", "crps", "coverage90",
    "coverage98", "below01", "above99", "mean_error", "outside", "xi_left", "xi_right",
    "seconds",
)  # fmt: skip


# ---------------------------------------------------------------- data


def data(task: str, n: int, g: torch.Generator, train: bool) -> tuple[torch.Tensor, ...]:
    """Return x [n, 1], y [n], and the true conditional mean [n] (NaN if infinite)."""
    x = torch.rand(n, 1, generator=g) * 4 - 2
    f = torch.sin(3 * x[:, 0])
    eps = torch.randn(n, generator=g)
    if task == "hetero":
        return x, f + (0.1 + 0.2 * x[:, 0].abs()) * eps, f
    if task == "heavy":
        chi2 = torch.distributions.Chi2(3.0).sample((n,))
        return x, f + 0.3 * eps / torch.sqrt(chi2 / 3), f
    if task == "t2":
        chi2 = torch.distributions.Chi2(2.0).sample((n,))
        return x, f + 0.3 * eps / torch.sqrt(chi2 / 2), f
    if task == "lognormal":
        return x, f + 0.5 * torch.exp(0.75 * eps), f + 0.5 * math.exp(0.75**2 / 2)
    if task == "pareto":
        xi = 0.4
        u = torch.rand(n, generator=g)
        lomax = ((1 - u) ** -xi - 1) / xi
        scale = 0.3 * (x[:, 0].abs() + 0.2)
        return x, f + scale * lomax, f + scale / (1 - xi)
    if task == "bimodal":
        sign = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)
        return x, sign * (1 + 0.5 * f) + 0.15 * eps, torch.zeros(n)
    if task == "skewed":
        gamma = torch.distributions.Gamma(2.0, 1.0).sample((n,))
        return x, f + gamma / 4 - 0.5, f
    if task == "outliers":
        y = f + 0.1 * eps
        if train:
            bad = torch.rand(n, generator=g) < 0.05
            y = torch.where(bad, torch.rand(n, generator=g) * 12 - 6, y)
        return x, y, f
    return x, f + 0.01 * eps, f  # sharp


# ---------------------------------------------------------------- tails

# A tail is a distribution of the distance d >= 0 beyond the inner edge of an outer bin:
# kind 0 half-normal (scale s), kind 1 generalised Pareto (scale s, shape xi >= 0; xi = 0
# is the exponential). Functions take tensors s, xi that broadcast with d.


def _gpd_log1p(d, s, xi):
    """``log(1 + xi d / s) / xi``, continuous at xi = 0 (where it is d / s)."""
    z = d / s
    small = xi < 1e-6
    safe = torch.where(small, torch.ones_like(xi), xi)
    return torch.where(small, z, torch.log1p(safe * z) / safe)


def tail_log_pdf(kind, d, s, xi):
    """Log density of the distance."""
    if kind == 0:
        z = d / s
        return math.log(2) - 0.5 * math.log(2 * math.pi) - torch.log(s) - 0.5 * z * z
    return -torch.log(s) - (1 + xi) * _gpd_log1p(d, s, xi)


def tail_sf(kind, d, s, xi):
    """Survival function ``P(D > d)``."""
    if kind == 0:
        return 2 * torch.special.ndtr(-d / s)
    return torch.exp(-_gpd_log1p(d, s, xi))


def tail_isf(kind, r, s, xi):
    """Return the distance whose survival is ``r`` in (0, 1]."""
    if kind == 0:
        return -s * torch.special.ndtri(r / 2)
    small = xi < 1e-6
    safe = torch.where(small, torch.ones_like(xi), xi)
    return torch.where(small, -s * torch.log(r), s * torch.expm1(-safe * torch.log(r)) / safe)


def tail_mean(kind, s, xi):
    """``E[D]``."""
    if kind == 0:
        return s * math.sqrt(2 / math.pi)
    return s / (1 - xi)


def tail_min_mean(kind, x, s, xi):
    """``E[min(D, x)]``, the integral of the survival function over [0, x]."""
    if kind == 0:
        z = x / s
        phi0 = 1 / math.sqrt(2 * math.pi)
        phi = phi0 * torch.exp(-0.5 * z * z)
        return 2 * x * torch.special.ndtr(-z) + 2 * s * (phi0 - phi)
    # (s / (1 - xi)) (1 - S(x)^(1 - xi)), with S^(1 - xi) = exp(-(1 - xi) L)
    return s / (1 - xi) * -torch.expm1(-(1 - xi) * _gpd_log1p(x, s, xi))


def tail_sf2(kind, s, xi):
    """``integral of S(d)^2 over [0, inf)``, ``E[min(D, D')]``."""
    if kind == 0:
        return s * 2 * (2 - math.sqrt(2)) / math.sqrt(2 * math.pi)  # checked in check()
    return s / (2 - xi)


def fit_tail(kind_name: str, d: torch.Tensor, outer_width: float) -> tuple[float, float]:
    """Fit (scale, xi) of a tail to the distances ``d > 0`` of the training targets."""
    d = d.double()
    if kind_name == "tabpfn" or d.numel() < 5:
        return outer_width / Z75, 0.0
    if kind_name == "halfnormal":
        return float(d.pow(2).mean().sqrt()), 0.0
    if kind_name == "exponential":
        return float(d.mean()), 0.0
    from scipy import stats

    xi, _, s = stats.genpareto.fit(d.numpy(), floc=0)
    if xi < 0:
        return float(d.mean()), 0.0
    if xi > XI_MAX:  # refit the scale at the clamped shape
        xi = XI_MAX
        s = float(stats.genpareto.fit(d.numpy(), f0=xi, floc=0)[2])
    return float(s), float(xi)


# ---------------------------------------------------------------- the bar distribution


class Bar:
    """Bins with edges ``b_0 < ... < b_K``, optionally the outer two replaced by tails."""

    def __init__(self, edges: torch.Tensor, tails: str, y_train: torch.Tensor) -> None:
        self.edges = edges.double()
        self.tails = tails
        self.kind = 0 if tails in ("halfnormal", "tabpfn") else 1
        if tails != "none":
            b1, bk1 = float(self.edges[1]), float(self.edges[-2])
            w0 = float(self.edges[1] - self.edges[0])
            wk = float(self.edges[-1] - self.edges[-2])
            yl, yr = b1 - y_train[y_train < b1], y_train[y_train > bk1] - bk1
            self.left = fit_tail(tails, yl, w0)
            self.right = fit_tail(tails, yr, wk)

    def _t(self, like, which):
        s, xi = self.left if which == "left" else self.right
        return like.new_tensor(s), like.new_tensor(xi)

    def width(self, like):
        """Return the bin widths."""
        e = self.edges.to(like)
        return e[1:] - e[:-1]

    def position(self, y):
        """Bin index (int64) and bin units ``u``: piecewise linear, linear outside."""
        e = self.edges.to(y)
        j = torch.bucketize(y, e[1:-1], right=True)
        return j, j.to(y.dtype) + (y - e[j]) / (e[j + 1] - e[j])

    def log_prob(self, logits, y):
        """Return the exact log density."""
        lsm = torch.log_softmax(logits, -1)
        e = self.edges.to(y)
        j, _ = self.position(y)
        lp = lsm.gather(-1, j[:, None])[:, 0] - self.width(y)[j].log()
        if self.tails == "none":
            inside = (y >= e[0]) & (y <= e[-1])
            return torch.where(inside, lp, torch.full_like(lp, -math.inf))
        sl, xl = self._t(y, "left")
        sr, xr = self._t(y, "right")
        dl, dr = (e[1] - y).clamp_min(0), (y - e[-2]).clamp_min(0)
        left = lsm[:, 0] + tail_log_pdf(self.kind, dl, sl, xl)
        right = lsm[:, -1] + tail_log_pdf(self.kind, dr, sr, xr)
        return torch.where(y < e[1], left, torch.where(y > e[-2], right, lp))

    def target(self, kind, y):
        """Training target over the bins [B, K]."""
        k = self.edges.numel() - 1
        if self.tails == "none":
            e = self.edges.to(y)
            y = y.clamp(e[0], e[-1])
        j, u = self.position(y)
        if kind == "nll":
            return torch.nn.functional.one_hot(j.clamp(0, k - 1), k).to(y.dtype)
        grid = torch.arange(k + 1, dtype=y.dtype)
        c = torch.special.ndtr((grid[None, :] - u[:, None]) / SMOOTH)
        if self.tails != "none":  # the tails take everything beyond the inner edges
            c[:, 0], c[:, -1] = 0.0, 1.0
        mass = c[:, 1:] - c[:, :-1]
        return mass / mass.sum(-1, keepdim=True)

    def cdf(self, logits, y):
        """Exact cdf: linear within a bin, the tail survival beyond the inner edges."""
        p = torch.softmax(logits, -1)
        c = self.cdf_edges(logits)
        e = self.edges.to(y)
        j, u = self.position(y)
        j = j.clamp(0, logits.shape[-1] - 1)
        f = c.gather(-1, j[:, None])[:, 0] + p.gather(-1, j[:, None])[:, 0] * (u - j).clamp(0, 1)
        if self.tails == "none":
            return torch.where(y < e[0], 0.0, torch.where(y > e[-1], 1.0, f))
        sl, xl = self._t(y, "left")
        sr, xr = self._t(y, "right")
        left = p[:, 0] * tail_sf(self.kind, (e[1] - y).clamp_min(0), sl, xl)
        right = 1 - p[:, -1] * tail_sf(self.kind, (y - e[-2]).clamp_min(0), sr, xr)
        return torch.where(y < e[1], left, torch.where(y > e[-2], right, f))

    def cdf_edges(self, logits):
        """Return the cdf at the K + 1 edges."""
        p = torch.softmax(logits, -1)
        return torch.cat([torch.zeros_like(p[:, :1]), p.cumsum(-1).clamp(max=1.0)], -1)

    def quantiles(self, logits, qs):
        """Return the quantiles at the levels ``qs``: the inverse of the exact cdf."""
        p = torch.softmax(logits, -1)
        c = self.cdf_edges(logits)
        e = self.edges.to(logits)
        out = []
        for q in qs:
            k = (c[:, 1:] < q).sum(-1).clamp(max=logits.shape[-1] - 1)
            lo, hi = c.gather(-1, k[:, None])[:, 0], c.gather(-1, (k + 1)[:, None])[:, 0]
            frac = ((q - lo) / (hi - lo).clamp_min(1e-12)).clamp(0, 1)
            inner = e[k] + frac * (e[k + 1] - e[k])
            if self.tails != "none":
                sl, xl = self._t(logits, "left")
                sr, xr = self._t(logits, "right")
                rl = (q / p[:, 0]).clamp(1e-30, 1)
                rr = ((1 - q) / p[:, -1]).clamp(1e-30, 1)
                left = e[1] - tail_isf(self.kind, rl, sl, xl)
                right = e[-2] + tail_isf(self.kind, rr, sr, xr)
                inner = torch.where(q < p[:, 0], left, inner)
                inner = torch.where(1 - q < p[:, -1], right, inner)
            out.append(inner)
        return torch.stack(out, -1)

    def mean(self, logits):
        """Return the mean; the tails add their own mean beyond the inner edges."""
        p = torch.softmax(logits, -1)
        e = self.edges.to(logits)
        centres = (e[1:] + e[:-1]) / 2
        if self.tails == "none":
            return p @ centres
        sl, xl = self._t(logits, "left")
        sr, xr = self._t(logits, "right")
        centres = centres.clone()
        centres[0] = e[1] - tail_mean(self.kind, sl, xl)
        centres[-1] = e[-2] + tail_mean(self.kind, sr, xr)
        return p @ centres

    def crps(self, logits, y):
        """Return the CRPS in closed form: bins by quadratics, tails by E[min(D, d)]."""
        p = torch.softmax(logits, -1)
        c = self.cdf_edges(logits)
        e = self.edges.to(y)
        lo, hi = (0, None) if self.tails == "none" else (1, -1)
        a, b = e[:-1][lo:hi], e[1:][lo:hi]
        fa, fb = c[:, :-1][:, lo:hi], c[:, 1:][:, lo:hi]
        yb = y[:, None]
        split = yb.clamp(min=a, max=b)
        fs = fa + (fb - fa) * ((split - a) / (b - a))

        def seg(t0, t1, f0, f1, h):
            u, v = f0 - h, f1 - h
            return (t1 - t0) * (u * u + u * v + v * v) / 3

        inner = (seg(a, split, fa, fs, 0.0) + seg(split, b, fs, fb, 1.0)).sum(-1)
        if self.tails == "none":
            return inner + (e[0] - y).clamp_min(0) + (y - e[-1]).clamp_min(0)
        sl, xl = self._t(y, "left")
        sr, xr = self._t(y, "right")
        p0, pk = p[:, 0], p[:, -1]
        dl, dr = (e[1] - y).clamp_min(0), (y - e[-2]).clamp_min(0)
        left = p0 * p0 * tail_sf2(self.kind, sl, xl) + dl
        left = left - 2 * p0 * tail_min_mean(self.kind, dl, sl, xl)
        right = pk * pk * tail_sf2(self.kind, sr, xr) + dr
        right = right - 2 * pk * tail_min_mean(self.kind, dr, sr, xr)
        return inner + left + right


def make_bar(config: str, y: torch.Tensor) -> tuple[Bar, str]:
    """Return the bar distribution of a configuration and its training target."""
    borders, tails, target = config.split("_")
    y64 = y.double()
    if borders == "uniform":
        low, high = float(y64.min()), float(y64.max())
        pad = 0.05 * (high - low)
        edges = torch.linspace(low - pad, high + pad, K + 1, dtype=torch.float64)
    elif borders == "robust":
        lo, hi = torch.quantile(y64, torch.tensor([0.005, 0.995], dtype=torch.float64))
        edges = torch.linspace(float(lo), float(hi), K + 1, dtype=torch.float64)
    else:
        edges = torch.quantile(y64, torch.linspace(0, 1, K + 1, dtype=torch.float64))
        if tails == "none":
            pad = 0.05 * float(edges[-1] - edges[0])
            edges[0], edges[-1] = edges[0] - pad, edges[-1] + pad
    return Bar(edges, tails, y64), target


# ---------------------------------------------------------------- one run


class Model:
    """A 3 x 128 SiLU MLP and the head of one configuration, with its metrics."""

    def __init__(self, config: str, y_train: torch.Tensor) -> None:
        self.config = config
        self.bar = None
        if config in ("normal", "mixture", "spline"):
            self.head = {
                "normal": lambda: kleros.layers.IndependentNormal(),
                "mixture": lambda: kleros.layers.IndependentMixtureNormal(num_components=5),
                "spline": lambda: kleros.layers.IndependentSplineQuantile(),
            }[config]().estimate_target_stats_(y_train)
            out = self.head.input_size
            loss = kleros.losses.CRPSLoss if config == "spline" else kleros.losses.NLLLoss
            self.loss_fn = loss(self.head)
        else:
            self.bar, self.target = make_bar(config, y_train)
            out = K
        w = 128
        self.net = nn.Sequential(
            nn.Linear(1, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(),
            nn.Linear(w, w), nn.SiLU(), nn.Linear(w, out),
        )  # fmt: skip

    def loss(self, x, y) -> torch.Tensor:
        """Return the training loss of a batch."""
        raw = self.net(x)
        if self.bar is not None:
            target = self.bar.target(self.target, y)
            return -(target * torch.log_softmax(raw, -1)).sum(-1).mean()
        return self.loss_fn(self.head(raw), y)

    @torch.no_grad()
    def metrics(self, x, y, mean, inside) -> dict[str, float]:
        """Return the test metrics."""
        raw = self.net(x)
        levels = [0.01, 0.05, 0.95, 0.99]
        if self.bar is not None:
            raw64, y64 = raw.double(), y.double()
            lp = self.bar.log_prob(raw64, y64)
            crps = self.bar.crps(raw64, y64)
            q = self.bar.quantiles(raw64, levels)
            m = self.bar.mean(raw64)
        else:
            p = self.head(raw)
            lp = self.head.log_prob(p, y)
            crps = self.head.crps(p, y)
            q = self.head.quantiles(p, levels)
            m = self.head.mean(p)
        ok = torch.isfinite(mean)
        return {
            "nll_all": float(-lp.mean()),
            "nll_inside": float(-lp[inside].mean()),
            "crps": float(crps.mean()),
            "coverage90": float(((y >= q[:, 1]) & (y <= q[:, 2])).double().mean()),
            "coverage98": float(((y >= q[:, 0]) & (y <= q[:, 3])).double().mean()),
            "below01": float((y < q[:, 0]).double().mean()),
            "above99": float((y > q[:, 3]).double().mean()),
            "mean_error": float((m - mean)[ok].double().pow(2).mean().sqrt()),
        }

    def selection(self, x, y, inside) -> float:
        """Early-stopping score: validation CRPS for the spline, NLL inside otherwise.

        "Inside" is the range of the training targets, the same rows for every model,
        and also the support of the bounded heads, except ``robust``, whose bounds are
        narrower: it is scored on the rows inside its own bounds.
        """
        if self.bar is not None and self.config.startswith("robust"):
            e = self.bar.edges.to(y)
            inside = inside & (y >= e[0]) & (y <= e[-1])
        m = self.metrics(x, y, y, inside)
        return m["crps"] if self.config == "spline" else m["nll_inside"]


def run(task: str, config: str, seed: int) -> dict[str, object]:
    """Train one configuration with early stopping; return its test metrics."""
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    x_tr, y_tr, _ = data(task, N_TRAIN, g, train=True)
    x_va, y_va, _ = data(task, N_VAL, g, train=False)
    x_te, y_te, m_te = data(task, N_TEST, g, train=False)
    low, high = y_tr.min(), y_tr.max()
    in_va = (y_va >= low) & (y_va <= high)
    in_te = (y_te >= low) & (y_te <= high)
    model = Model(config, y_tr)
    optimizer = torch.optim.Adam(model.net.parameters(), lr=LR)
    best, best_state, best_step, start = math.inf, None, 0, time.perf_counter()
    for step in range(1, STEPS + 1):
        idx = torch.randint(0, N_TRAIN, (BATCH,), generator=g)
        optimizer.zero_grad()
        model.loss(x_tr[idx], y_tr[idx]).backward()
        optimizer.step()
        if step % EVERY == 0:
            score = model.selection(x_va, y_va, in_va)
            if math.isfinite(score) and score < best:
                best, best_state, best_step = score, copy.deepcopy(model.net.state_dict()), step
    seconds = time.perf_counter() - start
    model.net.load_state_dict(best_state)
    out = model.metrics(x_te, y_te, m_te, in_te)
    xi = (math.nan, math.nan)
    if model.bar is not None and model.bar.tails != "none":
        xi = (model.bar.left[1], model.bar.right[1])
    return {
        "task": task, "config": config, "seed": seed, "step": best_step, **out,
        "outside": float((~in_te).double().mean()), "xi_left": xi[0], "xi_right": xi[1],
        "seconds": seconds,
    }  # fmt: skip


def _run(args: tuple[str, str, int]) -> dict[str, object]:
    try:
        return run(*args)
    except Exception as exc:  # noqa: BLE001 - a crash is a result of the configuration
        task, config, seed = args
        return {"task": task, "config": config, "seed": seed, "nll_all": repr(exc)}


# ---------------------------------------------------------------- checks


def check() -> None:
    """Check the closed forms against numerical integration, in float64."""
    torch.manual_seed(0)
    t = torch.linspace(-40.0, 40.0, 1_600_001, dtype=torch.float64)
    dt = float(t[1] - t[0])
    d = t[t >= 0]
    sf = 2 * torch.special.ndtr(-d)
    print("half-normal int S^2", float((sf * sf).sum() * dt), tail_sf2(0, 1.0, 0.0) * 1.0)
    y_train = torch.randn(4000, dtype=torch.float64) * 1.3 + 0.2
    y_train = torch.cat([y_train, 0.5 + torch.distributions.Pareto(1.0, 3.0).sample((200,))])
    for tails in ("none", "halfnormal", "exponential", "gpd", "tabpfn"):
        borders = "uniform" if tails == "tabpfn" else "quantile"
        bar, _ = make_bar(f"{borders}_{tails}_nll", y_train.float())
        if tails == "gpd":  # force a heavy shape to test the GPD branch
            bar.left, bar.right = (0.3, 0.25), (0.4, 0.6)
        logits = torch.randn(3, K, dtype=torch.float64)
        dens = torch.stack([bar.log_prob(logits[i : i + 1].expand(len(t), -1), t).exp()
                            for i in range(3)])  # fmt: skip
        mass = dens.sum(-1) * dt
        mean_num = (dens * t).sum(-1) * dt
        print(f"\n{tails}: mass {[round(float(v), 6) for v in mass]}")
        print("  mean", bar.mean(logits).tolist(), mean_num.tolist())
        # CRPS: trapezoid quadrature of (F - 1{t >= y})^2 with the exact cdf on a wider
        # grid; its error is O(dt) from the step at y, so it halves with dt.
        wide = torch.linspace(-200.0, 200.0, 4_000_001, dtype=torch.float64)
        dw = float(wide[1] - wide[0])
        errs = []
        for i in range(3):
            f = bar.cdf(logits[i : i + 1].expand(len(wide), -1), wide)
            for y in (-30.0, -3.0, -0.4, 0.3, 1.7, 2.5, 6.0, 40.0):
                g = (f - (wide >= y).double()) ** 2
                num = float(((g[1:] + g[:-1]) / 2).sum() * dw)
                exact = float(bar.crps(logits[i : i + 1], torch.tensor([y], dtype=torch.float64)))
                errs.append(abs(exact - num) / exact)
        print("  crps max relative error vs quadrature", max(errs))
        levels = [0.001, 0.01, 0.3, 0.5, 0.97, 0.999]
        q = bar.quantiles(logits, levels)
        back = torch.stack([bar.cdf(logits, q[:, i]) for i in range(len(levels))], -1)
        level_err = (back - torch.tensor(levels, dtype=torch.float64)).abs()
        print("  quantile: max error of F(Q(level)) - level", float(level_err.max()))
        for kind in ("nll", "gauss"):
            y = torch.tensor([-50.0, 0.37, -0.99, 1.99, 50.0], dtype=torch.float64)
            print("  target", kind, "sums", bar.target(kind, y).sum(-1).tolist())


# ---------------------------------------------------------------- main


def report() -> None:
    """Print one table per task: medians over seeds."""
    by = defaultdict(list)
    with OUT.open() as f:
        for r in csv.DictReader(f):
            by[(r["task"], r["config"])].append(r)
    metrics = ("nll_all", "nll_inside", "crps", "coverage90", "below01", "above99",
               "mean_error", "step")  # fmt: skip
    for task in TASKS:
        print(f"\n## {task} (median over seeds; outside = {by[(task, 'normal')][0]['outside']})\n")
        print("| config | " + " | ".join(metrics) + " | CRPS < spline |")
        print("|---" * (len(metrics) + 2) + "|")
        ref = {r["seed"]: float(r["crps"]) for r in by[(task, "spline")]}
        for config in CONFIGS:
            rs = by[(task, config)]
            try:
                cells = [f"{statistics.median(float(r[k]) for r in rs):.4g}" for k in metrics]
            except ValueError:
                print(f"| {config} | failed: {rs[0]['nll_all'][:60]} |")
                continue
            wins = sum(float(r["crps"]) < ref[r["seed"]] for r in rs)
            print(f"| {config} | " + " | ".join(cells) + f" | {wins}/{len(rs)} |")


def main() -> None:
    """Run the configurations, check the closed forms, or print the tables."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("phase", choices=["run", "report", "check"])
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--tasks", nargs="*", default=list(TASKS))
    parser.add_argument("--configs", nargs="*", default=list(CONFIGS))
    args = parser.parse_args()
    if args.phase == "report":
        report()
        return
    if args.phase == "check":
        check()
        return
    jobs = [(t, c, s) for t in args.tasks for c in args.configs for s in SEEDS]
    OUT.parent.mkdir(exist_ok=True)
    rows = []
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(_run, jobs), 1):
            rows.append(r)
            print(f"[{i}/{len(jobs)}] {r['task']} {r['config']} {r['seed']}", flush=True)
    if OUT.exists() and (args.tasks != list(TASKS) or args.configs != list(CONFIGS)):
        done = {(r["task"], r["config"], int(r["seed"])) for r in rows}
        with OUT.open() as f:
            rows += [
                r for r in csv.DictReader(f) if (r["task"], r["config"], int(r["seed"])) not in done
            ]
    rows.sort(key=lambda r: (TASKS.index(r["task"]), CONFIGS.index(r["config"]), int(r["seed"])))
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
