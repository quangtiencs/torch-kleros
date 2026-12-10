"""Design 0017 prototype: a histogram head, and which training target to use by default.

The head predicts the probabilities of K fixed bins over ``[low, high]``; its density is
constant within a bin, ``f(y) = p_k / w_k``. Its log density, CDF, quantiles, mean,
standard deviation and CRPS are closed form (functions below). Only the training target
differs between the configurations; every configuration is evaluated with the same exact
NLL and CRPS of the predicted histogram:

nll          cross-entropy with the bin that contains y (the NLL up to log w_k): proper
two_hot      mass on the two bins whose centres surround y, so that its mean is y [1]
gauss_<r>    HL-Gauss [1, 2]: the mass of N(y, sigma^2) in each bin, sigma = r * bin width

Baselines: IndependentNormal and IndependentMixtureNormal (5 components) trained with
NLLLoss, IndependentSplineQuantile trained with CRPSLoss.

Tasks (1-d input x in [-2, 2]; 4000 training, 2000 validation, 10 000 test rows)
-----
hetero    sin(3x) + (0.1 + 0.4 |x| / 2) eps, eps ~ N(0, 1)
heavy     sin(3x) + 0.3 t_3
bimodal   +-(1 + 0.5 sin(3x)) with probability 1/2 each, + 0.15 eps
skewed    sin(3x) + Gamma(2, 1) / 4 - 0.5
outliers  sin(3x) + 0.1 eps, and 5 % of the training targets replaced by U(-6, 6)
sharp     sin(3x) + 0.01 eps: noise far below the bin width

Bins: uniform over the range of the training targets, widened by 5 % on each side. Test
targets outside it get a log density of -inf; the NLL of every model is therefore
reported on the test rows inside the training range (the same rows for every model),
and the CRPS, which is finite everywhere, on all rows.

[1] Farebrother et al. Stop regressing: training value functions via classification for
    scalable deep RL. ICML 2024. arXiv:2403.03950
[2] Imani and White. Improving regression performance with distributional losses.
    ICML 2018. arXiv:1806.04613

Usage, from the repository root::

    python docs/design/0017/histogram.py run --jobs 8
    python docs/design/0017/histogram.py report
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
OUT = HERE / "results" / "histogram.csv"
TASKS = ("hetero", "heavy", "bimodal", "skewed", "outliers", "sharp")
CONFIGS = (
    "normal", "mixture", "spline",
    "hist64_nll", "hist64_two_hot", "hist64_gauss0.5", "hist64_gauss0.75", "hist64_gauss1",
    "hist32_nll", "hist32_gauss0.75", "hist128_nll", "hist128_gauss0.75",
)  # fmt: skip
SEEDS = (0, 1, 2, 3, 4)
STEPS, BATCH, LR, EVERY = 10_000, 256, 1e-3, 250
N_TRAIN, N_VAL, N_TEST = 4000, 2000, 10_000
FIELDS = (
    "task", "config", "seed", "step", "nll_inside", "crps", "coverage90", "mean_error",
    "outside", "seconds", "rises",
)  # fmt: skip


# ---------------------------------------------------------------- data


def data(task: str, n: int, g: torch.Generator, train: bool) -> tuple[torch.Tensor, ...]:
    """Return x [n, 1], y [n], and the true conditional mean [n]."""
    x = torch.rand(n, 1, generator=g) * 4 - 2
    f = torch.sin(3 * x[:, 0])
    eps = torch.randn(n, generator=g)
    if task == "hetero":
        return x, f + (0.1 + 0.2 * x[:, 0].abs()) * eps, f
    if task == "heavy":
        chi2 = torch.distributions.Chi2(3.0).sample((n,))
        return x, f + 0.3 * eps / torch.sqrt(chi2 / 3), f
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


# ---------------------------------------------------------------- the histogram


def hist_log_prob(logits: torch.Tensor, edges: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Exact log density; -inf outside ``[edges[0], edges[-1]]``."""
    width = edges[1:] - edges[:-1]
    k = torch.bucketize(y, edges[1:-1], right=True)
    lp = torch.log_softmax(logits, -1).gather(-1, k[:, None])[:, 0] - width[k].log()
    inside = (y >= edges[0]) & (y <= edges[-1])
    return torch.where(inside, lp, torch.full_like(lp, -math.inf))


def hist_cdf_at_edges(logits: torch.Tensor) -> torch.Tensor:
    """CDF at the K + 1 edges, [B, K + 1]."""
    p = torch.softmax(logits, -1)
    return torch.cat([torch.zeros_like(p[:, :1]), p.cumsum(-1).clamp(max=1.0)], -1)


def hist_quantiles(logits, edges, qs: list[float]) -> torch.Tensor:
    """Quantiles at the levels ``qs``, [B, len(qs)]."""
    c = hist_cdf_at_edges(logits)
    out = []
    for q in qs:
        k = (c[:, 1:] < q).sum(-1).clamp(max=logits.shape[-1] - 1)
        lo, hi = c.gather(-1, k[:, None])[:, 0], c.gather(-1, (k + 1)[:, None])[:, 0]
        frac = ((q - lo) / (hi - lo).clamp_min(1e-12)).clamp(0, 1)
        out.append(edges[k] + frac * (edges[k + 1] - edges[k]))
    return torch.stack(out, -1)


def hist_mean(logits, edges) -> torch.Tensor:
    """Mean of the histogram, [B]."""
    return torch.softmax(logits, -1) @ ((edges[1:] + edges[:-1]) / 2)


def hist_crps(logits, edges, y) -> torch.Tensor:
    """Exact CRPS: the integral of (F(t) - 1{t >= y})^2, F linear within each bin."""
    c = hist_cdf_at_edges(logits)
    a, b = edges[:-1], edges[1:]  # [K]
    fa, fb = c[:, :-1], c[:, 1:]  # [B, K]
    yb = y[:, None]
    split = yb.clamp(min=a, max=b)  # where the step of 1{t >= y} falls within the bin
    fs = fa + (fb - fa) * ((split - a) / (b - a))

    def seg(t0, t1, f0, f1, h):  # integral of (F - h)^2 over [t0, t1], F linear
        u, v = f0 - h, f1 - h
        return (t1 - t0) * (u * u + u * v + v * v) / 3

    inner = seg(a, split, fa, fs, 0.0) + seg(split, b, fs, fb, 1.0)
    below = (edges[0] - y).clamp_min(0)  # y < low: F = 0 against 1 on [y, low]
    above = (y - edges[-1]).clamp_min(0)  # y > high: F = 1 against 0 on [high, y]
    return inner.sum(-1) + below + above


def hist_target(kind: str, edges: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Training target over the bins, [B, K]; y is clamped into the bins' range."""
    y = y.clamp(edges[0], edges[-1])
    k_bins = edges.numel() - 1
    if kind == "nll":
        k = torch.bucketize(y, edges[1:-1], right=True)
        return torch.nn.functional.one_hot(k, k_bins).to(y.dtype)
    if kind == "two_hot":
        centres = (edges[1:] + edges[:-1]) / 2
        yc = y.clamp(centres[0], centres[-1])
        k = torch.bucketize(yc, centres[1:-1], right=True)  # left centre
        w = (yc - centres[k]) / (centres[k + 1] - centres[k])
        t = torch.zeros(y.numel(), k_bins, dtype=y.dtype)
        t.scatter_(1, k[:, None], (1 - w)[:, None])
        t.scatter_add_(1, (k + 1)[:, None], w[:, None])
        return t
    r = float(kind.removeprefix("gauss"))
    sigma = r * (edges[1] - edges[0])
    cdf = torch.special.ndtr((edges[None, :] - y[:, None]) / sigma)
    mass = cdf[:, 1:] - cdf[:, :-1]
    return mass / mass.sum(-1, keepdim=True)


# ---------------------------------------------------------------- one run


class Model:
    """A 3 x 128 SiLU MLP and the head of one configuration, with its metrics."""

    def __init__(self, config: str, y_train: torch.Tensor) -> None:
        self.config = config
        if config.startswith("hist"):
            size, self.kind = config.removeprefix("hist").split("_", 1)
            low, high = float(y_train.min()), float(y_train.max())
            pad = 0.05 * (high - low)
            self.edges = torch.linspace(low - pad, high + pad, int(size) + 1)
            out = int(size)
        else:
            self.head = {
                "normal": lambda: kleros.layers.IndependentNormal(),
                "mixture": lambda: kleros.layers.IndependentMixtureNormal(num_components=5),
                "spline": lambda: kleros.layers.IndependentSplineQuantile(),
            }[config]().estimate_target_stats_(y_train)
            out = self.head.input_size
            loss = kleros.losses.CRPSLoss if config == "spline" else kleros.losses.NLLLoss
            self.loss_fn = loss(self.head)
        w = 128
        self.net = nn.Sequential(
            nn.Linear(1, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(),
            nn.Linear(w, w), nn.SiLU(), nn.Linear(w, out),
        )  # fmt: skip

    def loss(self, x, y) -> torch.Tensor:
        """Return the training loss of a batch."""
        raw = self.net(x)
        if self.config.startswith("hist"):
            target = hist_target(self.kind, self.edges, y)
            return -(target * torch.log_softmax(raw, -1)).sum(-1).mean()
        return self.loss_fn(self.head(raw), y)

    @torch.no_grad()
    def metrics(self, x, y, mean, inside) -> dict[str, float]:
        """Return the test metrics."""
        raw = self.net(x)
        if self.config.startswith("hist"):
            lp = hist_log_prob(raw, self.edges, y)
            crps = hist_crps(raw, self.edges, y)
            q = hist_quantiles(raw, self.edges, [0.05, 0.95])
            m = hist_mean(raw, self.edges)
        else:
            p = self.head(raw)
            lp = self.head.log_prob(p, y)
            crps = self.head.crps(p, y)
            q = self.head.quantiles(p, [0.05, 0.95])
            m = self.head.mean(p)
        return {
            "nll_inside": float(-lp[inside].mean()),
            "crps": float(crps.mean()),
            "coverage90": float(((y >= q[:, 0]) & (y <= q[:, 1])).float().mean()),
            "mean_error": float((m - mean).pow(2).mean().sqrt()),
        }

    def selection(self, x, y, inside) -> float:
        """Early-stopping score: validation CRPS for the spline, NLL otherwise."""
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
    best, best_state, best_step, rises, start = math.inf, None, 0, 0, time.perf_counter()
    for step in range(1, STEPS + 1):
        idx = torch.randint(0, N_TRAIN, (BATCH,), generator=g)
        optimizer.zero_grad()
        model.loss(x_tr[idx], y_tr[idx]).backward()
        optimizer.step()
        if step % EVERY == 0:
            score = model.selection(x_va, y_va, in_va)
            if not math.isfinite(score):
                rises += 1
            elif score < best:
                best, best_state, best_step = score, copy.deepcopy(model.net.state_dict()), step
    seconds = time.perf_counter() - start
    model.net.load_state_dict(best_state)
    out = model.metrics(x_te, y_te, m_te, in_te)
    return {
        "task": task, "config": config, "seed": seed, "step": best_step, **out,
        "outside": float((~in_te).float().mean()), "seconds": seconds, "rises": rises,
    }  # fmt: skip


def _run(args: tuple[str, str, int]) -> dict[str, object]:
    try:
        return run(*args)
    except Exception as exc:  # noqa: BLE001 - a crash is a result of the configuration
        task, config, seed = args
        return {"task": task, "config": config, "seed": seed, "nll_inside": repr(exc)}


# ---------------------------------------------------------------- main


def report() -> None:
    """Print one table per task: medians over seeds."""
    by = defaultdict(list)
    with OUT.open() as f:
        for r in csv.DictReader(f):
            by[(r["task"], r["config"])].append(r)
    metrics = ("nll_inside", "crps", "coverage90", "mean_error", "step", "seconds")
    for task in TASKS:
        print(f"\n## {task} (median over seeds; outside = {by[(task, 'normal')][0]['outside']})\n")
        print("| config | " + " | ".join(metrics) + " | CRPS better than normal |")
        print("|---" * (len(metrics) + 2) + "|")
        ref = {r["seed"]: float(r["crps"]) for r in by[(task, "normal")]}
        for config in CONFIGS:
            rs = by[(task, config)]
            try:
                cells = [f"{statistics.median(float(r[k]) for r in rs):.4g}" for k in metrics]
            except ValueError:
                print(f"| {config} | failed: {rs[0]['nll_inside'][:60]} |")
                continue
            wins = sum(float(r["crps"]) < ref[r["seed"]] for r in rs)
            print(f"| {config} | " + " | ".join(cells) + f" | {wins}/{len(rs)} |")


def main() -> None:
    """Run the configurations, or print their tables."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("phase", choices=["run", "report", "check"])
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.phase == "report":
        report()
        return
    if args.phase == "check":
        check()
        return
    tasks = [(t, c, s) for t in TASKS for c in CONFIGS for s in SEEDS]
    OUT.parent.mkdir(exist_ok=True)
    rows = []
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(_run, tasks), 1):
            rows.append(r)
            print(f"[{i}/{len(tasks)}] {r['task']} {r['config']} {r['seed']}", flush=True)
    rows.sort(key=lambda r: (TASKS.index(r["task"]), CONFIGS.index(r["config"]), r["seed"]))
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def check() -> None:
    """Check the closed forms of the histogram against numerical integration."""
    torch.manual_seed(0)
    edges = torch.linspace(-1.0, 2.0, 9, dtype=torch.float64)
    logits = torch.randn(5, 8, dtype=torch.float64)
    t = torch.linspace(-3.0, 4.0, 200_001, dtype=torch.float64)
    dt = t[1] - t[0]
    dens = hist_log_prob(logits.repeat_interleave(len(t), 0), edges, t.repeat(5)).exp()
    dens = dens.reshape(5, -1)
    print("mass", (dens.sum(-1) * dt).tolist())
    print("mean", hist_mean(logits, edges).tolist(), ((dens * t).sum(-1) * dt).tolist())
    cdf = dens.cumsum(-1) * dt
    for y in (-2.0, 0.3, 1.7, 3.0):
        h = (t >= y).double()
        num = ((cdf - h) ** 2).sum(-1) * dt
        exact = hist_crps(logits, edges, torch.full((5,), y, dtype=torch.float64))
        print("crps", y, exact.tolist()[:2], num.tolist()[:2])
    q = hist_quantiles(logits, edges, [0.1, 0.5, 0.9])
    levels = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64)
    k = (cdf[:, None, :] < levels[None, :, None]).sum(-1)
    print("quantiles", q[0].tolist(), t[k[0]].tolist())
    for kind in ("nll", "two_hot", "gauss0.75"):
        y = torch.tensor([0.37, -0.99, 1.99], dtype=torch.float64)
        tgt = hist_target(kind, edges, y)
        centres = (edges[1:] + edges[:-1]) / 2
        print(kind, "sum", tgt.sum(-1).tolist(), "mean", (tgt @ centres).tolist())


if __name__ == "__main__":
    main()
