"""Fits of the candidate head of design 0010 on synthetic tasks (appendix B of the design).

Run from this folder: ``../../../.venv/bin/python fit.py results/fit.json``.

Every task draws ``y | x`` from a distribution whose conditional quantiles are known, so a
model is judged by the error of its quantiles and not only by a score. The same backbone
(two hidden layers of 64 units), optimiser and number of steps serve every model; the
candidates differ in their head and their loss.
"""

import json
import math
import sys
import time

import numpy as np
import torch
from scipy import optimize, stats
from torch import Tensor, nn

import kleros
import proto

LEVELS = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
CENTRAL = [i for i, q in enumerate(LEVELS) if 0.05 <= q <= 0.95]
EXTREME = [i for i, q in enumerate(LEVELS) if not 0.05 <= q <= 0.95]
SCORE_LEVELS = tuple((i + 0.5) / 200 for i in range(200))
N_TRAIN, N_TEST, STEPS, SEEDS = 4000, 20000, 2000, (0, 1, 2)
CHECKPOINTS = (250, 500, 1000, 2000)
EULER = 0.5772156649015329


# ---- tasks: sample(x, generator) and the true quantiles at LEVELS ---------------------


def spread(x: np.ndarray) -> np.ndarray:
    return 0.2 + 0.15 * np.abs(x)


def normal_sample(x, rng):
    return np.sin(2 * x) + spread(x) * rng.standard_normal(x.shape)


def normal_quantiles(x):
    return np.sin(2 * x)[:, None] + spread(x)[:, None] * stats.norm.ppf(LEVELS)[None]


def skewed_sample(x, rng):
    return np.sin(2 * x) + spread(x) * (rng.gumbel(size=x.shape) - EULER)


def skewed_quantiles(x):
    g = -np.log(-np.log(np.array(LEVELS))) - EULER
    return np.sin(2 * x)[:, None] + spread(x)[:, None] * g[None]


def heavy_sample(x, rng):
    return 0.5 * x + spread(x) * rng.standard_t(3, size=x.shape)


def heavy_quantiles(x):
    return (0.5 * x)[:, None] + spread(x)[:, None] * stats.t.ppf(LEVELS, 3)[None]


def _modes(x):
    return 1 + 0.5 * np.sin(2 * x)


def bimodal(weight: float):
    """Two normal modes at ``-m(x)`` and ``m(x)``; the lower one has probability ``weight``."""

    def sample(x, rng):
        sign = np.where(rng.random(x.shape) < weight, -1.0, 1.0)
        return sign * _modes(x) + 0.25 * rng.standard_normal(x.shape)

    def quantiles(x):
        out = np.empty((len(x), len(LEVELS)))
        for i, m in enumerate(_modes(x)):
            for j, q in enumerate(LEVELS):
                f = lambda y, m=m, q=q: (  # noqa: E731 - prototype
                    weight * stats.norm.cdf((y + m) / 0.25) + (1 - weight) * stats.norm.cdf((y - m) / 0.25) - q
                )
                out[i, j] = optimize.brentq(f, -10, 10, xtol=1e-12)
        return out

    return sample, quantiles


TASKS = {
    "normal": (normal_sample, normal_quantiles),
    "skewed (Gumbel noise)": (skewed_sample, skewed_quantiles),
    "heavy tails (Student t, 3 df)": (heavy_sample, heavy_quantiles),
    "bimodal (0.3 / 0.7 mixture)": bimodal(0.3),
    "bimodal (0.36 / 0.64 mixture)": bimodal(0.36),
}


# ---- models -----------------------------------------------------------------------------


class Candidate:
    """A head given by functions of raw: its size, its loss and its quantiles."""

    def __init__(self, raw_size, build, loss):
        self.raw_size, self.build, self.loss_name = raw_size, build, loss

    def prepare(self, y: Tensor) -> None:
        self.loc, self.scale = float(y.mean()), float(y.std())

    def spline(self, raw: Tensor) -> proto.Spline:
        return self.build(raw, self.loc, self.scale)

    def loss(self, raw: Tensor, y: Tensor) -> Tensor:
        q = self.spline(raw)
        if self.loss_name == "crps":
            return (proto.crps(q, y) / self.scale).mean()
        return -proto.log_prob(q, y).mean() + math.log(self.scale) * 0  # same gradient

    def quantiles(self, raw: Tensor, levels) -> Tensor:
        q = self.spline(raw)
        return torch.stack([proto.quantile(q, torch.full_like(raw[..., 0], a)) for a in levels], -1)

    def nll(self, raw: Tensor, y: Tensor) -> Tensor:
        return -proto.log_prob(self.spline(raw), y)


def fixed(levels, loss="crps", reference=True) -> Candidate:
    def build(raw, loc, scale):
        return proto.fixed_params(raw, levels, reference=reference, loc=loc, scale=scale)

    return Candidate(len(levels) + 2, build, loss)


def learned(pieces: int) -> Candidate:
    def build(raw, loc, scale):
        q = proto.learned_params(raw, pieces)
        return proto.Spline(loc + scale * q.anchor, scale * q.offsets, scale * q.gaps, q.levels, q.s_l, q.s_r)

    return Candidate(2 * pieces + 1, build, "crps")


class Library:
    """A head of the library, trained by NLLLoss."""

    def __init__(self, make):
        self.make = make

    def prepare(self, y: Tensor) -> None:
        self.head = self.make()
        self.head.estimate_target_stats_(y)
        self.raw_size = self.head.input_size
        self.loss_fn = kleros.losses.NLLLoss(self.head)

    def loss(self, raw: Tensor, y: Tensor) -> Tensor:
        return self.loss_fn(self.head(raw), y)

    def quantiles(self, raw: Tensor, levels) -> Tensor:
        return self.head.quantiles(self.head(raw), levels)

    def nll(self, raw: Tensor, y: Tensor) -> Tensor:
        return self.head.nll(self.head(raw), y)


MODELS = {
    "spline K=5, CRPS": lambda: fixed(proto.default_levels(5)),
    "spline K=9, CRPS": lambda: fixed(proto.default_levels(9)),
    "spline K=19, CRPS": lambda: fixed(proto.default_levels(19)),
    "spline K=9, CRPS, no normal reference": lambda: fixed(proto.default_levels(9), reference=False),
    "spline K=9, CRPS, levels even in probability": lambda: fixed(proto.uniform_levels(9)),
    "spline K=9, NLL": lambda: fixed(proto.default_levels(9), loss="nll"),
    "spline K=19, CRPS, no normal reference": lambda: fixed(proto.default_levels(19), reference=False),
    "spline K=19, CRPS, levels even in probability": lambda: fixed(proto.uniform_levels(19)),
    "proposed: spline K=19, CRPS, levels i/20, plain softplus": lambda: fixed(
        proto.uniform_levels(19), reference=False
    ),
    "learned levels P=5, CRPS (as GluonTS)": lambda: learned(5),
    "learned levels P=9, CRPS (as GluonTS)": lambda: learned(9),
    "IndependentNormal, NLL": lambda: Library(lambda: kleros.layers.IndependentNormal()),
    "IndependentJohnsonSU, NLL": lambda: Library(lambda: kleros.layers.IndependentJohnsonSU()),
    "IndependentMixtureNormal(3), NLL": lambda: Library(
        lambda: kleros.layers.IndependentMixtureNormal(num_components=3)
    ),
}


def pinball_crps(q: Tensor, y: Tensor) -> float:
    """``2 * mean pinball`` over SCORE_LEVELS: the same CRPS estimate for every model."""
    levels = torch.tensor(SCORE_LEVELS, dtype=q.dtype)
    diff = y[:, None] - q
    return float((2 * diff * (levels - (diff < 0).to(q.dtype))).mean())


def evaluate(model, net, x_test, y_test, x_grid, true_q, iqr) -> dict:
    with torch.no_grad():
        q = model.quantiles(net(x_grid[:, None]), LEVELS)
        err = (q - true_q).abs() / iqr[:, None]
        raw = net(x_test[:, None])
        score_q = model.quantiles(raw, SCORE_LEVELS)
        inner = model.quantiles(raw, (0.05, 0.95))
        cover = ((y_test >= inner[:, 0]) & (y_test <= inner[:, 1])).double().mean()
        return {
            "quantile_error_central": float(err[:, CENTRAL].mean()),
            "quantile_error_extreme": float(err[:, EXTREME].mean()),
            "crps": pinball_crps(score_q, y_test),
            "nll": float(model.nll(raw, y_test).mean()),
            "coverage_90": float(cover),
        }


def run(task: str, name: str, seed: int) -> dict:
    sample, quantiles = TASKS[task]
    rng = np.random.default_rng(1000 + seed)
    x = rng.uniform(-2, 2, N_TRAIN)
    y = sample(x, rng)
    x_test = rng.uniform(-2, 2, N_TEST)
    y_test = sample(x_test, rng)
    x_grid = np.linspace(-1.9, 1.9, 77)
    true_q = quantiles(x_grid)
    iqr = true_q[:, LEVELS.index(0.75)] - true_q[:, LEVELS.index(0.25)]
    as_t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731 - prototype
    x, y, x_test, y_test, x_grid, true_q, iqr = map(as_t, (x, y, x_test, y_test, x_grid, true_q, iqr))

    torch.manual_seed(seed)
    model = MODELS[name]()
    model.prepare(y)
    net = nn.Sequential(
        nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, model.raw_size)
    )
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    out, start, bad = {}, time.perf_counter(), False
    for step in range(1, STEPS + 1):
        opt.zero_grad()
        loss = model.loss(net(x[:, None]), y)
        loss.backward()
        bad = bad or not bool(torch.isfinite(loss))
        opt.step()
        if step in CHECKPOINTS:
            elapsed = time.perf_counter() - start
            out[step] = evaluate(model, net, x_test, y_test, x_grid, true_q, iqr)
            out[step]["train_seconds"] = elapsed
            start = time.perf_counter() - elapsed
    out["nan_loss"] = bad
    return out


def main() -> None:
    """``fit.py PATH [task=PREFIX ...] [model=PREFIX ...]``: run the selection, merge into PATH."""
    path = sys.argv[1] if len(sys.argv) > 1 else "results/fit.json"
    task_filter = [a[5:] for a in sys.argv[2:] if a.startswith("task=")]
    model_filter = [a[6:] for a in sys.argv[2:] if a.startswith("model=")]
    try:
        with open(path) as fh:
            results = json.load(fh)
    except FileNotFoundError:
        results = {}
    for task in TASKS:
        if task_filter and not any(task.startswith(t) for t in task_filter):
            continue
        results.setdefault(task, {})
        for name in MODELS:
            if model_filter and not any(name.startswith(m) for m in model_filter):
                continue
            runs = [run(task, name, seed) for seed in SEEDS]
            row = {}
            for step in CHECKPOINTS:
                for key in runs[0][step]:
                    values = np.array([r[step][key] for r in runs])
                    row[f"{key}@{step}"] = [float(values.mean()), float(values.std())]
            row["nan_loss"] = any(r["nan_loss"] for r in runs)
            results[task][name] = row
            last = CHECKPOINTS[-1]
            print(
                f"{task:32s} {name:46s} "
                f"qc {row[f'quantile_error_central@{last}'][0]:.4f} "
                f"qx {row[f'quantile_error_extreme@{last}'][0]:.4f} "
                f"crps {row[f'crps@{last}'][0]:.5f} nll {row[f'nll@{last}'][0]:.4f} "
                f"cov {row[f'coverage_90@{last}'][0]:.3f} "
                f"qc@250 {row['quantile_error_central@250'][0]:.4f}",
                flush=True,
            )
            with open(path, "w") as fh:
                json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
