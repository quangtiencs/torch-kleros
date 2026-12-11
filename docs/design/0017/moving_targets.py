"""Design 0017 follow-up: the histogram head when the targets move during training.

The targets are computed from the model's own predictions: the solution of the fixed-point
equation

    V(x) = E[ r(x) + gamma V(x') ],   x' = frac(x + 0.13 + 0.02 eps),

is learned from noisy samples ``y = r + gamma * mean(x')``, where ``mean(x')`` is the
prediction of a copy of the model refreshed every ``SYNC`` steps. Each target therefore
moves as the model learns, and carries the noise of ``r``. The exact ``V`` comes from the
same equation solved on a grid of 400 points.

Heads: ``IndependentNormal`` and ``IndependentHistogram`` (64 bins, ``bounds="auto"``)
with each training target (``gaussian``, ``two_hot``, ``none``), all trained with
``NLLLoss``. Both heads get their statistics, standardisation or bounds, from the same
sample of 4000 targets computed with the exact ``V``: the information a user who knows
the range of the targets has. ``hist_gaussian_q`` takes instead ``bounds`` from the 0.5 %
and 99.5 % quantiles of that sample, which leaves the rare extreme targets outside.

Settings: ``gamma`` in {0.9, 0.97} (the larger, the more the targets move), noise of ``r``
Gaussian (``0.5 eps``) or heavy-tailed (``0.3 t_3``), Adam learning rate in {1e-3, 3e-3},
3 seeds. Metric: the root mean squared error of the predicted mean against the exact
``V`` on the grid, after 250 to 4000 steps; a run whose loss or prediction is not finite
counts as diverged.

Usage, from the repository root::

    python docs/design/0017/moving_targets.py run --jobs 8
    python docs/design/0017/moving_targets.py report
"""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import math
import multiprocessing as mp
import statistics
import warnings
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn

import kleros

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "moving_targets.csv"
SHIFT, SPREAD, SYNC, STEPS, BATCH = 0.13, 0.02, 50, 4000, 256
CHECKPOINTS = (250, 500, 1000, 2000, 4000)
GRID = (torch.arange(400, dtype=torch.float64) + 0.5) / 400
HEADS = ("normal", "hist_gaussian", "hist_two_hot", "hist_none", "hist_gaussian_q")


def reward_mean(x: torch.Tensor) -> torch.Tensor:
    """Return the mean of ``r(x)``."""
    return torch.sin(2 * math.pi * x) + 0.5 * torch.cos(4 * math.pi * x)


def reward(x: torch.Tensor, noise: str, g: torch.Generator) -> torch.Tensor:
    """Return one noisy sample of ``r(x)``."""
    if noise == "gaussian":
        eps = 0.5 * torch.randn(x.shape, generator=g)
    else:
        z = torch.randn(x.shape, generator=g)
        chi2 = torch.randn((*x.shape, 3), generator=g).pow(2).sum(-1)
        eps = 0.3 * z / torch.sqrt(chi2 / 3)
    return reward_mean(x) + eps


def step(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Return ``x'``."""
    return torch.remainder(x + SHIFT + SPREAD * torch.randn(x.shape, generator=g), 1.0)


def exact_value(gamma: float) -> torch.Tensor:
    """Solve ``(I - gamma P) V = r`` on the grid, P the transition kernel."""
    d = GRID[None, :] - (GRID[:, None] + SHIFT)
    d = torch.remainder(d + 0.5, 1.0) - 0.5
    kernel = torch.exp(-0.5 * (d / SPREAD) ** 2)
    kernel = kernel / kernel.sum(1, keepdim=True)
    a = torch.eye(len(GRID), dtype=torch.float64) - gamma * kernel
    return torch.linalg.solve(a, reward_mean(GRID))


def interpolate(v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Return ``V(x)`` by circular linear interpolation on the grid."""
    t = x.double() * len(GRID) - 0.5
    i = torch.floor(t)
    w = t - i
    i0 = torch.remainder(i, len(GRID)).long()
    i1 = torch.remainder(i + 1, len(GRID)).long()
    return ((1 - w) * v[i0] + w * v[i1]).float()


def features(x: torch.Tensor) -> torch.Tensor:
    """Return the periodic input features of ``x``."""
    return torch.cat([torch.sin(2 * math.pi * x), torch.cos(2 * math.pi * x)], -1)


def make_head(name: str, sample: torch.Tensor) -> kleros.layers.DistributionHead:
    """Return a fresh head of the given configuration, its statistics set from ``sample``."""
    if name == "normal":
        head: kleros.layers.DistributionHead = kleros.layers.IndependentNormal(event_shape=1)
    elif name == "hist_gaussian_q":
        low, high = torch.quantile(sample, torch.tensor([0.005, 0.995])).tolist()
        return kleros.layers.IndependentHistogram(bounds=(low, high), event_shape=1, num_bins=64)
    else:
        smoothing = name.removeprefix("hist_")
        head = kleros.layers.IndependentHistogram(
            bounds="auto", event_shape=1, num_bins=64, target_smoothing=smoothing
        )
    head.estimate_target_stats_(sample)
    return head


def run_one(job: tuple[str, float, str, float, int]) -> list[dict[str, object]]:
    """Train one head on one setting and return one row per checkpoint."""
    head_name, gamma, noise, lr, seed = job
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    v = exact_value(gamma)
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    x = torch.rand(4000, 1, generator=g)
    head = make_head(head_name, reward(x, noise, g) + gamma * interpolate(v, step(x, g)))
    model = nn.Sequential(
        nn.Linear(2, 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, head.input_size),
        head,
    )
    target_model = copy.deepcopy(model).eval()
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    grid = features(GRID[:, None].float())
    rows: list[dict[str, object]] = []
    diverged = False
    for i in range(1, STEPS + 1):
        x = torch.rand(BATCH, 1, generator=g)
        with torch.no_grad():
            nxt = target_model(features(step(x, g)))
            y = reward(x, noise, g) + gamma * target_model[-1].mean(nxt)
        optimizer.zero_grad()
        loss = loss_fn(model(features(x)), y)
        if not torch.isfinite(loss):
            diverged = True
        else:
            loss.backward()
            optimizer.step()
        if i % SYNC == 0:
            target_model.load_state_dict(model.state_dict())
        if i in CHECKPOINTS:
            with torch.no_grad():
                pred = head.mean(model(grid))[:, 0].double()
            rmse = float(torch.sqrt(((pred - v) ** 2).mean()))
            diverged = diverged or not math.isfinite(rmse)
            rows.append(
                {
                    "head": head_name,
                    "gamma": gamma,
                    "noise": noise,
                    "lr": lr,
                    "seed": seed,
                    "step": i,
                    "rmse": rmse if not diverged else math.nan,
                    "diverged": int(diverged),
                    "v_range": float(v.max() - v.min()),
                }
            )
    return rows


def run(args: argparse.Namespace) -> None:
    """Run every job and write the results."""
    jobs = list(
        itertools.product(
            HEADS, (0.9, 0.97), ("gaussian", "heavy"), (1e-3, 3e-3), range(args.seeds)
        )
    )
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        rows = [r for rs in pool.imap_unordered(run_one, jobs) for r in rs]
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: tuple(str(v) for v in r.values())))
    report(args)


def report(_: argparse.Namespace) -> None:
    """Print the mean RMSE of each head per setting and checkpoint."""
    with OUT.open() as f:
        rows = list(csv.DictReader(f))
    groups: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        groups[(r["gamma"], r["noise"], r["lr"], r["step"], r["head"])].append(r)
    for key in sorted(groups, key=lambda k: (k[0], k[1], k[2], int(k[3]), HEADS.index(k[4]))):
        rs = groups[key]
        ok = [float(r["rmse"]) for r in rs if r["diverged"] == "0"]
        mean = statistics.fmean(ok) if ok else math.nan
        sd = statistics.stdev(ok) if len(ok) > 1 else 0.0
        print(
            f"gamma={key[0]:5} noise={key[1]:8} lr={key[2]:6} step={key[3]:>5} "
            f"{key[4]:14} rmse {mean:.3f} ± {sd:.3f}  diverged {len(rs) - len(ok)}/{len(rs)}"
        )


def main() -> None:
    """Parse the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    {"run": run, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
