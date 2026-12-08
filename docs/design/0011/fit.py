"""Appendix B of design 0011: training with the closed-form CRPS against its alternatives.

Run from this folder: ``python fit.py results/fit.json [task=PREFIX ...] [loss=NAME ...]
[lr=3e-3]``. A selection is merged into the file.

Every task draws ``y | x`` from a distribution whose conditional quantiles are known, so a
fit is judged by the error of its quantiles and by its excess score over the true
distribution, not by its own training loss. The backbone (two hidden layers of 64 units),
the optimiser (Adam, full batch) and the number of steps are those of design 0010; the
runs of one task differ in the loss only:

- ``NLL``: ``kleros.losses.NLLLoss``;
- ``CRPS``: ``kleros.losses.CRPSLoss``, the closed form of this design;
- ``CRPS from 2 x 16 draws``: the estimate ``E|X - y| - E|X - X'| / 2`` from ``rsample``, the
  alternative for a head without a closed form;
- ``pinball, 19 levels``: twice the mean pinball loss of ``head.quantiles`` at the levels
  ``i / 20``, the quadrature of the CRPS in the level.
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

LEVELS = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
CENTRAL = [i for i, q in enumerate(LEVELS) if 0.05 <= q <= 0.95]
EXTREME = [i for i, q in enumerate(LEVELS) if not 0.05 <= q <= 0.95]
PINBALL_LEVELS = tuple(i / 20 for i in range(1, 20))
DRAWS = 16
N_TRAIN, N_TEST, N_CURVE, STEPS, SEEDS = 4000, 20000, 4000, 2000, (0, 1, 2)
EVERY = 25
CONTAMINATION, OUTLIER_SCALE = 0.05, 10.0
ASYMMETRY = 1.5
LOSSES = ("NLL", "CRPS", "CRPS from 2 x 16 draws", "pinball, 19 levels")
# Not run: 19 gamma quantiles, each a Newton iteration on the incomplete gamma function,
# take 0.5 s per step of 4000 rows (65 times the closed-form CRPS).
NO_PINBALL = {"IndependentGamma"}


def centre(x: np.ndarray) -> np.ndarray:
    return np.sin(2 * x)


def spread(x: np.ndarray) -> np.ndarray:
    return 0.2 + 0.15 * np.abs(x)


# ---- data families: sample, true quantiles, true distribution parameters ---------------


class Family:
    """A conditional distribution with known quantiles, and the head that contains it."""

    head: str
    kwargs: dict[str, object] = {}

    def params(self, x: np.ndarray) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def sample(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def quantiles(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def iqr(self, x: np.ndarray) -> np.ndarray:
        q = self.quantiles(x)
        return q[:, LEVELS.index(0.75)] - q[:, LEVELS.index(0.25)]

    def teacher(self) -> kleros.layers.DistributionHead:
        return getattr(kleros.layers, self.head)(**self.kwargs).double()


class LocationScale(Family):
    def __init__(self, head: str, dist, **kwargs: object) -> None:
        self.head, self.dist, self.kwargs = head, dist, kwargs

    def params(self, x):
        return {"loc": centre(x), "scale": spread(x)}

    def sample(self, x, rng):
        return centre(x) + spread(x) * self.dist.rvs(size=x.shape, random_state=rng)

    def quantiles(self, x):
        return centre(x)[:, None] + spread(x)[:, None] * self.dist.ppf(LEVELS)[None]


class AsymmetricLaplace(Family):
    head = "IndependentAsymmetricLaplace"

    def params(self, x):
        return {"loc": centre(x), "scale": spread(x), "asymmetry": np.full_like(x, ASYMMETRY)}

    def sample(self, x, rng):
        pos, neg = rng.exponential(size=x.shape), rng.exponential(size=x.shape)
        return centre(x) + spread(x) * (pos / ASYMMETRY - ASYMMETRY * neg)

    def quantiles(self, x):
        k = ASYMMETRY
        p0 = k * k / (1 + k * k)
        q = np.array(LEVELS)
        z = np.where(q <= p0, k * np.log(q / p0), -np.log((1 - q) / (1 - p0)) / k)
        return centre(x)[:, None] + spread(x)[:, None] * z[None]


class LogNormal(Family):
    head = "IndependentLogNormal"

    def params(self, x):
        return {"loc": 0.5 * centre(x), "scale": spread(x)}

    def sample(self, x, rng):
        return np.exp(0.5 * centre(x) + spread(x) * rng.standard_normal(x.shape))

    def quantiles(self, x):
        z = stats.norm.ppf(LEVELS)
        return np.exp(0.5 * centre(x)[:, None] + spread(x)[:, None] * z[None])


class Gamma(Family):
    head = "IndependentGamma"

    def params(self, x):
        return {"concentration": 3 + 2 * centre(x), "scale": 0.5 + 0.25 * np.abs(x)}

    def sample(self, x, rng):
        p = self.params(x)
        return rng.gamma(p["concentration"], p["scale"])

    def quantiles(self, x):
        p = self.params(x)
        q = np.array(LEVELS)[None]
        return stats.gamma.ppf(q, p["concentration"][:, None], scale=p["scale"][:, None])


class CensoredNormal(Family):
    head = "IndependentCensoredNormal"
    kwargs = {"low": 0.0}

    def params(self, x):
        return {"loc": centre(x), "scale": spread(x)}

    def sample(self, x, rng):
        return np.maximum(centre(x) + spread(x) * rng.standard_normal(x.shape), 0.0)

    def quantiles(self, x):
        z = stats.norm.ppf(LEVELS)
        return np.maximum(centre(x)[:, None] + spread(x)[:, None] * z[None], 0.0)

    def iqr(self, x):
        # Of the latent normal: the censored one is 0 where the target is always 0.
        return spread(x) * (stats.norm.ppf(0.75) - stats.norm.ppf(0.25))


class Bimodal(Family):
    """Two normal modes at ``-m(x)`` and ``m(x)``, the lower one with probability 0.3."""

    head = "IndependentMixtureNormal"
    kwargs = {"num_components": 2}
    weight, width = 0.3, 0.25

    def modes(self, x):
        return 1 + 0.5 * centre(x)

    def params(self, x):
        m = self.modes(x)
        logits = np.log(np.array([self.weight, 1 - self.weight]))
        return {
            "logits": np.broadcast_to(logits, (len(x), 2)).copy(),
            "loc": np.stack([-m, m], -1),
            "scale": np.full((len(x), 2), self.width),
        }

    def sample(self, x, rng):
        sign = np.where(rng.random(x.shape) < self.weight, -1.0, 1.0)
        return sign * self.modes(x) + self.width * rng.standard_normal(x.shape)

    def quantiles(self, x):
        out = np.empty((len(x), len(LEVELS)))
        for i, m in enumerate(self.modes(x)):
            for j, q in enumerate(LEVELS):

                def f(y: float, m: float = m, q: float = q) -> float:
                    lower = stats.norm.cdf((y + m) / self.width)
                    upper = stats.norm.cdf((y - m) / self.width)
                    return self.weight * lower + (1 - self.weight) * upper - q

                out[i, j] = optimize.brentq(f, -10, 10, xtol=1e-12)
        return out


FAMILIES: dict[str, Family] = {
    "normal": LocationScale("IndependentNormal", stats.norm),
    "Laplace": LocationScale("IndependentLaplace", stats.laplace),
    "logistic": LocationScale("IndependentLogistic", stats.logistic),
    "Student t, 3 df": LocationScale("IndependentStudentT", stats.t(3), df=3.0),
    "Gumbel": LocationScale("IndependentGumbel", stats.gumbel_r),
    "Cauchy": LocationScale("IndependentCauchy", stats.cauchy),
    "asymmetric Laplace": AsymmetricLaplace(),
    "log-normal": LogNormal(),
    "gamma": Gamma(),
    "censored normal": CensoredNormal(),
    "bimodal": Bimodal(),
}

# Task: the family of the data, whether the training targets are contaminated, and the
# head that is fitted (its own family's, unless the task is about a wrong family).
STUDENTS = {
    "bimodal": ("IndependentMixtureNormal", {"num_components": 3}),
}
TASKS: dict[str, tuple[str, bool, tuple[str, dict[str, object]] | None]] = {
    name: (name, False, STUDENTS.get(name)) for name in FAMILIES
}
for _name in ("normal", "Laplace", "logistic", "Student t, 3 df", "Gumbel", "asymmetric Laplace"):
    TASKS[f"{_name}, 5 % outliers in training"] = (_name, True, None)
TASKS["Gumbel noise, normal head"] = ("Gumbel", False, ("IndependentNormal", {}))
TASKS["Student t noise (3 df), normal head"] = ("Student t, 3 df", False, ("IndependentNormal", {}))


# ---- losses ------------------------------------------------------------------------------


def make_loss(kind: str, head: kleros.layers.DistributionHead, slow: bool = False):
    """Return the training loss ``(params, y) -> scalar``, or ``None`` if the head lacks it.

    ``slow`` also returns the losses that the fits leave out for their cost.
    """
    unit = head._crps_unit(torch.float32, torch.device("cpu"))
    unit = torch.ones(()) if unit is None else unit
    if kind == "NLL":
        return kleros.losses.NLLLoss(head)
    if kind == "CRPS":
        return kleros.losses.CRPSLoss(head)
    if kind.startswith("CRPS from"):
        if not head.has_rsample:
            return None

        def from_draws(p: dict[str, Tensor], y: Tensor) -> Tensor:
            z = head.rsample(p, (2, DRAWS))
            estimate = (z[0] - y).abs().mean(0) - 0.5 * (z[0] - z[1]).abs().mean(0)
            return (estimate / unit).mean()

        return from_draws
    if type(head).__name__ in NO_PINBALL and not slow:
        return None
    levels = torch.tensor(PINBALL_LEVELS)

    def pinball(p: dict[str, Tensor], y: Tensor) -> Tensor:
        diff = y[:, None] - head.quantiles(p, PINBALL_LEVELS)
        return (2 * diff * (levels - (diff < 0).float())).mean(-1).div(unit).mean()

    return pinball


# ---- one run -------------------------------------------------------------------------------


def as_params(p: dict[str, np.ndarray], dtype: torch.dtype) -> dict[str, Tensor]:
    return {k: torch.tensor(v, dtype=dtype) for k, v in p.items()}


def run(task: str, kind: str, seed: int, lr: float) -> dict[str, object] | None:
    family_name, contaminated, student = TASKS[task]
    family = FAMILIES[family_name]
    rng = np.random.default_rng(1000 + seed)
    x = rng.uniform(-2, 2, N_TRAIN)
    y = family.sample(x, rng)
    if contaminated:
        outlier = rng.random(N_TRAIN) < CONTAMINATION
        noise = OUTLIER_SCALE * spread(x) * rng.standard_normal(N_TRAIN)
        y = np.where(outlier, centre(x) + noise, y)
    x_test = rng.uniform(-2, 2, N_TEST)
    y_test = family.sample(x_test, rng)
    x_grid = np.linspace(-1.9, 1.9, 77)
    true_q, iqr = family.quantiles(x_grid), family.iqr(x_grid)

    # The scores of the true distribution on the test targets, in float64.
    teacher = family.teacher()
    p_true = as_params(family.params(x_test), torch.float64)
    y64 = torch.tensor(y_test, dtype=torch.float64)
    true_crps = teacher.crps(p_true, y64)
    true_nll = teacher.nll(p_true, y64)

    f32 = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731 - prototype
    x, y, x_test, y_test, x_grid, true_q, iqr = map(f32, (x, y, x_test, y_test, x_grid, true_q, iqr))

    torch.manual_seed(seed)
    name, kwargs = student or (family.head, family.kwargs)
    head = getattr(kleros.layers, name)(**kwargs)
    head.estimate_target_stats_(y)
    loss_fn = make_loss(kind, head)
    if loss_fn is None:
        return None
    net = nn.Sequential(
        nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, head.input_size)
    )
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    def evaluate(rows: int) -> dict[str, float]:
        with torch.no_grad():
            p = head(net(x_test[:rows, None]))
            q = head.quantiles(head(net(x_grid[:, None])), LEVELS)
            err = (q - true_q).abs() / iqr[:, None]
            inner = head.quantiles(p, (0.05, 0.95))
            yt = y_test[:rows]
            cover = ((yt >= inner[:, 0]) & (yt <= inner[:, 1])).double().mean()
            return {
                "crps": float(head.crps(p, yt).double().mean()),
                "nll": float(head.nll(p, yt).double().mean()),
                "true_crps": float(true_crps[:rows].mean()),
                "true_nll": float(true_nll[:rows].mean()),
                "central": float(err[:, CENTRAL].mean()),
                "extreme": float(err[:, EXTREME].mean()),
                "coverage_90": float(cover),
            }

    curve = {"step": [0], "crps": [], "nll": [], "central": []}
    first = evaluate(N_CURVE)
    for key in ("crps", "nll", "central"):
        curve[key].append(first[key])
    seconds, non_finite, max_gradient = 0.0, 0, 0.0
    for step in range(1, STEPS + 1):
        start = time.perf_counter()
        opt.zero_grad()
        loss = loss_fn(head(net(x[:, None])), y)
        loss.backward()
        norm = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in net.parameters()))
        if math.isfinite(float(loss)) and math.isfinite(norm):
            opt.step()
            max_gradient = max(max_gradient, norm)
        else:
            non_finite += 1  # the step is skipped, so that the run can go on
        seconds += time.perf_counter() - start
        if step % EVERY == 0:
            point = evaluate(N_CURVE)
            curve["step"].append(step)
            for key in ("crps", "nll", "central"):
                curve[key].append(point[key])
    final = evaluate(N_TEST)
    return {
        **final,
        "curve": curve,
        "curve_true_crps": first["true_crps"],
        "curve_true_nll": first["true_nll"],
        "ms_per_step": 1000 * seconds / STEPS,
        "non_finite_steps": non_finite,
        "max_gradient_norm": max_gradient,
    }


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "results/fit.json"
    options = sys.argv[2:]
    task_filter = [a[5:] for a in options if a.startswith("task=")]
    loss_filter = [a[5:] for a in options if a.startswith("loss=")]
    lr = next((float(a[3:]) for a in options if a.startswith("lr=")), 3e-3)
    torch.set_num_threads(1)
    try:
        with open(path) as fh:
            results = json.load(fh)
    except FileNotFoundError:
        results = {}
    for task in TASKS:
        if task_filter and not any(task.startswith(t) for t in task_filter):
            continue
        results.setdefault(task, {})
        for kind in LOSSES:
            if loss_filter and kind not in loss_filter:
                continue
            runs = [run(task, kind, seed, lr) for seed in SEEDS]
            if runs[0] is None:
                continue
            results[task][kind] = runs
            mean = lambda key: float(np.mean([r[key] for r in runs]))  # noqa: E731, B023
            print(
                f"{task:40s} {kind:24s} central {mean('central'):.4f} extreme {mean('extreme'):.4f} "
                f"crps {mean('crps') - mean('true_crps'):+.5f} nll {mean('nll') - mean('true_nll'):+.4f} "
                f"cov {mean('coverage_90'):.3f} ms {mean('ms_per_step'):.2f} "
                f"bad {sum(r['non_finite_steps'] for r in runs)}",
                flush=True,
            )
            with open(path, "w") as fh:
                json.dump(results, fh)


if __name__ == "__main__":
    main()
