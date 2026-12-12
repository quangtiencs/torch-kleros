"""Level error of the mixture quantiles: bisection steps against a Newton polish (D5).

``python mixture_newton.py`` prints, for normal mixtures with three components whose
locations spread over 1, 100 and 1e4, the largest ``|F(Q(q)) - q|`` after 30 bisection
steps, 30 steps and one or two safeguarded Newton steps, and 60 steps; then the fewest
steps that, followed by Newton, match 30 steps alone.
"""

import numpy as np
import torch
from scipy import stats

torch.set_grad_enabled(False)
B, K = 4000, 3
LEVELS = np.array([1e-4, 1e-3, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 1 - 1e-4])


def mixture(rng, spread):
    loc = rng.normal(0, spread, (B, K))
    scale = np.exp(rng.normal(0, 1, (B, K)))
    return loc, scale, rng.dirichlet(np.ones(K), B)


def cdf(x, loc, scale, w):
    return (w * torch.special.ndtr((x[..., None] - loc) / scale)).sum(-1)


def pdf(x, loc, scale, w):
    z = (x[..., None] - loc) / scale
    return (w * torch.exp(-0.5 * z * z) / (scale * np.sqrt(2 * np.pi))).sum(-1)


def level_error(dtype, spread, steps, newton):
    rng = np.random.default_rng(1)
    loc, scale, w = (torch.tensor(a, dtype=dtype)[:, None, :] for a in mixture(rng, spread))
    q = torch.tensor(LEVELS, dtype=dtype)[None, :]
    comp = loc + scale * torch.tensor(stats.norm.ppf(LEVELS), dtype=dtype)[None, :, None]
    lo, hi = comp.amin(-1), comp.amax(-1)
    for _ in range(steps):
        mid = (lo + hi) / 2
        above = cdf(mid, loc, scale, w) >= q
        hi, lo = torch.where(above, mid, hi), torch.where(above, lo, mid)
    x = (lo + hi) / 2
    for _ in range(newton):
        trial = x - (cdf(x, loc, scale, w) - q) / pdf(x, loc, scale, w)
        x = torch.where((trial >= lo) & (trial <= hi), trial, x)
    err = cdf(x.double(), loc.double(), scale.double(), w.double()) - q.double()
    return err.abs().max().item()


for dtype in (torch.float32, torch.float64):
    for spread in (1.0, 100.0, 1e4):
        runs = ((30, 0), (30, 1), (30, 2), (60, 0))
        errs = " ".join(f"{s}+{n}: {level_error(dtype, spread, s, n):.1e}" for s, n in runs)
        base = level_error(dtype, spread, 30, 0)
        match = {
            n: next((s for s in range(4, 31) if level_error(dtype, spread, s, n) <= base), None)
            for n in (1, 2)
        }
        print(dtype, spread, errs, "| steps matching 30, with 1 or 2 Newton:", match)
