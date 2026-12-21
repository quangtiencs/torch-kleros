"""Design 0032, D5: the Zhang-Stephens estimator of the GPD against scipy's MLE.

The tails of the histogram are fitted to the N / K training targets beyond each outer
edge, about 62 for 4000 targets and 64 bins. This script draws 300 samples of each size
from a GPD of known shape xi (scale 1), fits the shape by both methods and prints their
bias and root mean squared error.

Zhang and Stephens (2009) average the profile likelihood over a fixed grid of the
parameter theta = -xi / sigma, with weights from the likelihood itself: no iteration, no
starting point, only sums of logs, so it runs in torch. Vehtari et al. use it in
Pareto-smoothed importance sampling.

[1] J. Zhang and M. A. Stephens. A new and efficient estimation method for the
    generalized Pareto distribution. Technometrics 51(3), 2009. doi:10.1198/tech.2009.08017

Usage, from the repository root::

    .venv/bin/python docs/design/0032/gpd_fit.py > docs/design/0032/results/gpd_fit.txt
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy import stats


def zhang_stephens(x: torch.Tensor) -> tuple[float, float]:
    """Return (xi, sigma) of a GPD fitted to the positive values ``x``."""
    x = torch.sort(x.double()).values
    n = len(x)
    m = 30 + int(math.sqrt(n))
    prior = 3.0
    j = torch.arange(1, m + 1, dtype=torch.float64)
    quarter = x[int(n / 4 + 0.5) - 1]
    theta = 1 / x[-1] + (1 - torch.sqrt(m / (j - 0.5))) / (prior * quarter)
    k = torch.log1p(-theta[:, None] * x[None, :]).mean(1)
    log_lik = n * (torch.log(-theta / k) - k - 1)
    weight = 1 / torch.exp(log_lik[None, :] - log_lik[:, None]).sum(1)
    theta_hat = (theta * weight).sum()
    xi = torch.log1p(-theta_hat * x).mean()
    return float(xi), float(-xi / theta_hat)


def main() -> None:
    """Print bias and RMSE of the shape for both estimators."""
    rng = np.random.default_rng(0)
    print("| xi | n | Zhang-Stephens bias | RMSE | MLE bias | RMSE |")
    print("|---|---|---|---|---|---|")
    for xi in (0.0, 0.2, 0.4, 0.6):
        for n in (30, 62, 250):
            zs, ml = [], []
            for _ in range(300):
                x = stats.genpareto.rvs(xi, scale=1.0, size=n, random_state=rng)
                zs.append(zhang_stephens(torch.tensor(x))[0])
                ml.append(stats.genpareto.fit(x, floc=0)[0])
            zs_a, ml_a = np.array(zs), np.array(ml)
            print(
                f"| {xi} | {n} | {zs_a.mean() - xi:+.3f} | {np.sqrt(((zs_a - xi) ** 2).mean()):.3f}"
                f" | {ml_a.mean() - xi:+.3f} | {np.sqrt(((ml_a - xi) ** 2).mean()):.3f} |"
            )


if __name__ == "__main__":
    main()
