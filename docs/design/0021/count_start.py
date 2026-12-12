"""Error, in counts, of the Cornish-Fisher start of the count quantiles (D6).

``python count_start.py`` prints the largest distance between the rounded Cornish-Fisher
quantile and SciPy's, for Poisson rates from 0.05 to 1e7 by band and range of levels,
and for negative binomials on a grid of means and concentrations.
"""

import numpy as np
from scipy import special, stats


def cornish_fisher(s, mean, sd, skew, exkurt):
    z = s + (s**2 - 1) * skew / 6 + (s**3 - 3 * s) * exkurt / 24
    return mean + sd * (z - (2 * s**3 - 5 * s) * skew**2 / 36)


q = np.concatenate([np.geomspace(1e-30, 0.5, 300), 1 - np.geomspace(1e-14, 0.5, 200)])
s = special.ndtri(q)
ranges = {
    "q in [1e-4, 1-1e-4]": (q >= 1e-4) & (q <= 1 - 1e-4),
    "q in [1e-12, 1-1e-12]": (q >= 1e-12) & (q <= 1 - 1e-12),
    "all": np.ones_like(q, bool),
}
worst: dict = {}
for lam in np.geomspace(0.05, 1e7, 4000):
    sd = np.sqrt(lam)
    est = np.floor(np.maximum(cornish_fisher(s, lam, sd, 1 / sd, 1 / lam), 0) + 0.5)
    err = np.abs(est - stats.poisson.ppf(q, lam))
    band = next(
        b for b, top in (("<0.5", 0.5), ("<5", 5), ("<1e3", 1e3), (">=1e3", np.inf)) if lam < top
    )
    for name, keep in ranges.items():
        worst[band, name] = max(worst.get((band, name), 0), err[keep].max())
for key, value in sorted(worst.items()):
    print("Poisson rate", *key, "worst", value)

levels = q[ranges["q in [1e-4, 1-1e-4]"]]
s4 = special.ndtri(levels)
for r in (0.05, 0.3, 1, 3, 10, 100):
    row = []
    for mu in (0.1, 1, 10, 100, 1e4):
        p = r / (r + mu)
        sd = np.sqrt(mu + mu**2 / r)
        skew, kurt = (2 - p) / np.sqrt(r * (1 - p)), 6 / r + p**2 / (r * (1 - p))
        est = np.floor(np.maximum(cornish_fisher(s4, mu, sd, skew, kurt), 0) + 0.5)
        err = np.abs(est - stats.nbinom.ppf(levels, r, p)).max()
        row.append(f"mu={mu:g}: {err:.0f} (sd {sd:.0f})")
    print(f"negative binomial r={r:g}", ", ".join(row))
