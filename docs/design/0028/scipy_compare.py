"""scipy.stats.levy_stable against the mpmath references, and kleros on the same points.

scipy's default parameterisation is S1; the S0 point (alpha, beta, x) is the S1 point
x + beta tan(pi alpha / 2) (alpha != 1). Run with the default settings of scipy, then with
the two tolerances of its piecewise method set to 0, which the contract tests use.
"""

import json
import math
import sys
import time
import warnings

import numpy as np
import torch
from scipy.stats import levy_stable

from kleros.layers.heads import _stable as S

here = sys.argv[1] if len(sys.argv) > 1 else "results"
recs = json.load(open(f"{here}/grid_ref.json"))
recs = [r for r in recs if math.isfinite(r["lp"]) and r["a"] != 1]


def s1(r):
    return r["x"] + r["b"] * math.tan(math.pi * r["a"] / 2)


def run(exact):
    lp_err, tail_err, fails, t_lp, t_cdf = [], [], 0, 0.0, 0.0
    for r in recs:
        dist = levy_stable(r["a"], r["b"])
        if exact:
            dist.dist.piecewise_x_tol_near_zeta = 0.0
            dist.dist.piecewise_alpha_tol_near_one = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                t = time.perf_counter()
                lp = float(dist.logpdf(s1(r)))
                t_lp += time.perf_counter() - t
            except Exception:  # noqa: BLE001
                lp = math.nan
            if not math.isfinite(lp) and r["lp"] > -700:
                fails += 1
            else:
                lp_err.append(abs(lp - r["lp"]))
            if "cdf" in r and min(r["cdf"], r["sf"]) > 1e-300:
                try:
                    t = time.perf_counter()
                    F = float(dist.cdf(s1(r)))
                    t_cdf += time.perf_counter() - t
                except Exception:  # noqa: BLE001
                    F = math.nan
                small = min(r["cdf"], r["sf"])
                got = F if r["cdf"] < r["sf"] else 1 - F
                tail_err.append(abs(got - small) / small if math.isfinite(got) else math.inf)
    lp_err, tail_err = np.array(lp_err), np.array(tail_err)
    n = len(recs)
    return {
        "points": n,
        "logpdf_failed": fails,
        "logpdf_abs_err_median": float(np.median(lp_err)),
        "logpdf_share_err_above_1e-6": float((lp_err > 1e-6).mean()),
        "tail_points": int(len(tail_err)),
        "tail_share_rel_err_above_1e-6": float((tail_err > 1e-6).mean()),
        "ms_per_logpdf": 1e3 * t_lp / n,
        "ms_per_cdf": 1e3 * t_cdf / max(len(tail_err), 1),
    }


def ours():
    T = lambda k: torch.tensor([r[k] for r in recs], dtype=torch.float64)  # noqa: E731
    a, b, x = T("a"), T("b"), T("x")
    t = time.perf_counter()
    lp = S.standard_log_prob(a, b, x)
    dt = time.perf_counter() - t
    err = (lp - T("lp")).abs()
    C = [i for i, r in enumerate(recs) if "cdf" in r and min(r["cdf"], r["sf"]) > 1e-300]
    lo, up = S.standard_tails(a, b, x)
    small = torch.tensor([min(recs[i]["cdf"], recs[i]["sf"]) for i in C], dtype=torch.float64)
    got = torch.stack([lo[i] if recs[i]["cdf"] < recs[i]["sf"] else up[i] for i in C])
    rel = ((got - small) / small).abs()
    return {
        "points": len(recs),
        "logpdf_failed": int((~torch.isfinite(lp)).sum()),
        "logpdf_abs_err_median": float(err.median()),
        "logpdf_share_err_above_1e-6": float((err > 1e-6).double().mean()),
        "tail_points": len(C),
        "tail_share_rel_err_above_1e-6": float((rel > 1e-6).double().mean()),
        "ms_per_logpdf": 1e3 * dt / len(recs),
    }


out = {"scipy_default": run(False), "scipy_exact": run(True), "kleros_float64": ours()}
print(json.dumps(out, indent=2))
if len(sys.argv) > 2:
    json.dump(out, open(sys.argv[2], "w"), indent=2)
