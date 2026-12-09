"""F: the information geometry of (scale, nu) and the accuracy of the formulas in proto.py.

F1: the asymptotic correlation of the estimates of log(scale) and nu, for the links A, B
and C, from the Fisher information by quadrature; and nu^4 I(nu). F2: the series of
``log_norm`` against mpmath, value and derivative. F3: float32 ``log_norm`` with and
without the series at large nu. F4: the gradient at t = 0 of the branch split of
``log(1 + t^2)`` that the design does not adopt.
"""

import json
import math
import sys

import mpmath as mp
import numpy as np
import torch
from proto import log_norm
from scipy import integrate, special, stats

mp.mp.dps = 40


def fisher(nu: float) -> np.ndarray:
    """Return the Fisher information of (log scale, nu) of one observation, scale 1."""

    def score(z: float) -> tuple[float, float]:
        a = 1 + z * z / nu
        s_phi = -1 + (nu + 1) * z * z / (nu * a)
        s_nu = 0.5 * (
            special.digamma((nu + 1) / 2)
            - special.digamma(nu / 2)
            - 1 / nu
            - math.log(a)
            + (nu + 1) * z * z / (nu * nu * a)
        )
        return s_phi, s_nu

    out = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            out[i, j] = integrate.quad(
                lambda z, i=i, j=j: score(z)[i] * score(z)[j] * stats.t.pdf(z, nu),
                -np.inf,
                np.inf,
                limit=400,
                epsabs=1e-14,
            )[0]
    return out


def correlation(info: np.ndarray, dlogg: float) -> float:
    """Correlation of the estimates after ``log scale = log s + log g(nu)``."""
    ipp = info[0, 0]
    ipn = info[0, 1] + info[0, 0] * dlogg
    inn = info[1, 1] + 2 * dlogg * info[0, 1] + dlogg**2 * info[0, 0]
    cov = np.linalg.inv(np.array([[ipp, ipn], [ipn, inn]]))
    return float(cov[0, 1] / math.sqrt(cov[0, 0] * cov[1, 1]))


def exact_log_norm(nu: mp.mpf) -> mp.mpf:
    """Return the normalising constant ``C(nu)`` in mpmath precision."""
    return mp.loggamma((nu + 1) / 2) - mp.loggamma(nu / 2) - mp.log(nu * mp.pi) / 2


def main(path: str) -> None:
    """Run F1 to F4 and write them to ``path``."""
    res: dict[str, object] = {}

    rows = []
    for nu in (2.2, 3.0, 5.0, 10.0, 30.0, 100.0):
        info = fisher(nu)
        rows.append(
            {
                "nu": nu,
                "nu4_info_nu": info[1, 1] * nu**4,
                "info_logscale_nu": info[0, 1],
                "closed_form": -2 / ((nu + 1) * (nu + 3)),
                "corr_A": correlation(info, 0.0),
                "corr_B": correlation(info, 1 / (nu * (nu - 2))),
                "corr_C": correlation(info, 1 / (nu * (nu + 1))),
            }
        )
    res["F1"] = rows

    f2 = []
    for nu in (20, 30, 50, 100, 1000):
        x = mp.mpf(nu)

        def series(v: mp.mpf) -> mp.mpf:
            return -mp.log(2 * mp.pi) / 2 - 1 / (4 * v) + 1 / (24 * v**3) - 1 / (20 * v**5)

        f2.append(
            {
                "nu": nu,
                "value_error": float(exact_log_norm(x) - series(x)),
                "derivative_error": float(mp.diff(exact_log_norm, x) - mp.diff(series, x)),
            }
        )
    res["F2"] = f2

    f3 = []
    for nu in (5.0, 19.9, 20.0, 100.0, 1000.0):
        exact = float(exact_log_norm(mp.mpf(nu)))
        exact_d = float(mp.diff(exact_log_norm, mp.mpf(nu)))
        entry: dict[str, float] = {"nu": nu}
        for name, fn in (
            (
                "direct",
                lambda v: (
                    torch.lgamma((v + 1) / 2) - torch.lgamma(v / 2) - 0.5 * torch.log(v * math.pi)
                ),
            ),
            ("proposed", log_norm),
        ):
            v = torch.tensor(nu, dtype=torch.float32, requires_grad=True)
            out = fn(v)
            out.backward()
            entry[f"{name}_value_error"] = float(out) - exact
            entry[f"{name}_grad_rel_error"] = (float(v.grad) - exact_d) / exact_d
        f3.append(entry)
    res["F3"] = f3

    t = torch.tensor([0.0, 0.5, 3.0], requires_grad=True)
    split = torch.where(t <= 1, torch.log1p(t * t), 2 * torch.log(t) + torch.log1p(t.pow(-2)))
    split.sum().backward()
    res["F4"] = {"t": [0.0, 0.5, 3.0], "grad": [float(g) for g in t.grad]}

    with open(path, "w") as f:
        json.dump(res, f, indent=1, allow_nan=True)
    print(json.dumps(res, indent=1, allow_nan=True))


if __name__ == "__main__":
    main(sys.argv[1])
