"""The gradients of ``_math.betainc`` in ``a``, ``b`` and ``x`` against references (design 0043).

Run from the repository: ``.venv/bin/python docs/design/0043/grad.py``, the output in
``docs/design/0043/results/grad.txt``.

Per method (the series, ``bfrac``, ``bgrat``, Paulson's approximation) and dtype, at points
from the bulk to levels of 1e-8 in both tails: the error of autograd's ``dI/da``, ``dI/db``
and ``dI/dx`` against mpmath (30 digits; ``mpmath.diff`` for the shapes, the density for
``x``), or against central differences of scipy's ``betainc`` where mpmath does not
converge (shapes of 1e5 to 1e7, and some points of shapes 1e3 to 1e5). Relative where
``I <= 1/2``, the side ``betainc`` keeps relative; above, relative to
``max(1, |gradient|)``.

Inputs are rounded to the dtype first. ``x`` and ``y`` are separate leaves, the upper
tail made from ``y`` itself, and ``dI/dx`` is ``dI/dx - dI/dy``; the reference is taken at
``x + y = 1`` from the side ``betainc`` reads (``x`` up to 1/2, ``y`` above): rounded
separately to float32, the pair moves the density of ``Beta(5e6, 7e6)`` by 45 %.
"""

import numpy as np
import mpmath
import torch
from scipy import special

from kleros import _math

F64, F32 = torch.float64, torch.float32


def _lu(rng, lo, hi, n):
    return np.exp(rng.uniform(np.log(lo), np.log(hi), n))


def _regions(rng, n):
    a, b = _lu(rng, 1e-3, 1e3, n), _lu(rng, 1e-3, 1, n)
    swap = rng.random(n) < 0.5
    a[swap], b[swap] = b[swap].copy(), a[swap].copy()
    big = _lu(rng, 2e3, 1e5, 4 * n)
    big_a, big_b = big[: 2 * n], big[2 * n :]
    near = big_a * big_b / (big_a + big_b) > 1000
    return {
        "series (min(a, b) < 1)": (a, b, False),
        "bfrac (a, b in [1, 3e3])": (_lu(rng, 1, 3e3, n), _lu(rng, 1, 3e3, n), False),
        "bgrat (b < 1, a in [8, 1e5], x > 1/2)": (_lu(rng, 8, 1e5, n), _lu(rng, 1e-3, 0.99, n), True),
        "Paulson (a, b in [1e5, 1e7])": (_lu(rng, 1e5, 1e7, n), _lu(rng, 1e5, 1e7, n), False),
        "h in [1e3, 5e4] (Paulson in float32)": (big_a[near][:n], big_b[near][:n], False),
    }


def _points(rng, a, b, lower_only):
    n = len(a)
    level = _lu(rng, 1e-8, 0.5, n)
    upper = (rng.random(n) < 0.5) & (not lower_only)
    x = special.betaincinv(a, b, level)
    y_upper = special.betaincinv(b, a, level)  # the upper tail, from y itself
    x, y = np.where(upper, 1 - y_upper, x), np.where(upper, y_upper, 1 - x)
    keep = x > 0.5 if lower_only else np.ones(n, dtype=bool)
    return a[keep], b[keep], x[keep], y[keep]


def _mp_value(a, b, x, y):
    return mpmath.betainc(a, b, 0, x if x <= 0.5 else 1 - y, regularized=True)


def _ref_mp(a, b, x, y):
    with mpmath.workdps(30 + int(max(0, -np.log10(max(min(x, y), 1e-300))))):
        ma, mb, mx, my = (mpmath.mpf(v) for v in (a, b, x, y))
        try:
            value = _mp_value(ma, mb, mx, my)
            da = mpmath.diff(lambda t: _mp_value(t, mb, mx, my), ma)
            db = mpmath.diff(lambda t: _mp_value(ma, t, mx, my), mb)
        except (mpmath.libmp.NoConvergence, ValueError):
            # mpmath's series does not converge for some large shapes: scipy there.
            return _ref_fd(a, b, x, y)
        log_dx = (ma - 1) * mpmath.log(mx) + (mb - 1) * mpmath.log(my)
        log_dx -= mpmath.log(mpmath.beta(ma, mb))
        return float(value), float(da), float(db), float(mpmath.exp(log_dx))


def _ref_fd(a, b, x, y):
    h = 1e-5
    da = (special.betainc(a * (1 + h), b, x) - special.betainc(a * (1 - h), b, x)) / (2 * h * a)
    db = (special.betainc(a, b * (1 + h), x) - special.betainc(a, b * (1 - h), x)) / (2 * h * b)
    dx = np.exp((a - 1) * np.log(x) + (b - 1) * np.log(y) - special.betaln(a, b))
    return special.betainc(a, b, x), da, db, dx


def main(n=100):
    print(f"torch {torch.__version__}")
    rng = np.random.default_rng(0)
    for name, (a0, b0, lower_only) in _regions(rng, n).items():
        a0, b0, x0, y0 = _points(rng, a0, b0, lower_only)
        for dtype in (F64, F32):
            a, b, x, y = (torch.tensor(v, dtype=dtype).double().numpy() for v in (a0, b0, x0, y0))
            ok = np.minimum(x, y) >= torch.finfo(dtype).tiny * 1e3
            a, b, x, y = a[ok], b[ok], x[ok], y[ok]
            xr, yr = np.where(x <= 0.5, x, 1 - y), np.where(x <= 0.5, 1 - x, y)
            ref_of = _ref_fd if name.startswith("Paulson") else _ref_mp
            ref = np.array([ref_of(*t) for t in zip(a, b, xr, yr, strict=True)])
            leaves = [torch.tensor(v, dtype=dtype, requires_grad=True) for v in (a, b, x, y)]
            value = _math.betainc(*leaves)
            ga, gb, gx, gy = (g.double().numpy() for g in torch.autograd.grad(value.sum(), leaves))
            finite = all(np.isfinite(g).all() for g in (ga, gb, gx, gy))
            low = ref[:, 0] <= 0.5
            tiny = 1e-280 if dtype == F64 else 1e-30
            cells = []
            for k, g, r in (("da", ga, ref[:, 1]), ("db", gb, ref[:, 2]), ("dx", gx - gy, ref[:, 3])):
                use = np.isfinite(r) & (np.abs(r) > tiny)
                rel = np.abs(g - r) / np.abs(np.where(use, r, 1))
                scaled = np.abs(g - r) / np.maximum(1, np.abs(np.where(use, r, 1)))
                below = rel[use & low].max() if (use & low).any() else np.nan
                above = scaled[use & ~low].max() if (use & ~low).any() else np.nan
                cells.append(f"{k} {below:.0e} / {above:.0e}")
            print(f"{name:38s} {str(dtype)[6:]:7s} n={len(a):3d} finite {finite}: "
                  + ", ".join(cells), flush=True)
    print("Each cell: relative error where I <= 1/2 / error relative to max(1, |gradient|) above.")


if __name__ == "__main__":
    main()
