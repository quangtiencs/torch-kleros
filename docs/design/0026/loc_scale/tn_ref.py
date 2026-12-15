"""High-precision references for the truncated normal CRPS (mpmath).

``ref`` evaluates the published closed form with tail probabilities at 80 digits, which
absorbs its cancellation; ``quad`` integrates the definition ``int (F - 1{x >= y})^2``
directly, to check ``ref`` itself on a subset of rows.
"""

import mpmath as mp

mp.mp.dps = 80


def _oriented(lo, hi, loc, scale, y):
    lo = mp.mpf(lo) if lo is not None else -mp.inf
    hi = mp.mpf(hi) if hi is not None else mp.inf
    loc, scale, y = mp.mpf(loc), mp.mpf(scale), mp.mpf(y)
    yc = min(max(y, lo), hi)
    alpha = (lo - loc) / scale if lo != -mp.inf else -mp.inf
    beta = (hi - loc) / scale if hi != mp.inf else mp.inf
    z = (yc - loc) / scale
    if alpha + beta < 0 or (alpha == -mp.inf and beta != mp.inf):
        alpha, beta, z = -beta, -alpha, -z
    return alpha, beta, z, scale, abs(y - yc)


def _sf(t):
    return mp.ncdf(-t) if t != mp.inf else mp.mpf(0)


def ref(lo, hi, loc, scale, y) -> float:
    a, b, z, scale, out = _oriented(lo, hi, loc, scale, y)
    sa, sb, sz = _sf(a), _sf(b), _sf(z)
    zm = sa - sb
    two_g = (sa + sb - 2 * sz) / zm
    s2 = _sf(mp.sqrt(2) * a) - (_sf(mp.sqrt(2) * b) if b != mp.inf else 0)
    std = z * two_g + 2 * mp.npdf(z) / zm - s2 / (mp.sqrt(mp.pi) * zm * zm)
    return float(scale * std + out)


def cdf(lo, hi, loc, scale, y) -> float:
    """``F(y)`` in the original orientation."""
    a, b, z, _, _ = _oriented(lo, hi, loc, scale, y)
    sa, sb, sz = _sf(a), _sf(b), _sf(z)
    lo_ = -mp.inf if lo is None else mp.mpf(lo)
    hi_ = mp.inf if hi is None else mp.mpf(hi)
    alpha = (lo_ - mp.mpf(loc)) / mp.mpf(scale)
    beta = (hi_ - mp.mpf(loc)) / mp.mpf(scale)
    mirrored = alpha + beta < 0 or (lo is None)
    f = (sa - sz) / (sa - sb)
    return float(1 - f if mirrored else f)


def quad(lo, hi, loc, scale, y) -> float:
    """The definition, integrated piece by piece in ``u = t - alpha`` (oriented)."""
    a, b, z, scale, out = _oriented(lo, hi, loc, scale, y)
    sa, sb = _sf(a), _sf(b)
    zm = sa - sb
    rate = max(a, mp.mpf(0)) + 1

    def g(t):
        return (sa - _sf(t)) / zm

    top = b if b != mp.inf else a + 80 / rate + 15
    pts = sorted({a, z, top} | {a + k / rate for k in (0.1, 0.3, 1, 3, 10, 30) if a + k / rate < top})
    total = mp.mpf(0)
    for x0, x1 in zip(pts[:-1], pts[1:]):
        if x1 <= z:
            total += mp.quad(lambda t: g(t) ** 2, [x0, x1])
        else:
            total += mp.quad(lambda t: (1 - g(t)) ** 2, [x0, x1])
    return float(scale * total + out)
