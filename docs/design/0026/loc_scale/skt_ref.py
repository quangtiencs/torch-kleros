"""mpmath reference of the two-piece Student's t CRPS: quadrature of the definition."""

import mpmath as mp

mp.mp.dps = 30


def t_lower(a, nu):
    """``T(-a)`` for ``a >= 0``: ``I_{nu / (nu + a^2)}(nu / 2, 1/2) / 2``."""
    x = nu / (nu + a * a)
    return mp.betainc(nu / 2, mp.mpf(1) / 2, 0, x, regularized=True) / 2


def cdf_std(z, g, nu):
    p = 1 / (1 + g * g)
    if z < 0:
        return 2 * p * t_lower(-g * z, nu)
    return 1 - 2 * (1 - p) * t_lower(z / g, nu)


def crps(loc, scale, g, y, nu) -> float:
    loc, scale, g, y, nu = (mp.mpf(v) for v in (loc, scale, g, y, nu))
    z0 = (y - loc) / scale

    def lower(z):
        return cdf_std(z, g, nu) ** 2

    def upper(z):
        return (1 - cdf_std(z, g, nu)) ** 2

    spread = max(g, 1 / g)
    pts_lo = sorted({min(z0, 0), min(z0, 0) - spread, min(z0, 0) - 10 * spread, min(z0, 0) - 100 * spread})
    pts_hi = sorted({max(z0, 0), max(z0, 0) + spread, max(z0, 0) + 10 * spread, max(z0, 0) + 100 * spread})
    total = mp.mpf(0)
    # below z0: F^2, from -inf; above: (1 - F)^2, to +inf; between 0 and z0 the side of z0
    total += mp.quad(lower, [-mp.inf] + [t for t in pts_lo if t <= z0])
    if z0 > 0:
        total += mp.quad(lower, [0, z0])
        total += mp.quad(upper, [z0] + [t for t in pts_hi if t > z0] + [mp.inf])
    else:
        total += mp.quad(upper, [z0, 0] + pts_hi[1:] + [mp.inf])
    return float(scale * total)
