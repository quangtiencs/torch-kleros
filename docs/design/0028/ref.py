"""mpmath references for the S0 stable density and cdf (standard: scale 1, loc 0)."""
import mpmath as mp

mp.mp.dps = 30


def _setup(alpha, beta, x):
    a, b, x = mp.mpf(alpha), mp.mpf(beta), mp.mpf(x)
    return a, b, x


def _u_fn(a, b, x):
    """Return u(theta) = log(h V(theta)) for x > zeta (alpha != 1), and theta0."""
    eps = a - 1
    B = b * mp.tan(mp.pi * a / 2)
    th0 = mp.atan(B) / a
    def u(th):
        R = (x + B) * mp.cos(th) / (B * mp.cos(a * th) + mp.sin(a * th))
        return (a / eps) * mp.log(R) + mp.log((mp.cos(eps * th) - B * mp.sin(eps * th)) / mp.cos(th))
    return u, th0, B


def _e1(v):
    return mp.mpf(0) if v > 300 else mp.exp(v - mp.exp(v))


def _e0(v):
    return mp.mpf(0) if v > 300 else mp.exp(-mp.exp(v))


def _safe(g):
    def h(th):
        try:
            v = g(th)
        except (ZeroDivisionError, ValueError, TypeError):
            return mp.mpf(0)
        if isinstance(v, mp.mpc):
            return mp.mpf(0)  # rounding put theta outside the open interval
        return v
    return h


def _peak(u, lo, hi):
    # u is monotone in theta; find u = 0 by bisection in mp.
    ulo = u(lo + (hi - lo) * mp.mpf(10) ** -25)
    for _ in range(200):
        mid = (lo + hi) / 2
        um = u(mid)
        if (um > 0) == (ulo > 0):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _levels(u, lo, hi):
    pts = [lo]
    for lev in (-30, -8, -2, 0, 1.5, 3):
        # find theta with u = lev, if inside
        a_, b_ = lo, hi
        ua = u(a_ + (b_ - a_) * mp.mpf(10) ** -25)
        ub = u(b_ - (b_ - a_) * mp.mpf(10) ** -25)
        if not (min(ua, ub) < lev < max(ua, ub)):
            continue
        for _ in range(64):
            m = (a_ + b_) / 2
            if (u(m) > lev) == (ua > lev):
                a_ = m
            else:
                b_ = m
        pts.append((a_ + b_) / 2)
    pts.append(hi)
    return sorted(set(pts))


def pdf_pos(a, b, x):
    """Density for x > zeta, alpha != 1."""
    u, th0, B = _u_fn(a, b, x)
    lo, hi = -th0, mp.pi / 2
    pts = _levels(u, lo, hi)
    I = mp.quad(_safe(lambda th: _e1(u(th))), pts)
    return a / (mp.pi * abs(a - 1) * (x + B)) * I


def pdf(alpha, beta, x):
    a, b, x = _setup(alpha, beta, x)
    if a == 1:
        if b == 0:
            return 1 / (mp.pi * (1 + x * x))
        return pdf1(b, x)
    zeta = -b * mp.tan(mp.pi * a / 2)
    if x == zeta:
        th0 = mp.atan(b * mp.tan(mp.pi * a / 2)) / a
        return mp.gamma(1 + 1 / a) * mp.cos(th0) / (mp.pi * (1 + zeta**2) ** (1 / (2 * a)))
    if x > zeta:
        return pdf_pos(a, b, x)
    return pdf_pos(a, -b, -x)


def pdf1(b, x):
    """alpha = 1, beta != 0 (Nolan)."""
    if b < 0:
        return pdf1(-b, -x)
    def u(th):
        return (-mp.pi * x / (2 * b) + mp.log(2 / mp.pi * (mp.pi / 2 + b * th) / mp.cos(th))
                + (mp.pi / 2 + b * th) / b * mp.tan(th))
    lo, hi = -mp.pi / 2, mp.pi / 2
    pts = _levels(u, lo, hi)
    return mp.quad(_safe(lambda th: _e1(u(th))), pts) / (2 * b)


def cdf_pos(a, b, x):
    u, th0, B = _u_fn(a, b, x)
    lo, hi = -th0, mp.pi / 2
    pts = _levels(u, lo, hi)
    I = mp.quad(_safe(lambda th: _e0(u(th))), pts)
    c1 = (mp.pi / 2 - th0) / mp.pi if a < 1 else 1
    return c1 + mp.sign(1 - a) / mp.pi * I


def cdf(alpha, beta, x):
    a, b, x = _setup(alpha, beta, x)
    if a == 1:
        if b == 0:
            return mp.mpf(1) / 2 + mp.atan(x) / mp.pi
        raise NotImplementedError
    zeta = -b * mp.tan(mp.pi * a / 2)
    if x > zeta:
        return cdf_pos(a, b, x)
    return 1 - cdf_pos(a, -b, -x)


def pdf_cf(alpha, beta, x):
    """Characteristic-function inversion (S0), for cross-checks."""
    a, b, x = _setup(alpha, beta, x)
    if a == 1:
        w = lambda t: 2 / mp.pi * t * mp.log(t)  # tan(pi a/2)(t - t^a) limit
    else:
        T = mp.tan(mp.pi * a / 2)
        w = lambda t: T * (t - t**a)
    f = lambda t: mp.exp(-t**a) * mp.cos(x * t + b * w(t))
    return mp.quad(f, [0, 1, 5, 20, 60, mp.inf]) / mp.pi if True else None
