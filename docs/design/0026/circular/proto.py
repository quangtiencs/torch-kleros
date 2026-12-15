"""Draft design 0026: the circular CRPS of IndependentVonMises, a centred form.

The score (Grimit, Gneiting, Berrocal and Johnson, 2006) is

    CRPS_c(F, y) = E d(X, y) - E d(X, X') / 2,   d the arc distance in [0, pi],

for X, X' independent with distribution F. For F = VonMises(loc, kappa) this file has

- ``crps_centred(loc, kappa, y)``: the form proposed for the library (NOTES.md, part 2):
  below ``SWITCH`` a Fourier series written as a sum of non-negative terms, above it a
  large-concentration expansion in the variable ``sin(theta / 2)``;
- ``crps_direct(loc, kappa, y, terms)``: the uncentred Fourier series
  ``pi/4 - (4/pi) sum_odd (A_n cos(n delta) - A_n^2 / 2) / n^2`` with as many terms as
  the concentration needs, the form one writes down from the definition;
- mpmath references and the measurement (``python proto.py``), which prints the tables of
  NOTES.md, part 4.

Not library code. It imports ``kleros`` only for the head's ``nll`` (cost) and ``ndtr``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
import time
from fractions import Fraction

import mpmath as mp
import numpy as np
import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).parents[3] / "src"))
import kleros  # noqa: E402
from kleros import _math  # noqa: E402

F64, F32 = torch.float64, torch.float32
PI = math.pi

# ---------------------------------------------------------------------------- constants

SWITCH = 50.0  # the switch of the head's cdf (_math.VONMISES_SWITCH)
TERMS = 52  # Bessel ratios of the backward recurrence below the switch (_math.VONMISES_TERMS)
ORDER = 8  # terms of each large-concentration expansion

# T = sum over odd n > TERMS of 1 / n^2: the series beyond TERMS where A_n is negligible.
_ODD = list(range(1, TERMS + 1, 2))
TAIL = float(mp.pi**2 / 8 - mp.fsum(mp.mpf(1) / (n * n) for n in _ODD))


def _dfact(n: int) -> int:
    return math.prod(range(n, 0, -2)) if n > 0 else 1


# i0e(k) sqrt(2 pi k) ~ C(k) = sum_m c_m / (8k)^m, c_m = ((2m-1)!!)^2 / m!.
C_I0 = [Fraction(_dfact(2 * m - 1) ** 2, math.factorial(m)) for m in range(ORDER)]
# beta_j = binom(2j, j) / 4^j, the coefficients of (1 - s^2)^(-1/2).
BETA = [Fraction(math.comb(2 * j, j), 4**j) for j in range(ORDER)]
# m_k = 4^k (k-1)! / (k binom(2k, k)): theta d theta = sum_k 2 m_k (2s)^(2k-1) ... (part 2).
M_COEF = [Fraction(4**k * math.factorial(k - 1), k * math.comb(2 * k, k)) for k in range(1, ORDER + 1)]
# R(e) with D = E d(X, X') / 2 = R(1/k) / sqrt(pi k); from derive.py (sympy, exact).
R_COEF = [
    Fraction(1),
    Fraction(11, 48),
    Fraction(509, 2560),
    Fraction(16277, 57344),
    Fraction(865969, 1572864),
    Fraction(123474557, 92274688),
    Fraction(13603962985, 3489660928),
    Fraction(56838845067, 4294967296),
    Fraction(479571447557699, 9345848836096),
]


def _gamma_half_ratio(j: int, i: int) -> float:
    """Return Gamma(j + 1/2) / Gamma(i + 3/2) for i < j, a product of half-integers."""
    return math.prod(r + 0.5 for r in range(i + 1, j))


# Q(b) = Phi(-z) + exp(-x) / (2 sqrt(pi) C) sum_{j>=1} beta_j sum_{i<j} g_ji sqrt(x) u^i e^(j-i)
Q_COEF = [
    [float(BETA[j]) * _gamma_half_ratio(j, i) for i in range(j)] for j in range(ORDER)
]

# ---------------------------------------------------------------------------- the score


TINY = 1e-18


def _split(k: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    small = k < SWITCH
    ks = torch.where(small, k, torch.ones_like(k))
    ks = torch.where(ks > TINY, ks, torch.full_like(ks, TINY))
    kb = torch.where(small, torch.full_like(k, SWITCH), k)
    return small, ks, kb


def _log_bessel_ratios(k: Tensor, terms: int) -> Tensor:
    """Return log A_n, A_n = I_n(k) / I_0(k), for n = 1..terms (trailing dim).

    The backward recurrence r_n = I_n / I_(n-1) = 1 / (2n / k + r_(n+1)), started at
    r = 0 beyond ``terms`` (as _math._bessel_ratios), then log A_n = cumsum(log r_n):
    three operations per step, the logarithm and the sum once on the stacked ratios.
    """
    if GAP_RECURRENCE:
        return _log_bessel_ratios_gap(k, terms)
    # 1 / (2n/k + r), not k / (2n + k r): in the second, autograd forms dr/dk as
    # u - k u^2 r_(n+1) with u = 1 / (2n + k r_(n+1)), which cancels where r is close to 1
    # (3e-6 of the gradient in kappa at kappa = 50 in float32); the first gives 2n r^2 / k^2
    # directly. The derivative of 1/k overflows float32 below k = 1e-19: _split floors k at
    # TINY, where the score is pi/4 to every float digit and its gradient in log k below 1e-18.
    inv = 2 / k
    r = torch.zeros_like(k)
    ratios = []
    for n in range(terms, 0, -1):
        r = 1 / (n * inv + r)
        ratios.append(r)
    return torch.cumsum(torch.log(torch.stack(ratios[::-1], -1)), -1)


# The variant measured first: a second recurrence for s_n = 1 - r_n, so that log r_n keeps
# its relative accuracy where r_n is close to 1. Twice the cost, no gain (NOTES.md, part 4).
GAP_RECURRENCE = False


def _log_bessel_ratios_gap(k: Tensor, terms: int) -> Tensor:
    r = torch.zeros_like(k)
    gap = torch.ones_like(k)
    logs = []
    for n in range(terms, 0, -1):
        c = 2 * n / k
        r = 1 / (c + r)
        gap = (c - gap) / (c + 1 - gap)
        safe_r = torch.where(r < 0.5, r, torch.ones_like(r))
        safe_g = torch.where(r < 0.5, torch.zeros_like(gap), gap)
        logs.append(torch.where(r < 0.5, torch.log(safe_r), torch.log1p(-safe_g)))
    return torch.cumsum(torch.stack(logs[::-1], -1), -1)


def _fourier(ks: Tensor, a: Tensor) -> Tensor:
    """(4/pi) [sum_{odd n <= TERMS} (1/2 (1 - A_n)^2 + 2 A_n sin^2(n a / 2)) / n^2 + T / 2]."""
    log_a = _log_bessel_ratios(ks, TERMS)[..., 0::2]  # odd n
    n = torch.tensor(_ODD, dtype=ks.dtype, device=ks.device)
    amp = torch.exp(log_a)
    # 1 - A_n. torch.expm1's backward is grad * (result + 1), which cancels in float32 for
    # A_n small (6 % error at A_1 = 5e-7); there 1 - A_n itself does not cancel.
    gap = torch.where(log_a < -0.5, 1 - amp, -torch.expm1(log_a))
    half = torch.sin(a[..., None] * n / 2)
    terms = (0.5 * gap * gap + 2 * amp * half * half) / (n * n)
    return (4 / PI) * (terms.sum(-1) + 0.5 * TAIL)


def _horner(coeffs: list[float], t: Tensor) -> Tensor:
    out = torch.zeros_like(t)
    for c in reversed(coeffs):
        out = c + t * out
    return out


def _large(kb: Tensor, a: Tensor) -> Tensor:
    """g(a) - D(k) for k >= SWITCH, from the expansions in s = sin(theta / 2) (NOTES.md)."""
    # b = min(a, pi - a) in [0, pi/2]; above pi/2, d(theta, a) = pi - d(theta, a - pi).
    flip = a > PI / 2
    # pi - a with pi in two parts: PI_HI - a is exact for a in [pi/2, pi] (Sterbenz), so
    # b keeps its relative accuracy near the antipode (a float32 pi is 8.7e-8 off).
    pi_hi = torch.tensor(PI, dtype=a.dtype)
    pi_lo = float(mp.pi - mp.mpf(float(pi_hi)))
    b = torch.where(flip, (pi_hi - a) + pi_lo, a)
    sb = torch.sin(b / 2)
    u = sb * sb  # x / (2k), at most 1/2
    z = 2 * torch.sqrt(kb) * sb  # sqrt(2x)
    x = 0.5 * z * z
    e = 0.5 / kb  # 1 / (2k)
    c_norm = _horner([float(c) / 8**m for m, c in enumerate(C_I0)], 1 / kb)
    ex = torch.exp(-x)
    # M1 = E[Theta 1{Theta > b}] = exp(-x) sqrt(k / 2pi) / C sum_j u^j / j! e sum_l m_{j+1+l} e^l
    poly_m = torch.zeros_like(kb)
    for j in range(ORDER - 1, -1, -1):
        inner = _horner([float(M_COEF[j + l]) for l in range(ORDER - j)], e)
        poly_m = inner * e / math.factorial(j) + u * poly_m
    m1 = ex * torch.sqrt(kb / (2 * PI)) / c_norm * poly_m
    # Q = P(Theta > b) = Phi(-z) + exp(-x) sqrt(x) / (2 sqrt(pi) C) sum_{i} u^i sum_{j>i} ...
    poly_q = torch.zeros_like(kb)
    for i in range(ORDER - 2, -1, -1):
        inner = _horner([Q_COEF[j][i] for j in range(i + 1, ORDER)], e)
        poly_q = inner * e + u * poly_q
    q = _math.ndtr(-z) + ex * (z / math.sqrt(2)) / (2 * math.sqrt(PI) * c_norm) * poly_q
    g_b = b * (1 - 2 * q) + 2 * m1  # E|Theta - b|, exact but for exp(-k)
    g = torch.where(flip, PI - g_b, g_b)
    d = _horner([float(r) for r in R_COEF], 1 / kb) / (math.sqrt(PI) * torch.sqrt(kb))
    return g - d


def crps_centred(loc: Tensor, kappa: Tensor, y: Tensor) -> Tensor:
    """The circular CRPS of VonMises(loc, kappa) at y, in radians; the proposed form."""
    dtype = torch.promote_types(loc.dtype, F32)
    loc, kappa, y = loc.to(dtype), kappa.to(dtype), y.to(dtype)
    a = _math.wrap_angle(y - loc).abs()  # in [0, pi]
    small, ks, kb = _split(kappa)
    return torch.where(small, _fourier(ks, a), _large(kb, a))


def crps_direct(loc: Tensor, kappa: Tensor, y: Tensor, terms: int) -> Tensor:
    """pi/4 - (4/pi) sum_{odd n} (A_n cos(n delta) - A_n^2 / 2) / n^2: the uncentred series.

    A_n from the plain backward recurrence and products, as one writes it from the
    definition; ``terms`` must grow like sqrt(kappa) (A_n ~ exp(-n^2 / (2 kappa))).
    """
    delta = y - loc
    r = torch.zeros_like(kappa)
    ratios = []
    for n in range(terms, 0, -1):
        r = 1 / (2 * n / kappa + r)
        ratios.append(r)
    amp = torch.cumprod(torch.stack(ratios[::-1], -1), -1)[..., 0::2]
    n = torch.arange(1, terms + 1, 2, dtype=kappa.dtype)
    s = ((amp * torch.cos(n * delta[..., None]) - 0.5 * amp * amp) / (n * n)).sum(-1)
    return PI / 4 - (4 / PI) * s


# ---------------------------------------------------------------------------- references

mp.mp.dps = 40


def _mp_density(kappa: mp.mpf):
    i0e = mp.besseli(0, kappa) * mp.exp(-kappa)

    def f(t):
        return mp.exp(-2 * kappa * mp.sin(t / 2) ** 2) / (2 * mp.pi * i0e)

    return f


def _breaks(kappa: mp.mpf, extra: list) -> list:
    sig = 1 / mp.sqrt(kappa)
    pts = {mp.mpf(0)}
    for m in (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64):
        if m * sig < mp.pi:
            pts.update({m * sig, -m * sig})
    for p in extra:
        if -mp.pi < p < mp.pi:
            pts.add(p)
    return [-mp.pi] + sorted(pts) + [mp.pi]


def mp_expected_distance(kappa: float, delta: float) -> mp.mpf:
    """E d(Theta, delta), Theta ~ VonMises(0, kappa), by quadrature on (-pi, pi]."""
    k, dl = mp.mpf(kappa), mp.mpf(delta)
    dl = dl - 2 * mp.pi * mp.floor((dl + mp.pi) / (2 * mp.pi))
    f = _mp_density(k)

    def dist(t):
        v = abs(t - dl)
        return min(v, 2 * mp.pi - v)

    other = dl - mp.pi if dl > 0 else dl + mp.pi
    return mp.quad(lambda t: dist(t) * f(t), _breaks(k, [dl, other]))


def mp_mean_pair_distance(kappa: float) -> mp.mpf:
    """E d(X, X') = (1/pi) int_0^pi psi I0(2k cos(psi/2)) / I0(k)^2 d psi (NOTES.md, 2.3)."""
    k = mp.mpf(kappa)
    den = mp.besseli(0, k) ** 2

    def g(p):
        return p * mp.besseli(0, 2 * k * mp.cos(p / 2)) / den

    sig = mp.sqrt(2 / k)
    pts = [mp.mpf(0)] + [m * sig for m in (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64) if m * sig < mp.pi]
    return mp.quad(g, pts + [mp.pi]) / mp.pi


def mp_crps(kappa: float, delta: float) -> mp.mpf:
    return mp_expected_distance(kappa, delta) - mp_mean_pair_distance(kappa) / 2


def mp_behind(kappa: float, delta: float) -> mp.mpf:
    """P(Theta in (delta - pi, delta)): d CRPS / d y = 2 P - 1."""
    k, dl = mp.mpf(kappa), mp.mpf(delta)
    dl = dl - 2 * mp.pi * mp.floor((dl + mp.pi) / (2 * mp.pi))
    f = _mp_density(k)
    pts = [p for p in _breaks(k, []) if dl - mp.pi < p < dl]
    return mp.quad(f, [dl - mp.pi] + pts + [dl])


def mp_fourier_crps(kappa: float, delta: float, terms: int = 400) -> mp.mpf:
    k, dl = mp.mpf(kappa), mp.mpf(delta)
    i0 = mp.besseli(0, k)
    s = mp.mpf(0)
    for n in range(1, terms, 2):
        a = mp.besseli(n, k) / i0
        s += (a * mp.cos(n * dl) - a * a / 2) / n**2
    return mp.pi / 4 - 4 / mp.pi * s


# ---------------------------------------------------------------------------- measurement


def circ_std(kappa: float) -> float:
    a = mp.besseli(1, kappa) / mp.besseli(0, kappa)
    return float(mp.sqrt(-2 * mp.log(a)))


KAPPAS = [1e-6, 1e-3, 0.1, 1.0, 5.0, 20.0, 49.0, 49.99, 50.0, 51.0, 200.0, 1e3, 1e4, 1e5, 1e6]


def delta_grid(kappa: float) -> list[tuple[str, float]]:
    """Targets relative to the mean direction, in units of the circular spread."""
    sd = min(circ_std(kappa), PI)
    rows = [("mean", 0.0)]
    for m in (0.1, 1.0, 3.0, 10.0, 1000.0):
        if m * sd < PI:
            rows.append((f"{m:g} sd", m * sd))
    rows += [
        ("pi/2", PI / 2),
        ("opposite - 1 sd", PI - min(sd, 1.0)),
        ("opposite", PI),
    ]
    return rows


def section(title: str) -> None:
    print()
    print("=" * len(title))
    print(title)
    print("=" * len(title))


def part_r() -> None:
    section("R. float64 against mpmath quadrature of E d(X, y) - E d(X, X') / 2")
    # The identity for E d(X, X') against the Fourier series and a double integral.
    for k in (0.3, 2.0, 30.0):
        four = mp.pi / 2 - 4 / mp.pi * mp.fsum(
            (mp.besseli(n, k) / mp.besseli(0, k)) ** 2 / n**2 for n in range(1, 400, 2)
        )
        print(f"E d(X,X') at kappa={k}: I0 identity {mp.nstr(mp_mean_pair_distance(k), 20)}"
              f"  Fourier {mp.nstr(four, 20)}")
    k = mp.mpf(2)
    f = _mp_density(k)
    mp.mp.dps = 20
    # The double integral as an outer quadrature of the inner one, which splits at the kinks.
    dbl = mp.quad(lambda t: f(t) * mp_expected_distance(2.0, t), [-mp.pi, -1, 0, 1, mp.pi])
    mp.mp.dps = 40
    print(f"E d(X,X') at kappa=2: double quadrature {mp.nstr(dbl, 18)}")
    worst = 0.0
    print(f"{'kappa':>8} {'target':>16} {'reference':>22} {'float64 rel. error':>20}")
    for kappa in KAPPAS:
        for name, dl in delta_grid(kappa):
            for sign in (1, -1):
                ref = mp_crps(kappa, sign * dl)
                got = float(crps_centred(torch.tensor(0.0, dtype=F64), torch.tensor(kappa, dtype=F64),
                                         torch.tensor(sign * dl, dtype=F64)))
                err = abs(got - float(ref)) / max(float(ref), 1e-3 * circ_std(kappa))
                worst = max(worst, err)
                if sign == 1:
                    print(f"{kappa:8.3g} {name:>16} {mp.nstr(ref, 15):>22} {err:20.2e}")
    print(f"largest relative error, float64 form against quadrature: {worst:.2e}")
    # Across the cut and with many turns: y = loc + delta + 2 pi m, loc away from 0.
    worst = 0.0
    for kappa in (3.0, 500.0):
        for loc in (2.5, -3.1, 40.0):
            for dl in (PI - 1e-3, -PI + 1e-3, 0.3):
                for m in (-2, 0, 3):
                    y = loc + dl + 2 * PI * m
                    ref = mp_crps(kappa, dl)
                    got = float(crps_centred(torch.tensor(loc, dtype=F64), torch.tensor(kappa, dtype=F64),
                                             torch.tensor(y, dtype=F64)))
                    worst = max(worst, abs(got - float(ref)) / max(float(ref), 1e-3 * circ_std(kappa)))
    print(f"targets across the cut and several turns away (float64): {worst:.2e}")


def grid(kappa: float, n_random: int = 2000, seed: int = 0):
    """loc, kappa, y rows and their category: 0 if |y - loc| <= pi/2, 1 if pi/2 < |y - loc|
    <= pi (the half around the antipode), 2 if y is a turn away from loc.

    The named targets of delta_grid at four loc, on both sides, 0 and +-1 turn away; and
    random rows: loc uniform, y - loc normal with 0.1 to 10 circular spreads, or uniform.
    """
    rng = np.random.default_rng(seed)
    sd = min(circ_std(kappa), PI)
    locs, ys, near = [], [], []
    for loc in (0.0, 1.0, -3.0, PI - 1e-4):
        for _, dl in delta_grid(kappa):
            for sign in (1, -1):
                for turns in (0, 1, -1):
                    locs.append(loc)
                    ys.append(loc + sign * dl + 2 * PI * turns)
                    near.append(2 if turns else int(dl > PI / 2))
    loc_r = rng.uniform(-PI, PI, n_random)
    dl_r = np.concatenate([
        rng.standard_normal(n_random // 2) * sd * rng.choice([0.1, 1, 3, 10], n_random // 2),
        rng.uniform(-PI, PI, n_random - n_random // 2),
    ])
    dl_r = (dl_r + PI) % (2 * PI) - PI
    locs += list(loc_r)
    ys += list(loc_r + dl_r)
    near += list((np.abs(dl_r) > PI / 2).astype(int))
    loc = np.array(locs)
    y = np.array(ys)
    return loc, np.full_like(loc, kappa), y, torch.tensor(near)


def rel_err(a: Tensor, b: Tensor, kappa: float) -> Tensor:
    return (a.double() - b).abs() / torch.clamp(b.abs(), min=1e-3 * circ_std(kappa))


def direct_terms(kappa: float) -> int:
    return int(min(8 * math.sqrt(kappa) + 60, 20000)) // 2 * 2


def part_p() -> None:
    section("P. float32 against float64 on the same float32-rounded inputs")
    print("error relative to max(score, 1e-3 circular sd). Rows (2168 per kappa) in three groups:")
    print("'mean': |y - loc| <= pi/2; 'anti': pi/2 < |y - loc| <= pi, the half around the")
    print("antipode; 'turn': y one turn away from loc (112 named rows). log_prob: the absolute")
    print("error in nats of the head's log_prob, float32 against float64, on the 'turn' rows")
    head = kleros.layers.IndependentVonMises()
    print(f"{'kappa':>8} {'circ sd':>8} | {'centred, float32':^29} {'lp turn':>8} {'nonf':>4} {'neg':>3}"
          f" | {'direct, float32':^29} {'f64':>8} {'neg':>3} {'terms':>5}")
    print(f"{'':>8} {'':>8} | {'mean':>9} {'anti':>9} {'turn':>9} {'':>8} {'':>4} {'':>3}"
          f" | {'mean':>9} {'anti':>9} {'turn':>9} {'mean':>8} {'':>3} {'':>5}")
    for kappa in KAPPAS:
        loc, kap, y, cat = grid(kappa)
        l32 = torch.tensor(loc, dtype=F32)
        k32 = torch.tensor(kap, dtype=F32)
        y32 = torch.tensor(y, dtype=F32)
        ref = crps_centred(l32.double(), k32.double(), y32.double())
        got = crps_centred(l32, k32, y32)
        e = rel_err(got, ref, kappa)
        lp32 = head.log_prob({"loc": l32, "concentration": k32}, y32)
        lp64 = head.log_prob({"loc": l32.double(), "concentration": k32.double()}, y32.double())
        elp = (lp32.double() - lp64).abs()
        terms = direct_terms(kappa)
        if kappa <= 1e5:
            d32 = crps_direct(l32, k32, y32, terms)
            d64 = crps_direct(l32.double(), k32.double(), y32.double(), terms)
            ed32 = rel_err(d32, ref, kappa)
            ed64 = rel_err(d64, ref, kappa)
            neg_d = int((d32 < 0).sum())
            dtxt = (" ".join(f"{ed32[cat == c].max().item():9.2e}" for c in range(3))
                    + f" {ed64[cat == 0].max().item():8.1e} {neg_d:3d} {terms:5d}")
        else:
            dtxt = f"{'-':>9} {'-':>9} {'-':>9} {'-':>8} {'-':>3} {'>8000':>5}"
        nf = int((~torch.isfinite(got)).sum())
        neg = int((got < 0).sum())
        ctxt = " ".join(f"{e[cat == c].max().item():9.2e}" for c in range(3))
        print(f"{kappa:8.3g} {circ_std(kappa):8.2e} | {ctxt} {elp[cat == 2].max().item():8.1e}"
              f" {nf:4d} {neg:3d} | {dtxt}")
    print()
    print("float32 error of the centred form per named target (loc in {0, 1, -3, pi - 1e-4}, both sides)")
    for kappa in (1e-6, 1.0, 49.0, 50.0, 1e3, 1e6):
        cells = []
        for name, dl in delta_grid(kappa):
            locs = torch.tensor([0.0, 1.0, -3.0, PI - 1e-4], dtype=F32).repeat(2)
            sgn = torch.tensor([1.0] * 4 + [-1.0] * 4, dtype=F64)
            ys = (locs.double() + sgn * dl).float()
            k = torch.full_like(locs, kappa)
            ref = crps_centred(locs.double(), k.double(), ys.double())
            cells.append(f"{name}: {rel_err(crps_centred(locs, k, ys), ref, kappa).max().item():.1e}")
        print(f"kappa={kappa:<6g} " + ", ".join(cells))


def part_g() -> None:
    section("G. gradients")
    print("d CRPS / d y against 2 P(X in (y - pi, y)) - 1 (mpmath), float64 autograd;")
    print("d CRPS / d kappa against mpmath (central difference of the quadrature, step 1e-12 k)")
    worst_y, worst_k = 0.0, 0.0
    for kappa in (1e-3, 1.0, 20.0, 49.0, 51.0, 1e3, 1e6):
        for name, dl in delta_grid(kappa):
            loc = torch.tensor(0.7, dtype=F64, requires_grad=True)
            k = torch.tensor(kappa, dtype=F64, requires_grad=True)
            y = torch.tensor(0.7 + dl, dtype=F64, requires_grad=True)
            s = crps_centred(loc, k, y)
            gl, gk, gy = torch.autograd.grad(s, (loc, k, y))
            ref_y = 2 * mp_behind(kappa, dl) - 1
            worst_y = max(worst_y, abs(float(gy) - float(ref_y)))
            assert abs(float(gl) + float(gy)) < 1e-12
            if name in ("mean", "1 sd", "pi/2", "opposite"):
                h = mp.mpf(kappa) * mp.mpf("1e-12")
                ref_k = (mp_crps(mp.mpf(kappa) + h, dl) - mp_crps(mp.mpf(kappa) - h, dl)) / (2 * h)
                ek = abs(float(gk) - float(ref_k)) / abs(float(ref_k))
                worst_k = max(worst_k, ek)
                print(f"kappa={kappa:8.3g} {name:>16}: dS/dy={float(gy):+.6f} (ref {float(ref_y):+.6f})"
                      f"  dS/dkappa={float(gk):+.6e} (rel. err {ek:.1e})")
    print(f"largest |dS/dy - (2P - 1)|: {worst_y:.2e}; largest relative error of dS/dkappa: {worst_k:.2e}")
    # The Fourier forms of both derivatives (NOTES.md, 2.5), against the same autograd.
    worst = 0.0
    for kappa in (0.01, 2.0, 30.0):
        k = mp.mpf(kappa)
        amp = [mp.besseli(n, k) / mp.besseli(0, k) for n in range(0, 400)]
        for dl in (0.0, 0.2, 1.3, 3.0):
            sy = 4 / mp.pi * mp.fsum(amp[n] * mp.sin(n * dl) / n for n in range(1, 398, 2))
            sk = 4 / mp.pi * mp.fsum(
                (amp[n] - mp.cos(n * dl)) * ((amp[n - 1] + amp[n + 1]) / 2 - amp[1] * amp[n]) / n**2
                for n in range(1, 398, 2))
            kk = torch.tensor(kappa, dtype=F64, requires_grad=True)
            yy = torch.tensor(dl, dtype=F64, requires_grad=True)
            gk, gy = torch.autograd.grad(crps_centred(torch.tensor(0.0, dtype=F64), kk, yy), (kk, yy))
            worst = max(worst, abs(float(gy) - float(sy)), abs(float(gk) - float(sk)) / abs(float(sk)))
    print(f"Fourier forms of dS/dy (absolute) and dS/dkappa (relative) against autograd: {worst:.2e}")

    print()
    print("float32 against float64 gradients on the P grid, in loc and in log kappa (the raw")
    print("variable of a positive_exp parameter). d/dloc: absolute error (|dS/dloc| <= 1);")
    print("d/dlog k: absolute error divided by the largest |g64| at that kappa (it crosses 0).")
    print("Row groups as in P")
    print(f"{'kappa':>8} | {'d/dloc':^32} | {'d/dlog kappa':^32} | {'nonfinite':>9} {'max':>7}"
          f" {'max':>9}")
    print(f"{'':>8} | {'mean':>10} {'anti':>10} {'turn':>10} | {'mean':>10} {'anti':>10} {'turn':>10} |"
          f" {'f32, f64':>9} {'|d/dy|':>7} {'|d/dlogk|':>9}")
    lp_rows = []
    for kappa in KAPPAS:
        loc, kap, y, cat = grid(kappa, n_random=1000)
        out = {}
        for dt in (F32, F64):
            l = torch.tensor(loc, dtype=F32).to(dt).requires_grad_()
            lk = torch.log(torch.tensor(kap, dtype=F32)).to(dt).requires_grad_()
            yy = torch.tensor(y, dtype=F32).to(dt)
            s = crps_centred(l, torch.exp(lk), yy)
            out[dt] = torch.autograd.grad(s.sum(), (l, lk))
        g32, g64 = out[F32], out[F64]
        el = (g32[0].double() - g64[0]).abs()
        ek = (g32[1].double() - g64[1]).abs() / g64[1].abs().max()
        nf32 = sum(int((~torch.isfinite(g)).sum()) for g in g32)
        nf64 = sum(int((~torch.isfinite(g)).sum()) for g in g64)
        # The same for the head's log_prob, divided by its largest |d/dloc| at this kappa.
        head = kleros.layers.IndependentVonMises()
        glp = {}
        for dt in (F32, F64):
            l = torch.tensor(loc, dtype=F32).to(dt).requires_grad_()
            lp = head.log_prob({"loc": l, "concentration": torch.tensor(kap, dtype=F32).to(dt)},
                               torch.tensor(y, dtype=F32).to(dt))
            glp[dt] = torch.autograd.grad(lp.sum(), l)[0]
        elp = (glp[F32].double() - glp[F64]).abs() / glp[F64].abs().max()
        lp_rows.append((kappa, [elp[cat == c].max().item() for c in range(3)],
                        [(el[cat == c].max().item()) for c in range(3)]))
        tl = " ".join(f"{el[cat == c].max().item():10.2e}" for c in range(3))
        tk = " ".join(f"{ek[cat == c].max().item():10.2e}" for c in range(3))
        print(f"{kappa:8.3g} | {tl} | {tk} | {nf32:4d},{nf64:4d} {g64[0].abs().max().item():7.3f}"
              f" {g64[1].abs().max().item():9.2e}")
    print()
    print("The same rows: d/dloc of log_prob, float32 against float64, divided by its largest |value|")
    print("at that kappa (mean, anti, turn), next to the score's (absolute; its largest is 1)")
    for kappa, lp_err, s_err in lp_rows:
        print(f"{kappa:8.3g} | log_prob " + " ".join(f"{v:9.2e}" for v in lp_err)
              + " | crps " + " ".join(f"{v:9.2e}" for v in s_err))
    # The gradient in the angle alone, on exact angles: no rounding of y - loc.
    print()
    print("d S / d a on 2001 angles a in [0, 10 sd] and [pi - 10 sd, pi] given exactly in float32")
    print("(no subtraction y - loc): absolute error of float32 against float64")
    for kappa in (1.0, 49.0, 50.0, 1e3, 1e6):
        sd = circ_std(kappa)
        for lo, hi, name in ((0.0, min(10 * sd, PI), "mean"), (max(PI - 10 * sd, 0.0), PI, "anti")):
            a = torch.linspace(lo, hi, 2001, dtype=F64).float()
            a = a[a.double() <= PI]  # float32(pi) is beyond pi, on the other side of the cut
            res = {}
            for dt in (F32, F64):
                aa = a.to(dt).requires_grad_()
                s = crps_centred(torch.zeros_like(aa), torch.full_like(aa, kappa), aa)
                res[dt] = torch.autograd.grad(s.sum(), aa)[0]
            err = (res[F32].double() - res[F64]).abs().max().item()
            print(f"kappa={kappa:<8g} {name}: {err:.2e}")
    # A NaN target masked by safe_value: the gradient at the mean direction is finite.
    for kappa in (1e-6, 10.0, 50.0, 1e6):
        l = torch.tensor([0.3], requires_grad=True)
        k = torch.tensor([kappa], requires_grad=True)
        s = crps_centred(l, k, l.detach().clone())
        g = torch.autograd.grad(s.sum(), (l, k))
        print(f"at y = loc, kappa={kappa:g}: score {s.item():.6e}, grads {g[0].item():.3e}, {g[1].item():.3e}")


def part_continuity() -> None:
    section("Switch at kappa = 50: both branches in float64 against mpmath, just around it")
    print(f"{'kappa':>8} {'target':>16} {'Fourier':>10} {'expansion':>10}")
    for kappa in (30.0, 49.9, 50.0, 100.0):
        for name, dl in delta_grid(kappa):
            k = torch.tensor(kappa, dtype=F64)
            a = torch.tensor(abs(dl), dtype=F64)
            ref = float(mp_crps(kappa, dl))
            scale = max(ref, 1e-3 * circ_std(kappa))
            e1 = abs(float(_fourier(k, a)) - ref) / scale
            e2 = abs(float(_large(k, a)) - ref) / scale
            print(f"{kappa:8.3g} {name:>16} {e1:10.2e} {e2:10.2e}")


def part_c() -> None:
    section("C. cost: 4000 elements, one thread, forward + backward, median of 200 runs")
    torch.set_num_threads(1)
    head = kleros.layers.IndependentVonMises()
    rng = np.random.default_rng(1)
    loc0 = torch.tensor(rng.uniform(-PI, PI, 4000), dtype=F32)
    k0 = torch.tensor(np.exp(rng.uniform(math.log(1e-3), math.log(1e5), 4000)), dtype=F32)
    y = torch.tensor(rng.uniform(-PI, PI, 4000), dtype=F32)

    def run(fn) -> float:
        times = []
        for _ in range(220):
            l = loc0.clone().requires_grad_()
            k = k0.clone().requires_grad_()
            t0 = time.perf_counter()
            s = fn(l, k)
            s.sum().backward()
            times.append(time.perf_counter() - t0)
        return 1e3 * float(np.median(times[20:]))

    nll = run(lambda l, k: head.nll({"loc": l, "concentration": k}, y))
    crps = run(lambda l, k: crps_centred(l, k, y))
    four = run(lambda l, k: _fourier(k, _math.wrap_angle(y - l).abs()))
    large = run(lambda l, k: _large(k + SWITCH, _math.wrap_angle(y - l).abs()))
    print(f"head.nll                          {nll:8.3f} ms")
    print(f"crps_centred (both branches)      {crps:8.3f} ms   ratio to nll {crps / nll:6.1f}")
    print(f"  of which the Fourier branch     {four:8.3f} ms")
    print(f"  of which the expansion branch   {large:8.3f} ms")


def part_proper() -> None:
    section("Propriety: expected score over Y ~ VM(mu0, k0), minimised on a grid of (mu, k)")
    print("E_Y over 4096 equispaced Y (the periodic trapezoid rule) of crps_centred, float64")
    n_y = 4096
    t = torch.arange(n_y, dtype=F64) * (2 * PI / n_y) - PI
    for mu0, k0 in ((0.4, 0.5), (0.4, 5.0), (-2.9, 200.0), (3.0, 1e4)):
        w = torch.exp(k0 * (torch.cos(t - mu0) - 1))
        w = w / w.sum()
        sd = circ_std(k0)
        mus = mu0 + torch.linspace(-1.5, 1.5, 61, dtype=F64) * sd
        ks = k0 * torch.exp(torch.linspace(-0.6, 0.6, 61, dtype=F64))
        mu_g, k_g = torch.meshgrid(mus, ks, indexing="ij")
        if k0 > 1e3:
            # the trapezoid rule needs a finer grid around the mode at this concentration
            t2 = mu0 + torch.linspace(-12 * sd, 12 * sd, 4097, dtype=F64)
            w = torch.exp(k0 * (torch.cos(t2 - mu0) - 1))
            w = w / w.sum()
            yy = t2
        else:
            yy = t
        s = crps_centred(mu_g[..., None], k_g[..., None], yy.expand(*mu_g.shape, -1))
        exp_score = (s * w).sum(-1)
        idx = int(torch.argmin(exp_score))
        i, j = divmod(idx, 61)
        print(f"mu0={mu0:+.2f}, k0={k0:g}: argmin at mu - mu0 = {float(mus[i] - mu0) / sd:+.3f} sd,"
              f" log(k/k0) = {math.log(float(ks[j]) / k0):+.3f}  (grid steps 0.05 sd, 0.02);"
              f" min {float(exp_score.min()):.8e}, at truth {float(exp_score[30, 30]):.8e}")
    print()
    print("Not strictly proper beyond the family: d(t, y) + d(t, y + pi) = pi, so the score")
    print("ignores even harmonics. Uniform forecast against axial data 1/2 VM(0, 4) + 1/2 VM(pi, 4):")
    w = 0.5 * (torch.exp(4 * (torch.cos(t) - 1)) + torch.exp(4 * (torch.cos(t - PI) - 1)))
    w = w / w.sum()
    loc = torch.zeros(n_y, dtype=F64)
    uni = (crps_centred(loc, torch.full_like(loc, 1e-12), t) * w).sum()
    # the true (axial) forecast: E d(X, y) - E d(X, X') / 2 by direct sums on the grid
    dist = (t[:, None] - t[None, :]).abs()
    dist = torch.minimum(dist, 2 * PI - dist)
    e_xy = (dist * w[None, :]).sum(-1)  # E_X d(X, y) for each y
    true = (e_xy * w).sum() - 0.5 * (w[:, None] * w[None, :] * dist).sum()
    print(f"expected score of the uniform forecast {float(uni):.10f}, of the true axial forecast"
          f" {float(true):.10f}")


def part_edge() -> None:
    section("Extreme concentrations, float32: score at offsets 0, 1e-20, 1e-6, 1e-3, 1, pi/2, 3, pi")
    print("(the score in radians; 'NONFINITE' marks a non-finite value or gradient in loc or kappa)")
    for kappa in (1e-30, 1e-12, 1e-6, 1e10, 1e20, 1e30, 1e38, 3e38):
        out = []
        for dl in (0.0, 1e-20, 1e-6, 1e-3, 1.0, PI / 2, 3.0, PI):
            l = torch.tensor([0.5], dtype=F32, requires_grad=True)
            k = torch.tensor([kappa], dtype=F32, requires_grad=True)
            s = crps_centred(l, k, torch.tensor([0.5 + dl], dtype=F32))
            g = torch.autograd.grad(s.sum(), (l, k))
            ok = bool(torch.isfinite(s).all() and all(torch.isfinite(x).all() for x in g))
            out.append(f"{s.item():.3e}{'' if ok else ' NONFINITE'}")
        print(f"kappa={kappa:<7g}: " + ", ".join(out))


if __name__ == "__main__":
    torch.manual_seed(0)
    parts = sys.argv[1:] or ["R", "switch", "P", "G", "edge", "C", "proper"]
    table = {"R": part_r, "switch": part_continuity, "P": part_p, "G": part_g, "C": part_c,
             "proper": part_proper, "edge": part_edge}
    for p in parts:
        table[p]()
