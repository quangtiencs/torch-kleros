"""IndependentKumaraswamy: the formulas specific to the head, against mpmath.

``test_contract.py`` compares the head with torch's Kumaraswamy at ordinary values; this
file checks both concentrations from 0.01 to 1e4, on both sides of the switch of the
tails at ``concentration0 = 10``, float32, and the cases that are beta distributions
(design 0031, D5).
"""

import itertools
import math

import mpmath
import pytest
import torch
from scipy import stats

import kleros

L = kleros.layers
F32, F64 = torch.float32, torch.float64

CONCENTRATIONS1 = (0.01, 0.5, 3.0, 100.0, 1e4)
CONCENTRATIONS0 = (0.01, 1.0, 9.99, 10.0, 1e3, 1e4)
LEVELS = (1e-6, 0.1, 0.5, 0.9, 1 - 1e-6)
# Relative error against mpmath (the entropy: relative to max(1, |H|)): the bounds of the
# Notes of the head. The float32 excess only for concentration1 up to 100: above,
# I_{1 - k^a}(b + 1, c) with c small and 1 - k^a near 1 comes from the complement of a
# value near 1, and loses up to 4e-6 * concentration1.
TOLERANCES = {
    F64: {"mean": 5e-12, "stddev": 5e-12, "entropy": 2e-15, "tail": 1e-11, "excess": 3e-11},
    F32: {"mean": 2e-5, "stddev": 2e-5, "entropy": 4e-6, "tail": 6e-5, "excess": 1e-4},
}


def _params(a: float, b: float, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    return {
        "concentration1": torch.tensor([a], dtype=dtype),
        "concentration0": torch.tensor([b], dtype=dtype),
    }


def _ibeta(a: mpmath.mpf, b: mpmath.mpf, x: mpmath.mpf) -> mpmath.mpf:
    return mpmath.betainc(a, b, 0, x, regularized=True)


def _references(a: float, b: float) -> dict[object, mpmath.mpf]:
    a, b = mpmath.mpf(a), mpmath.mpf(b)
    c = 1 / a

    def moment(r: int) -> mpmath.mpf:
        return mpmath.gamma(1 + r * c) * mpmath.gamma(1 + b) / mpmath.gamma(1 + b + r * c)

    mean = moment(1)
    out: dict[object, mpmath.mpf] = {
        "mean": mean,
        "stddev": mpmath.sqrt(moment(2) - mean**2),
        "entropy": 1 - 1 / b + (1 - c) * (mpmath.digamma(b + 1) + mpmath.euler) - mpmath.log(a * b),
    }
    for level in LEVELS:
        lv = mpmath.mpf(level)
        v = (1 - lv) ** (1 / b)
        upper = mean * _ibeta(b, 1 + c, v)
        if v < mpmath.mpf(10) ** -30:  # 1 - v rounds to 1: the complement instead
            lower = mean - upper
        else:
            lower = mean * _ibeta(1 + c, b, 1 - v)
        out[("upper", level)] = upper / (1 - lv)
        out[("lower", level)] = lower / lv
    return out


def _excess(a: float, b: float, k: float) -> mpmath.mpf:
    a, b, k = mpmath.mpf(a), mpmath.mpf(b), mpmath.mpf(k)
    c = 1 / a
    mean = mpmath.gamma(1 + c) * mpmath.gamma(1 + b) / mpmath.gamma(1 + b + c)
    ka = k**a
    if ka > 0.5:
        return mean * _ibeta(b + 1, c, 1 - ka)
    return mean * (1 - _ibeta(c, b + 1, ka))


@pytest.mark.parametrize("dtype", [F64, F32])
def test_against_mpmath(dtype: torch.dtype) -> None:
    """The references take the float values of the inputs: this measures the formulas."""
    head = L.IndependentKumaraswamy()
    tol = TOLERANCES[dtype]
    seen: set[str] = set()
    with mpmath.workdps(50):
        for a0, b0 in itertools.product(CONCENTRATIONS1, CONCENTRATIONS0):
            prm = _params(a0, b0, dtype)
            a, b = float(prm["concentration1"][0]), float(prm["concentration0"][0])
            ref = _references(a, b)
            p64 = {k: v.double() for k, v in prm.items()}
            got: dict[object, torch.Tensor] = {
                "mean": head.mean(prm),
                "stddev": head.stddev(prm),
                "entropy": head.entropy(prm),
            }
            for level in LEVELS:
                got[("upper", level)] = head.upper_cvar(prm, level)
                got[("lower", level)] = head.lower_cvar(prm, level)
                k = head.quantile(p64, level).to(dtype)
                if 0 < float(k) < 1 and (dtype == F64 or a0 <= 100):
                    got[("excess", level)] = head.expected_excess(prm, k)
                    ref[("excess", level)] = _excess(a, b, float(k))
            for key, value in got.items():
                r = ref[key]
                if abs(r) < (1e-300 if dtype == F64 else 1e-37):  # below the float range
                    continue
                kind = key if isinstance(key, str) else key[0]
                kind = "tail" if kind in ("upper", "lower") else kind
                if kind == "entropy":
                    err = abs(float(value) - float(r)) / max(1.0, abs(float(r)))
                else:
                    err = float(abs(mpmath.mpf(float(value)) / r - 1))
                seen.add(kind)
                assert err < tol[kind], (kind, a0, b0, key, err)
    assert seen == set(tol)


@pytest.mark.parametrize(("a", "b"), [(1.0, 3.0), (2.5, 1.0), (1.0, 0.3)])
def test_beta_cases(a: float, b: float) -> None:
    """With concentration1 = 1 it is Beta(1, b); with concentration0 = 1, Beta(a, 1)."""
    head = L.IndependentKumaraswamy(event_shape=1)
    p = {k: v[:, None] for k, v in _params(a, b, F64).items()}
    ref = stats.beta(1.0, b) if a == 1.0 else stats.beta(a, 1.0)
    y = torch.tensor([[0.2]], dtype=F64)
    torch.testing.assert_close(
        head.log_prob(p, y), torch.tensor([[ref.logpdf(0.2)]], dtype=F64), rtol=1e-13, atol=0
    )
    torch.testing.assert_close(
        head.entropy(p), torch.tensor([[ref.entropy()]], dtype=F64), rtol=1e-12, atol=1e-14
    )
    torch.testing.assert_close(
        head.stddev(p), torch.tensor([[ref.std()]], dtype=F64), rtol=1e-12, atol=0
    )
    levels = (1e-6, 0.3, 1 - 1e-6)
    want = torch.tensor([[ref.ppf(q) for q in levels]], dtype=F64)[:, None]
    torch.testing.assert_close(head.quantiles(p, levels), want, rtol=1e-12, atol=0)


@pytest.mark.parametrize(("a", "b"), [(2.0, 20.0), (0.5, 10.0), (5.0, 100.0)])
def test_excess_far_above_the_bulk(a: float, b: float) -> None:
    """Thresholds with -log(1 - k^a) from 2 to 30: the beta series, not the expansion.

    The expansion is a series in that log, which converges only below 2 pi: at 6 it lost
    10 % and at 8.5 a factor of 200 before the switch at 1.
    """
    head = L.IndependentKumaraswamy()
    p = _params(a, b, F64)
    with mpmath.workdps(80):
        for t in (2.0, 4.0, 6.0, 10.0, 30.0):
            k = (-math.expm1(-t)) ** (1 / a)
            want = _excess(a, b, k)
            if k >= 1 or want < mpmath.mpf(10) ** -300:  # below the float range
                continue
            got = head.expected_excess(p, torch.tensor([k], dtype=F64))[0]
            assert abs(float(got) / float(want) - 1) < 1e-12, t


@pytest.mark.parametrize("dtype", [F64, F32])
def test_excess_far_below_the_bulk(dtype: torch.dtype) -> None:
    """Thresholds with F(k) from 1e-3 down to below the float range: mean - k there.

    Where b k^a fell below the smallest normal float, the expansion floored it, and with
    c = 1/a small the excess lost a sixth of its value (float32, a = b = 50, k = 0.01).
    """
    head = L.IndependentKumaraswamy()
    tol = TOLERANCES[dtype]["excess"]
    with mpmath.workdps(50):
        for a0, b0 in ((50.0, 50.0), (100.0, 10.0), (3.0, 1e3), (0.5, 20.0)):
            prm = _params(a0, b0, dtype)
            a, b = float(prm["concentration1"][0]), float(prm["concentration0"][0])
            for log_f in (-7.0, -20.0, -40.0, -100.0, -400.0):
                # F(k) ~ b k^a = 10^log_f, as long as k stays a positive float
                k = 10 ** ((log_f - math.log10(b)) / a)
                if not 0 < float(torch.tensor(k, dtype=dtype)) < 1:
                    continue
                kt = torch.tensor([k], dtype=dtype)
                want = _excess(a, b, float(kt))
                got = head.expected_excess(prm, kt)[0]
                assert abs(float(got) / float(want) - 1) < tol, (a0, b0, log_f)


def test_quantiles_and_cdf_in_both_tails() -> None:
    head = L.IndependentKumaraswamy()
    p = {k: v.expand(4) for k, v in _params(0.3, 50.0, F64).items()}
    levels = (1e-12, 1e-3, 0.5, 1 - 1e-9)
    got = torch.diagonal(head.quantiles(p, levels))
    with mpmath.workdps(40):
        for g, q in zip(got.tolist(), levels, strict=True):
            want = (1 - (1 - mpmath.mpf(q)) ** (1 / mpmath.mpf(50))) ** (1 / mpmath.mpf(0.3))
            assert abs(g / float(want) - 1) < 1e-12, q
    torch.testing.assert_close(
        head.cdf(p, got), torch.tensor(levels, dtype=F64), rtol=1e-11, atol=0
    )


@pytest.mark.parametrize(("dtype", "tol"), [(F64, 1e-11), (F32, 1e-5)])
def test_stddev_where_the_distribution_concentrates(dtype: torch.dtype, tol: float) -> None:
    """As concentration0 or 1/concentration1 vanishes, D does not cancel.

    Above 1/concentration1 = 2 and below concentration0 = 0.1 (the first two), the logs of
    the two moments would cancel to 1 in float32.
    """
    head = L.IndependentKumaraswamy()
    cases = ((0.4, 1e-8), (0.01, 1e-5), (1e3, 1e-3), (2.0, 1e-6), (1e5, 5.0), (0.6, 1e-5))
    with mpmath.workdps(60):
        for a0, b0 in cases:
            p = _params(a0, b0, dtype)
            a = mpmath.mpf(float(p["concentration1"][0]))
            b = mpmath.mpf(float(p["concentration0"][0]))
            m1 = mpmath.gamma(1 + 1 / a) * mpmath.gamma(1 + b) / mpmath.gamma(1 + b + 1 / a)
            m2 = mpmath.gamma(1 + 2 / a) * mpmath.gamma(1 + b) / mpmath.gamma(1 + b + 2 / a)
            want = mpmath.sqrt(m2 - m1**2)
            assert abs(float(head.stddev(p)) / float(want) - 1) < tol, (a0, b0)


def test_uniform_at_raw_zero() -> None:
    head = L.IndependentKumaraswamy(event_shape=2)
    p = head(torch.zeros(3, head.input_size, dtype=F64))
    torch.testing.assert_close(head.mean(p), torch.full((3, 2), 0.5, dtype=F64))
    torch.testing.assert_close(head.entropy(p), torch.zeros(3, 2, dtype=F64), atol=1e-12, rtol=0)
