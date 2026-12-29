"""IndependentDagum: the formulas specific to the head, against mpmath.

``test_contract.py`` compares the head with scipy's ``burr`` at ordinary values; this file
checks tail indices from 1.01 to 100 and shapes from 1e-4 to 1e6 (both sides of the switch
of the tails at shape 10), float32, the case ``shape = 1``, which is the log-logistic
head, and the elements whose moments do not exist (design 0031, D2 and D4).
"""

import itertools
import math
import warnings

import mpmath
import pytest
import torch

import kleros

L = kleros.layers
F32, F64 = torch.float32, torch.float64

CONCENTRATIONS = (1.01, 1.5, 2.01, 3.0, 10.0, 100.0)
SHAPES = (1e-4, 0.01, 0.3, 1.0, 3.0, 9.99, 10.0, 30.0, 1e3, 1e6)
LEVELS = (1e-6, 1e-3, 0.1, 0.5, 0.9, 0.999, 1 - 1e-6)
# Relative error against mpmath where shape + 1/concentration >= 0.01: the bounds of the
# Notes of the head.
TOLERANCES = {
    F64: {"mean": 1e-12, "stddev": 1e-12, "entropy": 2e-15, "tail": 2e-10, "excess": 1e-10},
    F32: {"mean": 2e-6, "stddev": 2e-6, "entropy": 1e-6, "tail": 1e-4, "excess": 2e-4},
}


def _params(a: float, p: float, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    return {
        "scale": torch.ones(1, dtype=dtype),
        "concentration": torch.tensor([a], dtype=dtype),
        "shape": torch.tensor([p], dtype=dtype),
    }


def _references(a: float, p: float) -> dict[object, mpmath.mpf]:
    """Moments, entropy, tail means and the excess at each quantile, for scale 1."""
    a, p = mpmath.mpf(a), mpmath.mpf(p)
    c = 1 / a
    big_a, big_b = p + c, 1 - c
    mean = mpmath.gamma(big_a) * mpmath.gamma(big_b) / mpmath.gamma(p)
    second = mpmath.gamma(p + 2 * c) * mpmath.gamma(1 - 2 * c) / mpmath.gamma(p)
    out: dict[object, mpmath.mpf] = {
        "mean": mean,
        "entropy": -mpmath.log(a * p)
        + 1
        + (1 + c) * (mpmath.digamma(p + 1) + mpmath.euler)
        - c / p,
    }
    if a > 2:
        out["stddev"] = mpmath.sqrt(second - mean**2)
    for level in LEVELS:
        lv = mpmath.mpf(level)
        v = lv ** (1 / p)
        lower = mean * mpmath.betainc(big_a, big_b, 0, v, regularized=True)
        if v < 0.5:  # 1 - v may round to 1: the complement of the lower part instead
            upper = mean - lower
        else:
            upper = mean * mpmath.betainc(big_b, big_a, 0, 1 - v, regularized=True)
        out[("upper", level)] = upper / (1 - lv)
        out[("lower", level)] = lower / lv
        quantile = (1 / v - 1) ** (-c)
        out[("excess", level)] = upper - quantile * (1 - lv)
    return out


@pytest.mark.parametrize("dtype", [F64, F32])
def test_against_mpmath(dtype: torch.dtype) -> None:
    """The references take the float values of the inputs: this measures the formulas."""
    head = L.IndependentDagum()
    tol = TOLERANCES[dtype]
    worst: dict[str, float] = {}
    with mpmath.workdps(50):
        for a0, p0 in itertools.product(CONCENTRATIONS, SHAPES):
            prm = _params(a0, p0, dtype)
            a, p = float(prm["concentration"][0]), float(prm["shape"][0])
            ref = _references(a, p)
            p64 = {k: v.double() for k, v in prm.items()}
            got: dict[object, torch.Tensor] = {
                "mean": head.mean(prm),
                "entropy": head.entropy(prm),
            }
            if "stddev" in ref:
                got["stddev"] = head.stddev(prm)
            for level in LEVELS:
                got[("upper", level)] = head.upper_cvar(prm, level)
                got[("lower", level)] = head.lower_cvar(prm, level)
                k = head.quantile(p64, level)  # the threshold of the reference, exactly
                got[("excess", level)] = head.expected_excess(prm, k.to(dtype))
                ref[("excess", level)] = _excess_at(a, p, float(k.to(dtype)))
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
                worst[kind] = max(worst.get(kind, 0.0), err)
                assert err < tol[kind], (kind, a0, p0, key, err)
    assert set(worst) == set(tol)


def _excess_at(a: float, p: float, k: float) -> mpmath.mpf:
    """E[(Y - k)+] for scale 1: the integral of the quantile function above F(k), minus
    k (1 - F(k)), at 50 digits; the mean where k rounds to 0."""
    a, p, k = mpmath.mpf(a), mpmath.mpf(p), mpmath.mpf(k)
    c = 1 / a
    big_a, big_b = p + c, 1 - c
    mean = mpmath.gamma(big_a) * mpmath.gamma(big_b) / mpmath.gamma(p)
    if k == 0:
        return mean
    v = 1 / (1 + k ** (-a))  # F(k)^(1/p)
    if v < 0.5:
        upper = mean * (1 - mpmath.betainc(big_a, big_b, 0, v, regularized=True))
    else:
        upper = mean * mpmath.betainc(big_b, big_a, 0, 1 / (1 + k**a), regularized=True)
    return upper + k * mpmath.expm1(p * mpmath.log(v))


def test_shape_one_is_the_log_logistic() -> None:
    dagum, ll = L.IndependentDagum(event_shape=1), L.IndependentLogLogistic(event_shape=1)
    a = torch.tensor([[0.7], [1.5], [2.5], [40.0]], dtype=F64)
    p = {"scale": torch.full_like(a, 3.0), "concentration": a, "shape": torch.ones_like(a)}
    q = {"scale": p["scale"], "concentration": a}
    y = torch.tensor([[0.01], [1.0], [3.0], [1e4]], dtype=F64)
    torch.testing.assert_close(dagum.log_prob(p, y), ll.log_prob(q, y), rtol=1e-12, atol=0)
    torch.testing.assert_close(dagum.cdf(p, y), ll.cdf(q, y), rtol=1e-12, atol=0)
    torch.testing.assert_close(dagum.entropy(p), ll.entropy(q), rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(dagum.mean(p), ll.mean(q), rtol=1e-12, atol=0)
    torch.testing.assert_close(dagum.stddev(p), ll.stddev(q), rtol=1e-12, atol=0)
    levels = (0.01, 0.5, 0.99)
    torch.testing.assert_close(
        dagum.quantiles(p, levels), ll.quantiles(q, levels), rtol=1e-12, atol=0
    )
    for level in (0.1, 0.9):
        torch.testing.assert_close(
            dagum.upper_cvar(p, level), ll.upper_cvar(q, level), rtol=1e-10, atol=0
        )


def test_tails_are_continuous_at_the_switch() -> None:
    """The series below shape 10 and the expansion from it agree across the switch."""
    head = L.IndependentDagum()
    shapes = torch.tensor([10.0 - 1e-9, 10.0], dtype=F64)
    p = {"scale": torch.ones(2, dtype=F64), "concentration": torch.full_like(shapes, 3.0)}
    p["shape"] = shapes
    for level in LEVELS:
        for fn in (head.upper_cvar, head.lower_cvar):
            v = fn(p, level)
            assert abs(float(v[0] / v[1]) - 1) < 1e-9, (fn.__name__, level)


@pytest.mark.parametrize("shape", [10.0, 30.0, 1e3])
def test_lower_tail_far_out(shape: float) -> None:
    """Levels far below 1e-6, where L/p exceeds 1: the beta series, not the expansion.

    The expansion in L/p converges only below 2 pi: at shape 10 it lost 20 % at level
    1e-28 and a factor of 1e6 at 1e-60 before the switch on L/p.
    """
    head = L.IndependentDagum()
    p = {k: v.double() for k, v in _params(3.0, shape, F32).items()}
    with mpmath.workdps(60):
        a, s = mpmath.mpf(3), mpmath.mpf(shape)
        c = 1 / a
        mean = mpmath.gamma(s + c) * mpmath.gamma(1 - c) / mpmath.gamma(s)
        for level in (1e-15, 1e-28, 1e-60, 1e-200):
            lv = mpmath.mpf(level)
            v = lv ** (1 / s)
            want = mean * mpmath.betainc(s + c, 1 - c, 0, v, regularized=True) / lv
            got = head.lower_cvar(p, level)[0]
            assert abs(float(got) / float(want) - 1) < 1e-12, level


def test_moments_that_do_not_exist() -> None:
    head = L.IndependentDagum()
    a = torch.tensor([0.5, 1.0, 1.5, 2.0, 3.0], requires_grad=True)
    p = {"scale": torch.ones(5), "concentration": a, "shape": torch.full((5,), 2.0)}
    mean, sd = head.mean(p), head.stddev(p)
    assert torch.isinf(mean[:2]).all() and torch.isfinite(mean[2:]).all()
    assert torch.isinf(sd[:4]).all() and torch.isfinite(sd[4:]).all()
    upper, lower = head.upper_cvar(p, 0.9), head.lower_cvar(p, 0.1)
    assert torch.isinf(upper[:2]).all()
    # The lower tail mean exists without a mean (designs 0033, 0045).
    assert torch.isfinite(lower).all()
    excess = head.expected_excess(p, torch.ones(5))
    assert torch.isinf(excess[:2]).all() and torch.isfinite(excess[2:]).all()
    # The gradient of the finite elements is finite, and 0 for the others.
    (grad,) = torch.autograd.grad(
        (mean[2:].sum() + sd[4:].sum() + upper[2:].sum() + excess[2:].sum()), a
    )
    assert torch.isfinite(grad).all() and grad[0] == 0
    (grad,) = torch.autograd.grad(lower.sum(), a)
    assert torch.isfinite(grad).all()


HEAVY = (0.5001, 0.51, 0.6, 0.8, 0.99, 0.9999, 1.0)
# a <= 1/2, where 1 - c <= -1 (design 0045).
HEAVIER = (0.5, 0.4999, 1 / 3, 0.25, 0.1, 0.03, 0.01)


@pytest.mark.parametrize(
    ("dtype", "heavy", "tol"),
    [(F64, HEAVY, 1e-13), (F32, HEAVY, 1e-5), (F64, HEAVIER, 3e-13), (F32, HEAVIER, 2e-5)],
)
def test_lower_tail_without_a_mean(
    dtype: torch.dtype, heavy: tuple[float, ...], tol: float
) -> None:
    """``a <= 1``: ``p B_v(p + c, 1 - c) / level`` against mpmath (designs 0033, 0045).

    ``B_v`` is the integral itself, finite for ``v < 1`` although ``1 - c <= 0``; the
    shapes reach the limit of 20, on both sides of the switch of the series at
    ``u* = 1/(A - 1)``, and ``a`` passes ``c = 2`` and ``c = 3``, where a term of the
    binomial series has ``e = 0``. Values beyond the dtype are left out.
    """
    head = L.IndependentDagum()
    tiny, huge = torch.finfo(dtype).tiny, torch.finfo(dtype).max
    with mpmath.workdps(40):
        for a, shape in itertools.product(heavy, (1e-4, 0.1, 1.0, 2.5, 9.99, 20.0)):
            p = _params(a, shape, dtype)
            c = 1 / mpmath.mpf(float(p["concentration"][0]))
            sm = mpmath.mpf(float(p["shape"][0]))
            for level in LEVELS:
                v = mpmath.mpf(level) ** (1 / sm)
                ref = sm * mpmath.betainc(sm + c, 1 - c, 0, v, regularized=False) / level
                if not 1e3 * tiny < ref < huge / 1e3:  # beyond the dtype
                    continue
                got = head.lower_cvar(p, level)[0]
                assert abs(float(got) / float(ref) - 1) < tol, (a, shape, level)


def test_lower_tail_without_a_mean_ends() -> None:
    """NaN for shapes above 20, ``inf`` beyond the dtype, finite gradients elsewhere."""
    head = L.IndependentDagum()
    a = torch.tensor([0.5, 0.75, 0.75, 1.0, 1e-3], dtype=F64, requires_grad=True)
    shape = torch.tensor([2.0, 20.0, 20.5, 1.0, 1.0], dtype=F64, requires_grad=True)
    p = {"scale": torch.ones(5, dtype=F64), "concentration": a, "shape": shape}
    lower = head.lower_cvar(p, 0.9)
    assert torch.isnan(lower[2]) and torch.isinf(lower[4])
    assert torch.isfinite(lower[[0, 1, 3]]).all()
    lower[[0, 1, 3]].sum().backward()
    assert a.grad is not None and shape.grad is not None
    assert torch.isfinite(a.grad).all() and torch.isfinite(shape.grad).all()
    # Continuous across a = 1/2, the end of design 0033.
    half = {k: v.detach()[[0, 0]].clone() for k, v in p.items()}
    half["concentration"] = torch.tensor([0.5, 0.5 + 1e-9], dtype=F64)
    below, above = head.lower_cvar(half, 0.3)
    assert abs(float(above) / float(below) - 1) < 1e-7
    # Continuous across a = 1, where the mean starts to exist.
    near = {k: v.detach()[[3, 3]].clone() for k, v in p.items()}
    near["concentration"] = torch.tensor([1.0, 1.0 + 1e-9], dtype=F64)
    below, above = head.lower_cvar(near, 0.3)
    assert abs(float(above) / float(below) - 1) < 1e-7


def test_quantiles_in_both_tails() -> None:
    head = L.IndependentDagum()
    p = {k: v.expand(4) for k, v in _params(2.0, 0.05, F64).items()}
    levels = (1e-12, 1e-3, 0.5, 1 - 1e-9)
    got = torch.diagonal(head.quantiles(p, levels))
    with mpmath.workdps(40):
        for g, q in zip(got.tolist(), levels, strict=True):
            v = mpmath.mpf(q) ** (1 / mpmath.mpf(0.05))
            want = (1 / v - 1) ** (-mpmath.mpf(0.5))
            assert abs(g / float(want) - 1) < 1e-13, q
    # And the cdf at them, relative in both tails.
    cdf = head.cdf(p, got)
    torch.testing.assert_close(cdf, torch.tensor(levels, dtype=F64), rtol=1e-12, atol=0)


def test_geometric_mean_is_the_scale_statistic() -> None:
    g = torch.Generator().manual_seed(0)
    head = L.IndependentDagum(event_shape=1)
    p = {"scale": torch.full((20000, 1), 3.0, dtype=F64)}
    p["concentration"] = torch.full_like(p["scale"], 0.7)  # no mean
    p["shape"] = torch.full_like(p["scale"], 2.0)
    y = head.sample(p, generator=g)
    head.estimate_target_stats_(y)
    torch.testing.assert_close(head.target_scale, y.log().mean().exp().float().reshape(1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        params = head(torch.zeros(20000, head.input_size))
        kleros.losses.NLLLoss(head)(params, y.float())
    assert math.isfinite(float(head.target_scale))
