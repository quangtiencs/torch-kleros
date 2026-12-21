"""IndependentTweedie: the series of the head against mpmath, and its restrictions.

``test_contract.py`` compares the head with a float64 series at ordinary values; this
file checks powers from 1.05 to 1.95 and event rates from 0.05 to 1e6 against mpmath,
in float64 and float32, where the window of the series starts to stride near ``j = 1``
(``event_rate = 16`` at ``power = 1.95``, design 0031, D7), the gradients, and that the
head has no quantiles and no noise.
"""

import math

import mpmath
import pytest
import torch
import torch.nn as nn

import kleros

L = kleros.layers
F32, F64 = torch.float32, torch.float64

POWERS = (1.05, 1.5, 1.95)
EVENT_RATES = (0.05, 1.0, 16.0, 314.0, 1e4, 1e6)
# Error relative to max(1, |log f|) for the log density, relative for the cdf: the
# bounds of the Notes of the head.
TOLERANCES = {F64: {"log_prob": 1e-12, "cdf": 1e-12}, F32: {"log_prob": 1e-4, "cdf": 1e-4}}


def _targets(power: float, rate: float, few: bool = False) -> list[float]:
    """From 1e-6 to 20 times the mean (1), and -6 to 8 standard deviations around it.

    Each is a float32, so that one reference serves both dtypes. ``few``: three
    standard deviations around the mean and the mean, where a reference is slow.
    """
    sd = 1 / math.sqrt(rate * (2 - power))
    if few:
        ys = {1 + z * sd for z in (-3, 0, 3)}
    else:
        near = {max(1e-6, 1 + z * sd) for z in (-6, -3, -1, 0, 1, 3, 8)}
        ys = near | {1e-6, 1e-3, 0.1, 5.0, 20.0}
    return sorted({float(torch.tensor(y, dtype=F32)) for y in ys})


def _log_density(y: float, rate: float, power: float) -> mpmath.mpf:
    """The series over every j within 14 standard deviations of its mode, in mpmath."""
    y, lam, power = mpmath.mpf(y), mpmath.mpf(rate), mpmath.mpf(power)
    alpha = (2 - power) / (power - 1)
    scale = 1 / (lam * alpha)

    def term(j: int) -> mpmath.mpf:
        a = j * alpha
        return (
            -lam
            + j * mpmath.log(lam)
            - mpmath.loggamma(j + 1)
            + (a - 1) * mpmath.log(y / scale)
            - y / scale
            - mpmath.loggamma(a)
            - mpmath.log(scale)
        )

    mode = lam * y ** (2 - power)
    width = 14 * mpmath.sqrt(mode / (1 + alpha)) + 50
    js = range(max(1, int(mode - width)), int(mode + width) + 1)
    logs = [term(j) for j in js]
    top = max(logs)
    return top + mpmath.log(mpmath.fsum(mpmath.exp(t - top) for t in logs))


def _lower_gamma(a: mpmath.mpf, z: mpmath.mpf) -> mpmath.mpf:
    """P(a, z): its series below a + 1, else 1 - Q by Legendre's continued fraction."""
    pref = mpmath.exp(a * mpmath.log(z) - z - mpmath.loggamma(a))
    eps = mpmath.mpf(10) ** -40
    if z < a + 1:
        term = total = 1 / a
        n = 0
        while term > total * eps:
            n += 1
            term *= z / (a + n)
            total += term
        return pref * total
    tiny = mpmath.mpf(10) ** -300
    b = z + 1 - a
    c, d = 1 / tiny, 1 / b
    f = d
    for i in range(1, 100_000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1 / (tiny if d == 0 else d)
        c = b + an / c
        c = tiny if c == 0 else c
        f *= d * c
        if abs(d * c - 1) < eps:
            break
    return 1 - pref * f


def _cdf(y: float, rate: float, power: float) -> mpmath.mpf:
    y, lam, power = mpmath.mpf(y), mpmath.mpf(rate), mpmath.mpf(power)
    alpha = (2 - power) / (power - 1)
    z = y * lam * alpha
    mode = lam * y ** (2 - power)
    lo = max(1, int(min(lam, mode) - 14 * mpmath.sqrt(max(lam, mode)) - 5))
    hi = int(max(lam, mode) + 14 * mpmath.sqrt(max(lam, mode)) + 60)

    def term(j: int) -> mpmath.mpf:
        log_pois = -lam + j * mpmath.log(lam) - mpmath.loggamma(j + 1)
        return mpmath.exp(log_pois) * _lower_gamma(j * alpha, z)

    return mpmath.exp(-lam) + mpmath.fsum(term(j) for j in range(lo, hi + 1))


def _params(rate: float, n: int, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    return {"rate": torch.ones(n, dtype=dtype), "event_rate": torch.full((n,), rate, dtype=dtype)}


@pytest.fixture(scope="module", autouse=True)
def _precision():
    with mpmath.workdps(30):
        yield


@pytest.mark.parametrize("rate", EVENT_RATES)
@pytest.mark.parametrize("power", POWERS)
def test_log_prob_against_mpmath(power: float, rate: float) -> None:
    head = L.IndependentTweedie(power=power)
    ys = _targets(power, rate)
    want = [float(_log_density(y, rate, power)) for y in ys]
    for dtype in (F64, F32):
        got = head.log_prob(_params(rate, len(ys), dtype), torch.tensor(ys, dtype=dtype))
        for y, g, w in zip(ys, got.tolist(), want, strict=True):
            if w < -700:  # below the smallest float64 density
                continue
            assert abs(g - w) / max(1.0, abs(w)) <= TOLERANCES[dtype]["log_prob"], (y, g, w)


# At 1e4 the reference sums thousands of incomplete gamma functions per target: three
# targets there. At 1e6 it would take minutes.
@pytest.mark.parametrize("rate", EVENT_RATES[:-1])
@pytest.mark.parametrize("power", POWERS)
def test_cdf_against_mpmath(power: float, rate: float) -> None:
    head = L.IndependentTweedie(power=power)
    ys = _targets(power, rate, few=rate > 1e3)
    want = [float(_cdf(y, rate, power)) for y in ys]
    for dtype in (F64, F32):
        got = head.cdf(_params(rate, len(ys), dtype), torch.tensor(ys, dtype=dtype))
        for y, g, w in zip(ys, got.tolist(), want, strict=True):
            if w < torch.finfo(dtype).tiny:
                continue
            assert abs(g / w - 1) <= TOLERANCES[dtype]["cdf"], (y, g, w)


def test_mass_at_zero() -> None:
    head = L.IndependentTweedie(power=1.5)
    p = _params(2.0, 3, F64)
    y = torch.tensor([-1.0, 0.0, 0.0])
    torch.testing.assert_close(head.log_prob(p, y.double())[1:], torch.full((2,), -2.0).double())
    assert head.log_prob(p, y.double())[0] == -math.inf
    want = torch.tensor([0.0, 1.0, 1.0], dtype=F64) * math.exp(-2.0)
    torch.testing.assert_close(head.cdf(p, y.double()), want)
    assert torch.all(head.cdf_below(p, y.double()) == 0)


@pytest.mark.parametrize("power", POWERS)
def test_density_is_the_derivative_of_the_cdf(power: float) -> None:
    head = L.IndependentTweedie(power=power)
    p = {
        "rate": torch.tensor([0.5, 2.0, 1.0, 3.0], dtype=F64),
        "event_rate": torch.tensor([0.2, 1.5, 30.0, 500.0], dtype=F64),
    }
    y = torch.tensor([0.3, 2.5, 0.8, 3.1], dtype=F64, requires_grad=True)
    (grad,) = torch.autograd.grad(head.cdf(p, y).sum(), y)
    torch.testing.assert_close(grad, head.log_prob(p, y.detach()).exp(), rtol=1e-10, atol=0)


@pytest.mark.parametrize("method", ["log_prob", "cdf"])
def test_gradients_match_finite_differences(method: str) -> None:
    head = L.IndependentTweedie(event_shape=4, power=1.6)
    raw = torch.tensor([[0.3, -1.0, 2.0, 0.5, -2.0, 0.0, 3.0, 6.0]], dtype=F64)
    y = torch.tensor([[0.7, 0.1, 9.0, 1.6]], dtype=F64)

    def f(r: torch.Tensor) -> torch.Tensor:
        return getattr(head, method)(head(r), y).sum()

    torch.autograd.gradcheck(f, (raw.requires_grad_(),), eps=1e-6, atol=1e-7, rtol=1e-5)


@pytest.mark.parametrize("power", [1.0, 2.0, 0.5, 2.5, math.nan])
def test_power_validated(power: float) -> None:
    with pytest.raises(ValueError, match=r"needs a power in \(1, 2\)"):
        L.IndependentTweedie(power=power)


def test_no_quantiles_and_no_noise(tmp_path) -> None:
    head = L.IndependentTweedie(event_shape=2, power=1.5)
    p = head(torch.zeros(3, head.input_size))
    for call, name in (
        (lambda: head.quantile(p, 0.5), "quantiles"),
        (lambda: head.base_noise(p, (2,)), "base_noise"),
        (lambda: head.transform_noise(p, torch.zeros(2, 3, 2)), "transform_noise"),
    ):
        with pytest.raises(NotImplementedError, match=f"has no {name}: .*head.cdf"):
            call()
    with pytest.raises(NotImplementedError, match=r"q = z.quantile\(level, dim=0\)"):
        head.upper_cvar(p, 0.9)
    model = nn.Sequential(nn.Linear(4, head.input_size), head)
    x = torch.randn(5, 4)
    with pytest.raises(NotImplementedError, match="has no quantiles"):
        kleros.serving.export_onnx(model, x, tmp_path / "q.onnx", quantiles=(0.5,))
    with pytest.raises(NotImplementedError, match="has no base_noise"):
        kleros.serving.export_onnx(model, x, tmp_path / "n.onnx", noise_input=True)


@pytest.mark.onnx
def test_onnx_serves_the_defaults(tmp_path) -> None:
    import onnxruntime as ort

    torch.manual_seed(0)
    head = L.IndependentTweedie(event_shape=2, power=1.5, target_scale=30.0)
    model = nn.Sequential(nn.Linear(4, head.input_size), head)
    path = tmp_path / "head.onnx"
    kleros.serving.export_onnx(model, torch.randn(8, 4), path)
    x = torch.cat([torch.randn(11, 4), torch.full((2, 4), 40.0), torch.full((2, 4), -40.0)])
    out = ort.InferenceSession(str(path)).run(None, {"x": x.numpy()})
    assert len(out) == 1  # the mean only: no quantiles by default
    with torch.no_grad():
        want = head.mean(model(x))
    torch.testing.assert_close(torch.from_numpy(out[0]), want, rtol=1e-4, atol=3e-4)
