"""Temperature scaling of the Bernoulli and categorical heads (designs 0029, 0034)."""

import json
import math

import numpy as np
import pytest
import torch
import torch.distributions as td
import torch.nn as nn
from scipy import optimize

import kleros

LINKS = ("logit", "probit", "cloglog", "cauchit")
HEADS = [("bernoulli", link) for link in LINKS] + [("categorical", None)]


def _head(kind: str, link: str | None, **kwargs: object) -> kleros.layers.DistributionHead:
    if kind == "bernoulli":
        return kleros.layers.IndependentBernoulli(event_shape=2, link=link, **kwargs)
    return kleros.layers.IndependentCategorical(event_shape=2, num_categories=4, **kwargs)


def _data(
    head: kleros.layers.DistributionHead, n: int, temperature: float, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw outputs and targets drawn from the head at ``temperature``, in float64."""
    g = torch.Generator().manual_seed(seed)
    raw = 1.5 * torch.randn(n, head.input_size, generator=g, dtype=torch.float64)
    logits = head._untempered_logits(raw) / temperature  # type: ignore[operator]
    if isinstance(head, kleros.layers.IndependentBernoulli):
        y = torch.rand(logits.shape, generator=g, dtype=torch.float64) < torch.sigmoid(logits)
        return raw, y.double()
    probs = torch.softmax(logits, -1).reshape(-1, logits.shape[-1])
    y = torch.multinomial(probs, 1, generator=g).reshape(logits.shape[:-1])
    return raw, y.double()


def _reference_nll(logits: torch.Tensor, y: torch.Tensor, categorical: bool) -> float:
    """Mean NLL from torch.distributions, the reference of the tests."""
    d = td.Categorical(logits=logits) if categorical else td.Bernoulli(logits=logits)
    return float(-d.log_prob(y).mean())


# ---------------------------------------------------------------- forward


@pytest.mark.parametrize(("kind", "link"), HEADS)
def test_temperature_divides_the_logits(kind: str, link: str | None) -> None:
    cold, warm = _head(kind, link), _head(kind, link, temperature=2.5)
    raw = torch.randn(5, cold.input_size, dtype=torch.float64)
    torch.testing.assert_close(warm(raw)["logits"], cold(raw)["logits"] / 2.5, rtol=1e-12, atol=0)


def test_categorical_temperature_keeps_the_mode() -> None:
    cold, warm = _head("categorical", None), _head("categorical", None, temperature=0.3)
    raw = torch.randn(50, cold.input_size)
    assert torch.equal(cold.mode(cold(raw)), warm.mode(warm(raw)))


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf, True])
@pytest.mark.parametrize(("kind", "link"), HEADS)
def test_invalid_temperature_raises(kind: str, link: str | None, bad: float) -> None:
    with pytest.raises(ValueError, match="needs a finite temperature > 0"):
        _head(kind, link, temperature=bad)


@pytest.mark.parametrize(("kind", "link"), HEADS)
def test_init_bias_reaches_the_probabilities_at_any_temperature(
    kind: str, link: str | None
) -> None:
    head = _head(kind, link, temperature=3.0)
    proj = nn.Linear(4, head.input_size)
    if kind == "bernoulli":
        head.init_bias_(proj, zero_weight=True, probs=torch.tensor([0.15, 0.85]))
        got = head.mean(head(proj(torch.randn(3, 4))))
        want = torch.tensor([0.15, 0.85]).expand(3, 2)
    else:
        probs = torch.tensor([0.1, 0.2, 0.3, 0.4])
        head.init_bias_(proj, zero_weight=True, probs=probs.expand(2, 4))
        got = head.probs(head(proj(torch.randn(3, 4))))  # type: ignore[attr-defined]
        want = probs.expand(3, 2, 4)
    torch.testing.assert_close(got.detach(), want, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(("kind", "link"), HEADS)
def test_state_dict_and_export_kwargs_keep_the_temperature(kind: str, link: str | None) -> None:
    head = _head(kind, link, temperature=1.7)
    assert set(head.state_dict()) == {"temperature", "logit_scale", "logit_bias"}
    fresh = _head(kind, link)
    fresh.load_state_dict(head.state_dict())
    assert float(fresh.temperature) == pytest.approx(1.7)
    kwargs = json.loads(json.dumps(head._constructor_kwargs()))
    assert kwargs["temperature"] == pytest.approx(1.7)
    rebuilt = type(head)(**{**kwargs, "event_shape": tuple(kwargs["event_shape"])})
    raw = torch.randn(3, head.input_size)
    torch.testing.assert_close(rebuilt(raw)["logits"], head(raw)["logits"])


# ---------------------------------------------------------------- fit


@pytest.mark.parametrize(("kind", "link"), HEADS)
def test_fit_finds_the_minimum_of_the_nll(kind: str, link: str | None) -> None:
    head = _head(kind, link)
    raw, y = _data(head, 2000, temperature=1.8)
    mask = torch.rand(y.shape, generator=torch.Generator().manual_seed(1)) < 0.9
    head.fit_calibration_(raw, y, mask)
    logits = head._untempered_logits(raw)[mask]  # type: ignore[operator]

    def nll(log_t: float) -> float:
        return _reference_nll(logits / math.exp(log_t), y[mask], kind == "categorical")

    ref = optimize.minimize_scalar(
        nll, bounds=(-3.0, 3.0), method="bounded", options={"xatol": 1e-10}
    )
    np.testing.assert_allclose(float(head.temperature), math.exp(ref.x), rtol=1e-6)


@pytest.mark.parametrize(("kind", "link"), HEADS)
@pytest.mark.parametrize("true_temperature", [0.5, 2.0])
def test_fit_recovers_the_temperature_of_the_data(
    kind: str, link: str | None, true_temperature: float
) -> None:
    head = _head(kind, link)
    raw, y = _data(head, 10_000, temperature=true_temperature, seed=3)
    head.fit_calibration_(raw, y)
    b = 1 / float(head.temperature)
    logits = head._untempered_logits(raw).flatten(0, 1)  # type: ignore[operator]
    # Standard error of the maximum-likelihood b: 1 / sqrt(n f''(b)).
    _, curvature = head._nll_derivatives(logits, y.flatten())(b)  # type: ignore[attr-defined]
    se = 1 / math.sqrt(y.numel() * curvature)
    assert abs(b - 1 / true_temperature) < 5 * se


@pytest.mark.parametrize(("kind", "link"), HEADS)
def test_fit_does_not_depend_on_the_current_temperature(kind: str, link: str | None) -> None:
    raw, y = _data(_head(kind, link), 1000, temperature=1.5)
    first = float(_head(kind, link).fit_calibration_(raw, y).temperature)
    head = _head(kind, link, temperature=0.2)
    head.fit_calibration_(raw, y)
    assert float(head.temperature) == pytest.approx(first, rel=1e-6)
    head.fit_calibration_(raw.float(), y)  # float32 raw gives the same value to its rounding
    assert float(head.temperature) == pytest.approx(first, rel=1e-5)


def test_fit_ignores_nan_targets() -> None:
    head = _head("bernoulli", "logit")
    raw, y = _data(head, 500, temperature=2.0)
    nan_y = y.clone()
    nan_y[:50] = math.nan
    a = float(head.fit_calibration_(raw, nan_y).temperature)
    b = float(head.fit_calibration_(raw[50:], y[50:]).temperature)
    assert a == pytest.approx(b, rel=1e-6)


# ---------------------------------------------------------------- errors


@pytest.mark.parametrize(("kind", "link"), HEADS)
def test_fit_errors(kind: str, link: str | None) -> None:
    head = _head(kind, link)
    raw, y = _data(head, 200, temperature=1.0)
    with pytest.raises(ValueError, match=r"expects raw of shape \[N\.\.\., input_size\]"):
        head.fit_calibration_(raw[:, :-1], y)
    with pytest.raises(ValueError, match=r"expects raw of shape"):
        head.fit_calibration_(raw[0], y[0])
    with pytest.raises(ValueError, match=r"fit_calibration_ expects y of shape"):
        head.fit_calibration_(raw, y[:, 0])
    bad = y.clone()
    bad[0, 0] = 7.0
    with pytest.raises(ValueError, match="observed targets outside the support"):
        head.fit_calibration_(raw, bad)
    mask = torch.zeros(y.shape[0], dtype=torch.bool)
    with pytest.raises(ValueError, match="found no observed target"):
        head.fit_calibration_(raw, y, mask)
    with pytest.raises(TypeError, match="mask must be a bool tensor"):
        head.fit_calibration_(raw, y, mask.float())
    inf_raw = raw.clone()
    inf_raw[0] = math.nan
    with pytest.raises(ValueError, match="non-finite values in raw"):
        head.fit_calibration_(inf_raw, y)
    assert float(head.temperature) == 1.0  # a failed fit leaves the temperature


@pytest.mark.parametrize(("kind", "link"), HEADS)
def test_fit_rejects_uninformative_and_separating_logits(kind: str, link: str | None) -> None:
    head = _head(kind, link)
    raw, y = _data(head, 500, temperature=1.0)
    # Labels that follow the opposite of the logits: no finite temperature helps.
    with pytest.raises(ValueError, match="only decreases as the temperature grows"):
        if kind == "bernoulli":
            head.fit_calibration_(raw, (head._untempered_logits(raw) < 0).double())  # type: ignore[operator]
        else:
            head.fit_calibration_(raw, head._untempered_logits(raw).argmin(-1).double())  # type: ignore[operator]
    # Labels that the logits predict perfectly: the NLL decreases down to T = 0.
    with pytest.raises(ValueError, match="separate these targets perfectly"):
        if kind == "bernoulli":
            head.fit_calibration_(raw, (head._untempered_logits(raw) > 0).double())  # type: ignore[operator]
        else:
            head.fit_calibration_(raw, head._untempered_logits(raw).argmax(-1).double())  # type: ignore[operator]
