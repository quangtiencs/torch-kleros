import math

import numpy as np
import pytest
import torch
from scipy import special, stats

import kleros


def _head() -> kleros.layers.IndependentVonMises:
    return kleros.layers.IndependentVonMises(event_shape=1)


def test_loc_only_matters_modulo_two_pi() -> None:
    head = _head()
    y = torch.linspace(-math.pi, math.pi, 9, dtype=torch.float64)[:, None]
    k = torch.full((9, 1), 3.0, dtype=torch.float64)
    a = {"loc": torch.full((9, 1), 0.5, dtype=torch.float64), "concentration": k}
    b = {"loc": a["loc"] + 4 * math.pi, "concentration": k}
    for method in ("log_prob", "cdf"):
        torch.testing.assert_close(getattr(head, method)(a, y), getattr(head, method)(b, y))
    torch.testing.assert_close(head.mean(b), a["loc"])
    torch.testing.assert_close(head.quantiles(b, (0.1, 0.9)), head.quantiles(a, (0.1, 0.9)))


def test_central_interval_does_not_wrap_at_the_cut() -> None:
    head = _head()
    p = {
        "loc": torch.tensor([[3.1]], dtype=torch.float64),
        "concentration": torch.tensor([[20.0]], dtype=torch.float64),
    }
    lo, hi = head.quantiles(p, (0.05, 0.95))[0, 0]
    half = stats.vonmises.ppf(0.95, 20.0)
    assert lo < 3.1 < hi and hi > math.pi
    torch.testing.assert_close(hi - lo, torch.tensor(2 * half, dtype=torch.float64))


def test_large_concentration_in_float32() -> None:
    head = _head()
    k = torch.tensor([[1e6]])
    p = {"loc": torch.zeros(1, 1), "concentration": k}
    y = torch.tensor([[1e-3]])
    want = stats.vonmises.logpdf(1e-3, 1e6)
    np.testing.assert_allclose(head.log_prob(p, y).item(), want, rtol=1e-5)
    np.testing.assert_allclose(head.circular_stddev(p).item(), 1e-3, rtol=1e-5)


def test_circular_stddev_matches_scipy() -> None:
    head = kleros.layers.IndependentVonMises(event_shape=5)
    k = torch.tensor([[0.01, 1.0, 10.0, 49.0, 500.0]], dtype=torch.float64)
    p = {"loc": torch.zeros_like(k), "concentration": k}
    r = special.i1e(k.numpy()) / special.i0e(k.numpy())
    np.testing.assert_allclose(head.circular_stddev(p).numpy(), np.sqrt(-2 * np.log(r)), rtol=1e-7)
    with pytest.raises(ValueError, match="does not support the summary 'stddev'"):
        head.stddev(p)


def test_both_samplers_follow_the_cdf() -> None:
    head = _head()
    p = {"loc": torch.tensor([[3.0]]), "concentration": torch.tensor([[2.0]])}
    n = 40_000
    torch.manual_seed(0)
    direct = head.sample(p, (n,))  # torch's rejection sampler
    inverted = head.sample(p, (n,), generator=torch.Generator().manual_seed(0))  # inversion
    m = float(head.mean(p))
    for s in (direct, inverted):
        assert torch.all((s > m - math.pi) & (s <= m + math.pi))
        for q in (0.1, 0.5, 0.9):
            level = head.quantile(p, q)
            frac = (s <= level).double().mean()
            assert abs(frac - q) < 6 * math.sqrt(q * (1 - q) / n)


@pytest.mark.onnx
def test_export_serves_circular_summaries(tmp_path) -> None:
    import onnxruntime as ort

    head = _head()
    proj = torch.nn.Linear(3, head.input_size)
    model = torch.nn.Sequential(proj, head)
    path = tmp_path / "vm.onnx"
    kleros.serving.export_onnx(
        model, torch.randn(4, 3), path, summaries=("mean", "circular_stddev"), quantiles=(0.5,)
    )
    x = torch.randn(9, 3) * 5
    out = ort.InferenceSession(str(path)).run(None, {"x": x.numpy()})
    with torch.no_grad():
        p = model(x)
        want = (head.mean(p), head.circular_stddev(p), head.quantile(p, 0.5))
    for got, ref in zip(out, want, strict=True):
        np.testing.assert_allclose(got, ref.numpy(), rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------- quantiles (design 0023, D1)

_KAPPAS = [1e-6, 1e-3, 0.1, 1.0, 5.0, 19.0, 37.0, 49.99, 50.0, 60.0, 1e3, 1e5]


def _levels(dtype: torch.dtype) -> torch.Tensor:
    info = torch.finfo(dtype)
    tails = [info.tiny, 1e-30, 1e-12, 1e-6, 1 - 1e-6, 1 - info.eps / 2]
    body = torch.linspace(0.001, 0.999, 37, dtype=torch.float64).tolist()
    return torch.tensor(tails + body, dtype=dtype)


@pytest.mark.parametrize(("dtype", "tol"), [(torch.float64, 2e-15), (torch.float32, 3e-7)])
def test_quantiles_reach_the_rounding_of_the_cdf(dtype, tol) -> None:
    # Levels down to the least normal float, where the series is rounding noise: Newton
    # keeps its best evaluated point there instead of leaving for the bracket's middle.
    q = _levels(dtype)
    k = torch.tensor(_KAPPAS, dtype=dtype)[:, None].expand(-1, q.numel())
    head = kleros.layers.IndependentVonMises(event_shape=len(_KAPPAS))
    p = {"loc": torch.zeros(1, len(_KAPPAS), dtype=dtype), "concentration": k[None, :, 0]}
    noise = q[:, None, None].expand(-1, 1, len(_KAPPAS))
    d = head.transform_noise(p, noise)[:, 0, :].T  # [kappa, level]
    assert torch.isfinite(d).all() and (d.abs() <= math.pi).all()
    cdf = kleros._math.vonmises_cdf_at(k.double())
    err = (cdf(d.double()) - q.double()).abs()
    assert err.max() <= tol


def test_quantiles_above_the_switch_are_closed_form() -> None:
    head = _head()
    k = torch.tensor([[50.0], [1e3], [1e7]], dtype=torch.float64)
    p = {"loc": torch.zeros_like(k), "concentration": k}
    levels = (1e-9, 0.05, 0.5, 0.95, 1 - 1e-9)
    q = head.quantiles(p, levels)  # [3, 1, levels]
    for i, level in enumerate(levels):
        np.testing.assert_allclose(head.cdf(p, q[:, :, i]).numpy(), level, rtol=1e-13, atol=2e-16)


def test_quantiles_match_scipy() -> None:
    head = kleros.layers.IndependentVonMises(event_shape=4)
    k = torch.tensor([[0.05, 2.0, 20.0, 45.0]], dtype=torch.float64)
    p = {"loc": torch.zeros_like(k), "concentration": k}
    levels = (0.01, 0.3, 0.5, 0.8, 0.999)
    got = head.quantiles(p, levels)[0].numpy()
    want = np.array([[stats.vonmises.ppf(q, kk) for q in levels] for kk in k[0].tolist()])
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(("dtype", "tol"), [(torch.float64, 1e-9), (torch.float32, 1e-6)])
def test_entropy_against_bessel_functions(dtype, tol) -> None:
    """log(2 pi I0(k)) - k I1(k) / I0(k) with scipy's i0e and i1e, k from 1e-4 to 1e6."""
    head = kleros.layers.IndependentVonMises()
    k = np.array([1e-4, 1e-2, 0.5, 2.0, 10.0, 100.0, 1e4, 1e6])
    p = {"loc": torch.zeros(len(k), dtype=dtype), "concentration": torch.tensor(k, dtype=dtype)}
    want = (
        math.log(2 * math.pi) + np.log(special.i0e(k)) + k * (1 - special.i1e(k) / special.i0e(k))
    )
    got = head.entropy(p).double().numpy()
    np.testing.assert_allclose(got, want, rtol=0, atol=tol * np.maximum(1, np.abs(want)).max())
