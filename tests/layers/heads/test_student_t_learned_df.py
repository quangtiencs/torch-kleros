"""Formulas specific to IndependentStudentTLearnedDf (design 0013)."""

import math

import pytest
import torch
from scipy import special, stats

import kleros
from kleros.layers.heads.student_t_learned_df import (
    DF_DELTA,
    DF_MAX,
    DF_MIN,
    df_from_raw,
    log_norm,
    raw_from_df,
)


def _head_with_df(df: list[float], dtype: torch.dtype = torch.float64):
    head = kleros.layers.IndependentStudentTLearnedDf(event_shape=len(df)).to(dtype)
    with torch.no_grad():
        head.df_raw.copy_(torch.tensor([raw_from_df(v) for v in df], dtype=dtype))
    return head


def _exact_log_norm(df: torch.Tensor) -> torch.Tensor:
    d = df.double()
    return torch.lgamma((d + 1) / 2) - torch.lgamma(d / 2) - 0.5 * torch.log(d * math.pi)


def _exact_log_norm_grad(df: float) -> float:
    return 0.5 * (special.digamma((df + 1) / 2) - special.digamma(df / 2)) - 0.5 / df


def test_df_starts_at_five() -> None:
    head = kleros.layers.IndependentStudentTLearnedDf(event_shape=(2, 3))
    assert head.df.shape == (2, 3)
    torch.testing.assert_close(head.df.detach(), torch.full((2, 3), 5.0))


def test_link_is_bounded_and_inverted() -> None:
    theta = torch.tensor([-1e4, -50.0, 0.0, 5.0, 50.0, 1e4], requires_grad=True)
    df = df_from_raw(theta)
    assert torch.isfinite(df).all()
    assert bool((df > DF_MIN).all()) and bool((df <= DF_MAX).all())
    df.sum().backward()
    assert theta.grad is not None and torch.isfinite(theta.grad).all()
    for v in (2.01, 3.0, 5.0, 30.0, 500.0):
        back = df_from_raw(torch.tensor(raw_from_df(v), dtype=torch.float64))
        assert float(back) == pytest.approx(v, rel=1e-12)


def test_log_norm_matches_lgamma_in_float64() -> None:
    df = torch.tensor([2.0 + DF_DELTA, 2.5, 5.0, 19.99, 20.0, 20.01, 100.0, 999.0])
    df = df.double()
    torch.testing.assert_close(log_norm(df), _exact_log_norm(df), rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("df", [5.0, 20.0, 100.0, 1000.0])
def test_log_norm_and_its_gradient_are_accurate_in_float32(df: float) -> None:
    x = torch.tensor(df, requires_grad=True)
    value = log_norm(x)
    value.backward()
    assert float(value.detach()) == pytest.approx(float(_exact_log_norm(x.detach())), abs=1e-6)
    # In float32 the difference of two lgamma loses 5 % of this gradient at df = 1000.
    assert float(x.grad) == pytest.approx(_exact_log_norm_grad(df), rel=1e-4)


def test_log_prob_matches_torch_across_df() -> None:
    df = [2.01, 2.5, 4.0, 19.9, 20.0, 60.0, 999.0]
    head = _head_with_df(df)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        p = head(torch.randn(16, head.input_size, generator=g, dtype=torch.float64))
    y = torch.randn(16, len(df), generator=g, dtype=torch.float64) * 3
    expected = torch.distributions.StudentT(p["df"], p["loc"], p["scale"]).log_prob(y)
    torch.testing.assert_close(head.log_prob(p, y), expected, rtol=1e-6, atol=1e-9)
    torch.testing.assert_close(p["df"][0], torch.tensor(df, dtype=torch.float64))


def test_gradients_are_finite_at_the_location() -> None:
    head = _head_with_df([3.0, 500.0], torch.float32)
    raw = torch.randn(4, head.input_size, requires_grad=True)
    p = head(raw)
    y = p["loc"].detach().clone()  # z = 0, where a masked target sits
    head.log_prob(p, y).sum().backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all()
    assert head.df_raw.grad is not None and torch.isfinite(head.df_raw.grad).all()


def test_stddev_and_summaries() -> None:
    head = _head_with_df([2.5, 10.0])
    assert head.supported_summaries() == ("mean", "stddev", "entropy")
    p = {
        "loc": torch.tensor([[1.0, -1.0]], dtype=torch.float64),
        "scale": torch.tensor([[2.0, 0.5]], dtype=torch.float64),
        "df": torch.tensor([[2.5, 10.0]], dtype=torch.float64),
    }
    expected = torch.tensor([[2.0 * math.sqrt(5.0), 0.5 * math.sqrt(10 / 8)]], dtype=torch.float64)
    torch.testing.assert_close(head.stddev(p), expected)
    torch.testing.assert_close(head.mean(p), p["loc"])


def test_quantiles_follow_the_current_df() -> None:
    head = _head_with_df([3.0, 40.0])
    levels = (1e-4, 0.05, 0.5, 0.95, 1 - 1e-4)
    with torch.no_grad():
        p = head(torch.zeros(2, head.input_size, dtype=torch.float64))
    q = head.quantiles(p, levels)
    n = {k: v.numpy() for k, v in p.items()}
    for i, level in enumerate(levels):
        ref = stats.t.ppf(level, n["df"], n["loc"], n["scale"])
        torch.testing.assert_close(q[..., i], torch.from_numpy(ref), rtol=1e-6, atol=1e-9)
    # Nothing is cached: new weights give new quantiles, also in eval mode.
    head.eval()
    other = _head_with_df([10.0, 4.0])
    head.load_state_dict(other.state_dict())
    with torch.no_grad():
        p = head(torch.zeros(2, head.input_size, dtype=torch.float64))
    ref = stats.t.ppf(0.95, [10.0, 4.0], p["loc"].numpy(), p["scale"].numpy())
    torch.testing.assert_close(head.quantile(p, 0.95), torch.from_numpy(ref), rtol=1e-6, atol=0)


def test_df_is_a_weight_of_the_head() -> None:
    head = _head_with_df([7.0], torch.float32)
    assert [name for name, _ in head.named_parameters()] == ["df_raw"]
    fresh = kleros.layers.IndependentStudentTLearnedDf(event_shape=1)
    fresh.load_state_dict(head.state_dict())
    torch.testing.assert_close(fresh.df, head.df)
    with pytest.raises(ValueError, match="init_bias_"):
        head.init_bias_(torch.nn.Linear(2, head.input_size), df=3.0)


def test_rsample_gradient_in_df_is_unbiased() -> None:
    """E|T| for T ~ t(df): the mean of per-draw gradients against the exact derivative."""
    df, n = 5.0, 200_000

    def mean_abs(v: float) -> float:
        log_c = math.lgamma((v + 1) / 2) - math.lgamma(v / 2)
        return 2 * math.sqrt(v) * math.exp(log_c) / (math.sqrt(math.pi) * (v - 1))

    head = kleros.layers.IndependentStudentTLearnedDf()
    nu = torch.full((n,), df, dtype=torch.float64, requires_grad=True)
    p = {
        "loc": torch.zeros(n, dtype=torch.float64),
        "scale": torch.ones(n, dtype=torch.float64),
        "df": nu,
    }
    draws = head.rsample(p, generator=torch.Generator().manual_seed(0))
    draws.abs().sum().backward()
    assert nu.grad is not None
    per_draw = nu.grad
    exact = (mean_abs(df + 1e-5) - mean_abs(df - 1e-5)) / 2e-5
    tol = 6 * float(per_draw.std()) / math.sqrt(n)
    assert abs(float(per_draw.mean()) - exact) < tol
    a = draws.detach().abs()
    assert abs(float(a.mean()) - mean_abs(df)) < 6 * float(a.std()) / n**0.5


def test_base_noise_uses_the_current_df() -> None:
    head = _head_with_df([3.0, 30.0], torch.float32)
    with torch.no_grad():
        p = head(torch.zeros(1, head.input_size))
    noise = head.base_noise(p, (40_000,), generator=torch.Generator().manual_seed(0))
    for i, df in enumerate((3.0, 30.0)):
        x = noise[:, 0, i].double().numpy()
        # Kolmogorov-Smirnov against the t distribution of that df.
        assert stats.kstest(x, stats.t(df).cdf).pvalue > 1e-3


def test_no_crps() -> None:
    head = kleros.layers.IndependentStudentTLearnedDf()
    assert not head.has_crps
    with pytest.raises(NotImplementedError, match="NLLLoss"):
        kleros.losses.CRPSLoss(head)


def test_df_learns_heavy_tails() -> None:
    torch.manual_seed(0)
    y = torch.distributions.StudentT(3.0).sample((20_000, 1))
    head = kleros.layers.IndependentStudentTLearnedDf(event_shape=1)
    raw = torch.nn.Parameter(torch.zeros(1, head.input_size))
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam([raw, *head.parameters()], lr=0.05)
    for _ in range(300):
        optimizer.zero_grad()
        loss_fn(head(raw.expand(len(y), -1)), y).backward()
        optimizer.step()
    assert 2.5 < float(head.df.detach()) < 3.6


@pytest.mark.onnx
def test_exported_graph_has_no_special_function(tmp_path) -> None:
    onnx = pytest.importorskip("onnx")
    head = _head_with_df([3.0, 25.0], torch.float32)
    model = torch.nn.Sequential(torch.nn.Linear(3, head.input_size), head)
    path = tmp_path / "t.onnx"
    kleros.serving.export_onnx(
        model, torch.randn(4, 3), path, summaries=("mean", "stddev"), quantiles=(0.1, 0.9)
    )
    ops = {n.op_type for n in onnx.load(path).graph.node}
    assert not ops & {"Lgamma", "Loop", "Erf"}
    assert head._frozen_df is None  # the exporter left the block
