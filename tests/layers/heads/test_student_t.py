import math

import mpmath
import pytest
import torch
from scipy import stats

import kleros
from kleros.layers.heads.student_t import standard_from_log_tail, standard_log_tail


def test_df_validated() -> None:
    for df in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="df > 0"):
            kleros.layers.IndependentStudentT(df=df)


@pytest.mark.parametrize(
    ("df", "supported", "defaults"),
    [
        (0.5, ("entropy",), ()),
        (1.0, ("entropy",), ()),
        (1.5, ("mean", "entropy"), ("mean",)),
        (3.0, ("mean", "stddev", "entropy"), ("mean",)),
    ],
)
def test_summaries_by_df(df, supported, defaults) -> None:
    head = kleros.layers.IndependentStudentT(df=df)
    assert head.supported_summaries() == supported
    assert head.default_summaries() == defaults
    assert head.default_quantiles() == (0.5, 0.9)


def test_quantiles_follow_scipy_for_small_df() -> None:
    head = kleros.layers.IndependentStudentT(df=0.5)
    p = {
        "loc": torch.tensor([1.0], dtype=torch.float64),
        "scale": torch.tensor([2.0], dtype=torch.float64),
    }
    q = head.quantiles(p, (0.001, 0.999))
    expected = 1.0 + 2.0 * stats.t.ppf([0.001, 0.999], 0.5)
    torch.testing.assert_close(q[0], torch.tensor(expected, dtype=torch.float64))


def test_repr_and_error_messages_name_df() -> None:
    head = kleros.layers.IndependentStudentT(df=4.0, event_shape=1)
    assert repr(head) == "IndependentStudentT(event_shape=1, df=4.0)"
    with pytest.raises(ValueError, match=r"IndependentStudentT\(event_shape=1, df=4.0\) expects 2"):
        head(torch.zeros(1, 3))


def test_exported_quantiles_are_constants(tmp_path) -> None:
    onnx = pytest.importorskip("onnx")
    head = kleros.layers.IndependentStudentT(df=3.0, event_shape=1)
    model = torch.nn.Sequential(torch.nn.Linear(3, head.input_size), head)
    path = tmp_path / "t.onnx"
    kleros.serving.export_onnx(model, torch.randn(4, 3), path, summaries=("stddev",))
    ops = {n.op_type for n in onnx.load(path).graph.node}
    assert not ops & {"Erf", "Lgamma", "Loop"}


def test_cdf_without_scipy_matches_scipy_in_float32() -> None:
    for df in (0.5, 1.0, 3.0, 30.0, 1e4):
        head = kleros.layers.IndependentStudentT(df=df)
        t = torch.linspace(float(stats.t.ppf(1e-4, df)), float(stats.t.ppf(1 - 1e-4, df)), 801)
        p = {"loc": torch.zeros(801), "scale": torch.ones(801)}
        err = (head.cdf(p, t).double() - torch.as_tensor(stats.t.cdf(t.double().numpy(), df))).abs()
        assert err.max() <= 1e-6, df


@pytest.mark.parametrize("df", [3.0, 30.0, 300.0, 1000.0, 3000.0])
@pytest.mark.parametrize("learned", [False, True])
def test_float32_cdf_keeps_the_lower_tail_for_large_df(df: float, learned: bool) -> None:
    # 1 - I of the symmetric betainc series cancelled once the tail was small: 3.8e-6
    # instead of 2e-31 at z = -12, df = 1000, and 3e-5 at worst for the learned df.
    if learned and df >= 1000:
        df = 999.0  # the learned df stays below 1000
    head = (
        kleros.layers.IndependentStudentTLearnedDf()
        if learned
        else kleros.layers.IndependentStudentT(df=df)
    )
    z = torch.cat([torch.linspace(-60, 60, 6001), -torch.logspace(-6, 18, 300)])
    p = {"loc": torch.zeros_like(z), "scale": torch.ones_like(z)}
    if learned:
        p["df"] = torch.full_like(z, df)
    got = head.cdf(p, z).double().numpy()
    ref = stats.t.cdf(z.double().numpy(), float(torch.tensor(df)))
    assert abs(got - ref).max() <= 7e-7
    tail = (ref > 1e-30) & (ref < 1e-3)
    assert (abs(got - ref)[tail] / ref[tail]).max() <= 3e-5


@pytest.mark.parametrize(
    ("dtype", "tol"), [(torch.float64, 1e-7), (torch.float32, 2e-6)], ids=["f64", "f32"]
)
@pytest.mark.parametrize("df", [0.5, 3.0, 9.5, 10.0, 30.0, 300.0, 1e4, 1e6])
def test_log_tail_and_its_inverse_keep_relative_accuracy(df, dtype, tol) -> None:
    """The tail stays accurate for every df, also where the beta series would cancel."""
    floor = math.log(torch.finfo(dtype).tiny)
    t = torch.logspace(-2, 6, 120, dtype=torch.float64)
    ref = torch.as_tensor(stats.t.logsf(t.numpy(), df))
    # Below df = 10 the tail is linear and stops at the smallest normal float.
    keep = torch.isfinite(ref) & (ref > -700) & ((ref > floor) if df < 10 else True)
    t, ref = t[keep], ref[keep]
    # The float32 beta series loses digits as df nears 10, where Hill's transform takes over.
    tol = 3e-5 if dtype == torch.float32 and df < 10 else tol
    got = standard_log_tail(t.to(dtype), df).double()
    assert torch.all((got - ref).abs() <= tol * ref.abs().clamp(min=1.0))
    back = standard_from_log_tail(ref.to(dtype), df).double()
    assert torch.all((back - t).abs() <= 50 * tol * t)


def _exact_t(log_tail: float, df: float) -> float:
    mpmath.mp.dps = 40

    def f(u):
        x = df / (df + mpmath.e ** (2 * u))
        return mpmath.log(0.5 * mpmath.betainc(df / 2, 0.5, 0, x, regularized=True)) - log_tail

    return float(mpmath.e ** mpmath.findroot(f, -log_tail / df))


@pytest.mark.parametrize(
    ("dtype", "tails", "rtol"),
    [(torch.float64, (-800.0, -2000.0), 1e-12), (torch.float32, (-120.0, -300.0), 2e-5)],
    ids=["f64", "f32"],
)
def test_log_tail_beyond_the_smallest_float(dtype, tails, rtol) -> None:
    """Below log(tiny) the betainc series stopped; the Chebyshev tail does not (design 0023).

    A log tail of float32 is exact to ``eps |log tail|``, so ``t`` to ``eps |log tail| / df``.
    """
    for lt in tails:
        exact = _exact_t(lt, 5.0)
        got = standard_from_log_tail(torch.tensor([lt], dtype=dtype), 5.0).item()
        assert abs(got - exact) <= rtol * exact
        back = standard_log_tail(torch.tensor([exact], dtype=dtype), 5.0).item()
        assert abs(back - lt) <= rtol * abs(lt)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["f64", "f32"])
@pytest.mark.parametrize("df", [0.5, 4.0, 30.0, 300.0])
def test_log_tail_gradient_is_finite(df, dtype) -> None:
    if kleros._math.student_t_cdf_chebyshev(df, dtype) is None:
        pytest.skip("the betainc fallback, whose gradient overflows far out, is not covered")
    top = math.log10(torch.finfo(dtype).max) - 1
    t = torch.cat([torch.zeros(1), torch.logspace(-30, top, 200, dtype=torch.float64)])
    t = t.to(dtype).requires_grad_(True)
    (grad,) = torch.autograd.grad(standard_log_tail(t, df).sum(), t)
    assert torch.isfinite(grad).all()
    assert (grad[1:] <= 0).all()  # the tail falls
