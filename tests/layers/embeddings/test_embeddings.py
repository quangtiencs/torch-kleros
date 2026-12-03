"""Numerical embeddings: formulas against explicit references, shapes, persistence, errors."""

import math
import warnings

import pytest
import torch
import torch.nn as nn

import kleros

L = kleros.layers


def _train(n: int = 2000, seed: int = 0) -> torch.Tensor:
    """Four features: a large offset, few distinct values, skewed, binary."""
    g = torch.Generator().manual_seed(seed)
    return torch.stack(
        [
            torch.randn(n, generator=g, dtype=torch.float64) * 1e3 + 2.5e5,
            torch.randint(0, 5, (n,), generator=g).double(),
            torch.randn(n, generator=g, dtype=torch.float64).exp(),
            (torch.rand(n, generator=g, dtype=torch.float64) > 0.5).double(),
        ],
        1,
    )


def _estimate(layer, x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the binary feature has one bin
        return layer.estimate_bins_(x)


def _reference_bins(x: torch.Tensor, num_bins: int) -> list[torch.Tensor]:
    """Paper, section 3.2.1: quantile edges, repeated ones merged (torch.quantile)."""
    levels = torch.linspace(0.0, 1.0, num_bins + 1, dtype=torch.float64)
    return [torch.quantile(col, levels).unique() for col in x.T]


def _reference_ple(x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """Paper, equation 1, for one feature: [1, ..., 1, (x - b) / w, 0, ..., 0]."""
    T = len(edges) - 1
    out = torch.empty(*x.shape, T, dtype=torch.float64)
    for t in range(T):
        e = (x - edges[t]) / (edges[t + 1] - edges[t])
        if T > 1:
            e = e.clamp(max=1.0) if t == 0 else e
            e = e.clamp(min=0.0) if t == T - 1 else e
            e = e.clamp(0.0, 1.0) if 0 < t < T - 1 else e
        out[..., t] = e
    return out


# ---------------------------------------------------------------- linear and periodic


def test_linear_embeddings_formula() -> None:
    torch.manual_seed(0)
    layer = L.LinearEmbeddings(num_features=3, embedding_dim=5).double()
    x = torch.randn(4, 2, 3, dtype=torch.float64)
    want = layer.weight * x[..., None] + layer.bias
    torch.testing.assert_close(layer(x), want, rtol=1e-6, atol=0)
    relu = L.LinearReLUEmbeddings(num_features=3, embedding_dim=5).double()
    relu.linear.load_state_dict(layer.state_dict())
    torch.testing.assert_close(relu(x), want.clamp(min=0), rtol=1e-6, atol=0)
    assert layer.output_shape == relu.output_shape == (3, 5)
    assert layer.weight.abs().max() <= 5**-0.5


@pytest.mark.parametrize(("lite", "activation"), [(True, True), (False, True), (False, False)])
def test_periodic_embeddings_formula(lite: bool, activation: bool) -> None:
    torch.manual_seed(0)
    layer = L.PeriodicEmbeddings(
        num_features=3,
        embedding_dim=4,
        num_frequencies=5,
        frequency_init_scale=0.5,
        activation=activation,
        lite=lite,
    ).double()
    x = torch.randn(6, 3, dtype=torch.float64)
    c = layer.periodic.weight
    want = []
    for i in range(3):
        phase = 2 * math.pi * c[i] * x[:, i, None]
        v = torch.cat([torch.cos(phase), torch.sin(phase)], 1)
        if lite:
            e = v @ layer.linear.weight.T + layer.linear.bias
        else:
            e = v @ layer.linear.weight[i] + layer.linear.bias[i]
        want.append(e.clamp(min=0) if activation else e)
    torch.testing.assert_close(layer(x), torch.stack(want, 1), rtol=1e-6, atol=1e-12)


def test_periodic_frequencies_start_truncated_normal() -> None:
    torch.manual_seed(0)
    sigma = 0.3
    c = L.PeriodicEmbeddings(
        num_features=50, num_frequencies=200, frequency_init_scale=sigma, lite=True
    ).periodic.weight.detach()
    assert c.abs().max() <= 3 * sigma
    # std of N(0, s²) truncated at ±3s is 0.9865 s; 10000 draws: standard error 0.7 %
    assert abs(c.std().item() / (0.9865 * sigma) - 1) < 0.03


def test_periodic_phase_stays_float32_under_autocast() -> None:
    torch.manual_seed(0)
    layer = L.PeriodicEmbeddings(num_features=2, frequency_init_scale=5.0, lite=False)
    x = 3 * torch.randn(16, 2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        phases = layer.periodic(x)
    assert phases.dtype == torch.float32
    torch.testing.assert_close(phases, layer.periodic(x))


def test_per_feature_linear_matches_a_loop() -> None:
    torch.manual_seed(0)
    layer = L.PeriodicEmbeddings(num_features=3, num_frequencies=4, lite=False).double()
    v = torch.randn(2, 5, 3, 8, dtype=torch.float64)
    want = torch.stack(
        [v[..., i, :] @ layer.linear.weight[i] + layer.linear.bias[i] for i in range(3)], -2
    )
    torch.testing.assert_close(layer.linear(v), want, rtol=1e-6, atol=1e-12)


# ---------------------------------------------------------------- piecewise linear


@pytest.mark.parametrize("num_bins", [2, 7, 48])
def test_bins_are_the_quantiles_of_the_paper(num_bins: int) -> None:
    x = _train()
    layer = _estimate(L.PiecewiseLinearEncoding(num_features=4, num_bins=num_bins).double(), x)
    for i, want in enumerate(_reference_bins(x, num_bins)):
        count = int(layer.bin_counts[i])
        assert count == len(want) - 1
        torch.testing.assert_close(layer.bin_edges[i, : count + 1], want, rtol=0, atol=0)
        assert (layer.bin_edges[i, count:] == want[-1]).all()  # padding repeats the last edge


@pytest.mark.parametrize("num_bins", [2, 7, 48])
def test_encoding_is_equation_1_with_padding(num_bins: int) -> None:
    x_train = _train()
    layer = _estimate(
        L.PiecewiseLinearEncoding(num_features=4, num_bins=num_bins).double(), x_train
    )
    x = torch.cat([x_train[:50], 3 * x_train[:50] - 7])  # inside and outside the edges
    got = layer(x).reshape(len(x), 4, num_bins)
    for i, edges in enumerate(_reference_bins(x_train, num_bins)):
        want = _reference_ple(x[:, i], edges)
        T = want.shape[-1]
        scale = (edges.abs().max() / (edges.diff().min())).item()
        torch.testing.assert_close(got[:, i, : T - 1], want[:, :-1], rtol=1e-6, atol=1e-13 * scale)
        torch.testing.assert_close(got[:, i, -1], want[:, -1], rtol=1e-6, atol=1e-13 * scale)
        assert (got[:, i, T - 1 : -1] == 0).all()  # padding
    assert layer.output_shape == (4 * num_bins,)


def test_single_bin_is_min_max_scaling_and_warns() -> None:
    # 10 ones in 100 rows: every inner quantile is 0, so the edges are {0, 1}.
    x = torch.stack([torch.randn(100), (torch.arange(100) >= 90).float()], 1)
    layer = L.PiecewiseLinearEncoding(num_features=2, num_bins=4)
    with pytest.warns(UserWarning, match=r"features \[1\] have a single bin"):
        layer.estimate_bins_(x)
    out = layer(torch.tensor([[0.0, -1.0], [0.0, 3.0]])).reshape(2, 2, 4)
    torch.testing.assert_close(out[:, 1], torch.tensor([[0.0, 0, 0, -1], [0, 0, 0, 3]]))


def test_centred_offset_keeps_float32_digits() -> None:
    # Edges near 2.5e5, 0.3 apart: x / w (about 8e5) - b / w keeps 1/16 of a bin in
    # float32, while (x - b) / w is exact up to one rounding.
    x_train = (2.5e5 + 0.3 * torch.arange(1001, dtype=torch.float64))[:, None].float()
    layer = L.PiecewiseLinearEncoding(num_features=1, num_bins=1000).estimate_bins_(x_train)
    x = x_train[:-1] + 0.1
    edges = layer.bin_edges[0].double()
    want = _reference_ple(x[:, 0].double(), edges)
    got = layer(x).double()
    torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)
    # Row k lies in bin k; rtdl_num_embeddings' form there, in float32:
    w = 1 / edges.diff().float()
    naive = (x[:, 0] * w - edges[:-1].float() * w).double()
    own = want.diagonal()
    assert ((own > 0.25) & (own < 0.4)).all()  # 0.1 into bins about 0.3 wide
    assert (naive - own).abs().max() > 1e-2


def test_more_than_2_pow_24_rows_is_not_a_limit() -> None:
    # torch.quantile refuses inputs with more than 2**24 elements; the sort does not.
    x = torch.rand(2**24 + 8, 1)
    layer = L.PiecewiseLinearEncoding(num_features=1, num_bins=4).estimate_bins_(x)
    assert int(layer.bin_counts[0]) == 4


@pytest.mark.parametrize("version", ["A", "B"])
@pytest.mark.parametrize("activation", [False, True])
def test_embeddings_formula(version: str, activation: bool) -> None:
    torch.manual_seed(0)
    x_train = _train()
    layer = L.PiecewiseLinearEmbeddings(
        num_features=4, embedding_dim=3, num_bins=8, activation=activation, version=version
    ).double()
    _estimate(layer, x_train)
    nn.init.normal_(layer.linear.weight)
    x = x_train[:40]
    ple = layer._encode(x)
    want = torch.einsum("bfi,fio->bfo", ple, layer.linear.weight)
    if version == "A":
        want = want + layer.linear.bias
    want = want.clamp(min=0) if activation else want
    if version == "B":
        assert layer.linear.bias is None
        want = want + layer.linear0.weight * x[..., None] + layer.linear0.bias
    torch.testing.assert_close(layer(x), want, rtol=1e-6, atol=1e-9)


def test_version_b_starts_as_a_linear_embedding() -> None:
    torch.manual_seed(0)
    layer = _estimate(
        L.PiecewiseLinearEmbeddings(num_features=4, embedding_dim=3, activation=True), _train()
    )
    x = torch.randn(10, 4)
    torch.testing.assert_close(layer(x), layer.linear0(x))
    assert (layer.linear.weight == 0).all()


def test_any_batch_shape() -> None:
    layer = _estimate(L.PiecewiseLinearEmbeddings(num_features=4, embedding_dim=3), _train())
    assert layer(torch.randn(2, 5, 4)).shape == (2, 5, 4, 3)
    assert layer(torch.randn(4)).shape == (4, 3)


def test_state_dict_loads_into_a_fresh_layer() -> None:
    torch.manual_seed(0)
    layer = _estimate(
        L.PiecewiseLinearEmbeddings(num_features=4, embedding_dim=3, num_bins=8), _train()
    )
    nn.init.normal_(layer.linear.weight)
    state = layer.state_dict()
    assert {"bin_edges", "bin_counts", "bins_estimated"} <= set(state)
    assert not any(k.startswith("_") for k in state)  # derived buffers are rebuilt
    fresh = L.PiecewiseLinearEmbeddings(num_features=4, embedding_dim=3, num_bins=8)
    fresh.load_state_dict(state)
    x = torch.randn(7, 4) * 1e3 + 2.5e5
    torch.testing.assert_close(fresh(x), layer(x), rtol=0, atol=0)


def test_forward_raises_until_the_bins_are_estimated() -> None:
    layer = L.PiecewiseLinearEncoding(num_features=2)
    with pytest.raises(ValueError, match=r"has no bin edges yet; call estimate_bins_\(x_train\)"):
        layer(torch.zeros(3, 2))
    layer.load_state_dict(L.PiecewiseLinearEncoding(num_features=2).state_dict())
    with pytest.raises(ValueError, match="has no bin edges yet"):
        layer(torch.zeros(3, 2))


def test_float64_buffers_and_inputs_give_float64() -> None:
    layer = _estimate(L.PiecewiseLinearEncoding(num_features=4).double(), _train())
    assert layer(_train()[:3]).dtype == torch.float64
    layer32 = _estimate(L.PiecewiseLinearEncoding(num_features=4), _train())
    assert layer32(_train()[:3]).dtype == torch.float64  # promoted, like head methods
    assert layer32(_train()[:3].float()).dtype == torch.float32


def test_compiles_with_fullgraph() -> None:
    torch._dynamo.reset()
    torch.manual_seed(0)
    model = nn.Sequential(
        _estimate(L.PiecewiseLinearEmbeddings(num_features=4, embedding_dim=3), _train().float()),
        nn.Flatten(),
    )
    x = _train()[:8].float()
    compiled = torch.compile(model, fullgraph=True, backend="eager")
    torch.testing.assert_close(compiled(x), model(x))


def test_gradients_reach_every_trained_weight() -> None:
    torch.manual_seed(0)
    x_train = _train().float()
    x_train = (x_train - x_train.mean(0)) / x_train.std(0)
    for layer in (
        L.PeriodicEmbeddings(num_features=4, lite=False),
        _estimate(L.PiecewiseLinearEmbeddings(num_features=4, embedding_dim=3), x_train),
    ):
        layer(x_train[:64]).square().sum().backward()
        for name, p in layer.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name


# ---------------------------------------------------------------- errors


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: L.LinearEmbeddings(num_features=0, embedding_dim=2), "int num_features >= 1"),
        (lambda: L.LinearReLUEmbeddings(num_features=2, embedding_dim=2.0), "int embedding_dim"),
        (lambda: L.PeriodicEmbeddings(num_features=2, lite=True, activation=False), "lite=True"),
        (
            lambda: L.PeriodicEmbeddings(num_features=2, frequency_init_scale=0.0, lite=True),
            "finite frequency_init_scale > 0",
        ),
        (lambda: L.PeriodicEmbeddings(num_features=2, lite=1), "lite=True or lite=False"),
        (lambda: L.PiecewiseLinearEncoding(num_features=2, num_bins=1), "int num_bins >= 2"),
        (
            lambda: L.PiecewiseLinearEmbeddings(num_features=2, embedding_dim=2, version="C"),
            'version="B"',
        ),
    ],
)
def test_constructor_errors(build, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        build()


def test_constructors_are_keyword_only() -> None:
    with pytest.raises(TypeError):
        L.LinearEmbeddings(3, 4)  # type: ignore[misc]


def test_wrong_number_of_features() -> None:
    with pytest.raises(
        ValueError,
        match=r"expects x of shape \[B\.\.\., num_features\] = \[B\.\.\., 3\].*got \[8, 4\]; "
        r"build the layer with num_features=4",
    ):
        L.PeriodicEmbeddings(num_features=3, lite=True)(torch.zeros(8, 4))


@pytest.mark.parametrize(
    ("x", "match"),
    [
        (torch.zeros(10, 2, 1), r"expects x of shape \[N, num_features\] = \[N, 2\]"),
        (torch.randn(4, 2), "needs more rows than num_bins=4"),
        (torch.tensor([[1.0, math.nan]] * 9), r"NaN or infinite values in features \[1\]"),
        (torch.stack([torch.randn(9), torch.ones(9)], 1), r"features \[1\] with a single"),
    ],
)
def test_estimate_bins_errors(x: torch.Tensor, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        L.PiecewiseLinearEncoding(num_features=2, num_bins=4).estimate_bins_(x)


def test_values_equal_in_the_buffer_dtype_raise() -> None:
    x = torch.tensor([[1.0], [1.0 + 1e-12]] * 5, dtype=torch.float64)
    with pytest.raises(
        ValueError, match=r"feature 0 has no two values that differ in torch.float32"
    ):
        L.PiecewiseLinearEncoding(num_features=1, num_bins=2).estimate_bins_(x)
