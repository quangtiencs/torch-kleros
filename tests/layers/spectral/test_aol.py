"""AOLLinear, AOLConv1d, AOLConv2d: the rescaling vs explicit references, the bound, export."""

import itertools

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import kleros
from kleros.layers.spectral.aol import EPS


def _linear_reference(p: torch.Tensor, coeff: float) -> torch.Tensor:
    """``coeff * P D`` with ``D_ii`` from explicit sums over the columns, float64."""
    n = p.shape[1]
    out = torch.empty_like(p)
    for i in range(n):
        total = sum(abs(float(p[:, i] @ p[:, j])) for j in range(n))
        out[:, i] = coeff * p[:, i] / (total + EPS) ** 0.5
    return out


def _conv_reference(p: torch.Tensor, groups: int, coeff: float) -> torch.Tensor:
    """The rescaled kernel from explicit cross-correlations of the kernel, float64."""
    out_channels, in_g, *k = p.shape
    out_g = out_channels // groups
    offsets = list(itertools.product(*[range(-(s - 1), s) for s in k]))
    taps = list(itertools.product(*[range(s) for s in k]))
    result = torch.empty_like(p)
    for g in range(groups):
        block = p[g * out_g : (g + 1) * out_g]  # (out_g, in_g, *k)
        for i in range(in_g):
            total = 0.0
            for j in range(in_g):
                for t in offsets:
                    corr = 0.0
                    for u in taps:
                        v = tuple(a + b for a, b in zip(u, t, strict=True))
                        if all(0 <= x < s for x, s in zip(v, k, strict=True)):
                            corr += float(block[(slice(None), i, *u)] @ block[(slice(None), j, *v)])
                    total += abs(corr)
            result[g * out_g : (g + 1) * out_g, i] = coeff * block[:, i] / (total + EPS) ** 0.5
    return result


def _operator(layer, weight: torch.Tensor, size: tuple[int, ...]) -> torch.Tensor:
    """The convolution without bias as a dense matrix on flattened inputs, float64."""
    n = layer.in_channels * torch.Size(size).numel()
    basis = torch.eye(n, dtype=torch.float64).reshape(n, layer.in_channels, *size)
    out = type(layer)._conv(
        basis, weight.double(), None, layer.stride, layer.padding, layer.dilation, layer.groups
    )
    return out.reshape(n, -1).T


def _norm(matrix: torch.Tensor) -> float:
    return float(torch.linalg.matrix_norm(matrix, 2))


# ---------------------------------------------------------------- construction


def test_constructors_are_keyword_only_and_validated() -> None:
    with pytest.raises(TypeError):
        kleros.layers.AOLLinear(6, 4)  # type: ignore[misc]
    with pytest.raises(TypeError):
        kleros.layers.AOLConv2d(2, 3, 3)  # type: ignore[misc]
    for kwargs, match in [
        ({"in_features": 0}, "in_features >= 1"),
        ({"out_features": True}, "out_features >= 1"),
        ({"coeff": 0.0}, "finite coeff > 0"),
        ({"coeff": float("nan")}, "finite coeff > 0"),
        ({"coeff": True}, "finite coeff > 0"),
        ({"weight_init": "orthogonal_"}, "weight_init in {'orthogonal', 'repeated', 'balanced'}"),
    ]:
        with pytest.raises(ValueError, match=match):
            kleros.layers.AOLLinear(**{"in_features": 6, "out_features": 4, **kwargs})
    for kwargs, match in [
        ({"kernel_size": 0}, "kernel_size >= 1"),
        ({"stride": (1, 0)}, "stride >= 1"),
        ({"padding": -1}, "padding >= 0"),
        ({"dilation": 0}, "dilation >= 1"),
        ({"kernel_size": (3, 3, 3)}, "tuple of 2 ints"),
        ({"groups": 2}, "divisible by groups"),
        ({"coeff": -1.0}, "finite coeff > 0"),
        ({"weight_init": None}, "weight_init in {'orthogonal', 'repeated', 'balanced'}"),
    ]:
        with pytest.raises(ValueError, match=match):
            kleros.layers.AOLConv2d(
                **{"in_channels": 2, "out_channels": 3, "kernel_size": 3, **kwargs}
            )
    assert "coeff=0.5" in repr(kleros.layers.AOLLinear(in_features=2, out_features=2, coeff=0.5))
    assert "weight_init='orthogonal'" in repr(
        kleros.layers.AOLLinear(in_features=2, out_features=2)
    )
    assert "groups=2" in repr(
        kleros.layers.AOLConv1d(in_channels=2, out_channels=4, kernel_size=3, groups=2)
    )


# ---------------------------------------------------------------- the linear layer


@pytest.mark.parametrize(("out_features", "in_features"), [(4, 6), (6, 4), (5, 5), (1, 3)])
def test_linear_rescaling_matches_the_explicit_sums(out_features, in_features) -> None:
    torch.manual_seed(0)
    layer = kleros.layers.AOLLinear(
        in_features=in_features, out_features=out_features, coeff=0.7
    ).double()
    with torch.no_grad():
        layer.weight.normal_()
    want = _linear_reference(layer.weight.detach(), 0.7)
    torch.testing.assert_close(layer._weight(), want, rtol=1e-6, atol=0)


def test_linear_bound_holds_for_any_weight() -> None:
    gen = torch.Generator().manual_seed(0)
    worst = 0.0
    for out_features, in_features in [(3, 8), (8, 3), (16, 16), (2, 2)]:
        layer = kleros.layers.AOLLinear(
            in_features=in_features, out_features=out_features, coeff=0.5
        ).double()
        for scale in (1e-3, 1.0, 1e6):
            for _ in range(20):
                p = scale * torch.randn(out_features, in_features, generator=gen).double()
                p[:, 0] = p[:, 1]  # a repeated column: P is rank-deficient
                with torch.no_grad():
                    layer.weight.copy_(p)
                worst = max(worst, _norm(layer._weight().detach()) / 0.5)
    assert worst <= 1 + 1e-12
    assert worst > 0.7  # the bound is not loose by orders of magnitude


def test_orthogonal_columns_make_the_bound_tight() -> None:
    torch.manual_seed(0)
    layer = kleros.layers.AOLLinear(in_features=4, out_features=6, coeff=0.8).double()
    q = torch.linalg.qr(torch.randn(6, 4, dtype=torch.float64)).Q
    with torch.no_grad():  # orthogonal columns of different lengths
        layer.weight.copy_(q * torch.tensor([1.0, 1.5, 2.0, 3.0], dtype=torch.float64))
    singular = torch.linalg.svdvals(layer._weight().detach())
    torch.testing.assert_close(singular, torch.full_like(singular, 0.8), rtol=1e-6, atol=0)


def test_linear_is_invariant_to_a_scalar_but_not_to_one_column() -> None:
    torch.manual_seed(0)
    layer = kleros.layers.AOLLinear(in_features=3, out_features=3).double()
    with torch.no_grad():
        layer.weight.normal_()
        want = layer._weight().detach().clone()
        layer.weight.mul_(7.0)
        torch.testing.assert_close(layer._weight(), want, rtol=1e-6, atol=0)
        layer.weight.div_(7.0)
        layer.weight[:, 1] *= 10.0  # same directions, another length for one column
        assert (layer._weight() - want).abs().max() > 0.1


@pytest.mark.parametrize(("out_features", "in_features"), [(8, 8), (8, 5)])
def test_linear_starts_as_an_isometry(out_features, in_features) -> None:
    weights = []
    for weight_init in ("repeated", "balanced", "orthogonal"):
        torch.manual_seed(0)
        layer = kleros.layers.AOLLinear(
            in_features=in_features, out_features=out_features, weight_init=weight_init
        )
        w = layer._weight().detach()
        torch.testing.assert_close(w.T @ w, torch.eye(in_features), rtol=1e-4, atol=1e-5)
        assert torch.equal(layer.bias.detach(), torch.zeros(out_features))
        weights.append(layer.weight.detach())
    # A layer that does not narrow: the three choices are the same draw.
    assert torch.equal(weights[0], weights[1])
    assert torch.equal(weights[0], weights[2])


def _check_tight_start(p: torch.Tensor, w: torch.Tensor, coeff: float) -> None:
    """Rows of |PᵀP| sum to 1, so D = I: the layer is coeff P, every nonzero sv coeff.

    ``p`` is a float32 draw: float32 tolerances (AGENTS.md, "Tests").
    """
    p, w = p.double(), w.double()
    sums = (p.T @ p).abs().sum(dim=1)
    torch.testing.assert_close(sums, torch.ones_like(sums), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(w, coeff * p, rtol=1e-4, atol=1e-5)
    singular = torch.linalg.svdvals(w)
    nonzero = singular[singular > 1e-4]
    torch.testing.assert_close(nonzero, torch.full_like(nonzero, coeff), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("weight_init", ["repeated", "balanced"])
@pytest.mark.parametrize(("out_features", "in_features"), [(3, 8), (16, 32), (4, 9), (1, 5)])
def test_narrowing_linear_starts_tight(weight_init, out_features, in_features) -> None:
    ranks = []
    for seed in range(10):
        torch.manual_seed(seed)
        layer = kleros.layers.AOLLinear(
            in_features=in_features, out_features=out_features, coeff=0.9, weight_init=weight_init
        )
        p = layer.weight.detach()
        _check_tight_start(p, layer._weight().detach(), 0.9)
        # Each input takes one direction: inputs of one direction share their column.
        shared = ((p.T @ p).abs() > 1e-4).sum(dim=1)
        if weight_init == "balanced":
            assert set(shared.tolist()) <= {
                in_features // out_features,
                -(-in_features // out_features),
            }
        ranks.append(int(torch.linalg.matrix_rank(p)))
    if weight_init == "balanced":
        assert ranks == [out_features] * 10
    elif out_features == 16:
        # 32 inputs drawn with replacement over 16 directions leave some unused in most draws.
        assert min(ranks) < out_features


@pytest.mark.parametrize(
    ("out_features", "in_features", "low", "high"), [(16, 64, 0.55, 0.65), (64, 256, 0.38, 0.48)]
)
def test_narrowing_orthogonal_start_is_below_coeff(out_features, in_features, low, high) -> None:
    # The factors of the Notes of AOLLinear: about 0.6 and 0.43, mean of 20 draws.
    norms = []
    for seed in range(20):
        torch.manual_seed(seed)
        layer = kleros.layers.AOLLinear(
            in_features=in_features, out_features=out_features, coeff=0.5, weight_init="orthogonal"
        )
        norms.append(_norm(layer._weight().detach()) / 0.5)
    assert low < sum(norms) / len(norms) < high
    assert max(norms) < 0.75  # every draw, not only the mean, starts below coeff


@pytest.mark.parametrize(("size", "mean"), [(16, 0.86), (64, 0.70), (256, 0.53)])
def test_gaussian_weight_is_contracted(size, mean) -> None:
    # Design 0030 and the user guide: the norm of P D for a Gaussian n x n weight
    # averages 0.86, 0.70 and 0.53 over 20 draws, which is why the start is orthogonal.
    norms = []
    for seed in range(20):
        torch.manual_seed(seed)
        layer = kleros.layers.AOLLinear(in_features=size, out_features=size, bias=False)
        with torch.no_grad():
            layer.weight.normal_()
        norms.append(_norm(layer._weight().detach()))
    assert abs(sum(norms) / len(norms) - mean) < 0.02


def test_zero_column_stays_zero_with_a_finite_gradient() -> None:
    layer = kleros.layers.AOLLinear(in_features=3, out_features=2).double()
    with torch.no_grad():
        layer.weight[:, 1] = 0.0
    out = layer(torch.randn(4, 3, dtype=torch.float64)).sum()
    out.backward()
    assert torch.equal(layer._weight().detach()[:, 1], torch.zeros(2, dtype=torch.float64))
    assert torch.isfinite(layer.weight.grad).all()


def test_linear_gradient_flows_through_the_rescaling() -> None:
    torch.manual_seed(0)
    layer = kleros.layers.AOLLinear(in_features=4, out_features=3, coeff=0.9).double()
    x = torch.randn(3, 4, dtype=torch.float64)
    weight = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)

    def applied(w: torch.Tensor) -> torch.Tensor:
        return torch.func.functional_call(layer, {"weight": w, "bias": layer.bias}, (x,))

    assert torch.autograd.gradcheck(applied, (weight,))


def test_linear_is_stateless_and_loads() -> None:
    torch.manual_seed(0)
    layer = kleros.layers.AOLLinear(in_features=6, out_features=4, coeff=0.5)
    with torch.no_grad():
        layer.weight.normal_()
    x = torch.randn(5, 6)
    assert torch.equal(layer.train()(x), layer.eval()(x))
    assert set(layer.state_dict()) == {"weight", "bias"}
    assert not list(layer.buffers())
    other = kleros.layers.AOLLinear(in_features=6, out_features=4, coeff=0.5)
    other.load_state_dict(layer.state_dict())
    assert torch.equal(other(x), layer(x))
    assert kleros.layers.AOLLinear(in_features=6, out_features=4, bias=False).bias is None


def test_dtype_follows_the_weight_and_the_scale_is_computed_in_float32() -> None:
    torch.manual_seed(0)
    layer = kleros.layers.AOLLinear(in_features=6, out_features=4)
    with torch.no_grad():
        layer.weight.normal_()
    want = layer._weight().detach()
    low = layer.to(torch.bfloat16)
    got = low._weight().detach()
    assert got.dtype == torch.bfloat16
    torch.testing.assert_close(got.float(), want, rtol=1e-2, atol=1e-2)
    assert low(torch.randn(2, 6, dtype=torch.bfloat16)).dtype == torch.bfloat16
    layer = layer.double()
    assert layer(torch.randn(2, 6, dtype=torch.float64)).dtype == torch.float64


@pytest.mark.parametrize(
    ("dtype", "unit_roundoff"), [(torch.bfloat16, 2**-8), (torch.float16, 2**-11)]
)
def test_rounding_to_a_low_precision_dtype_can_exceed_the_bound(dtype, unit_roundoff) -> None:
    # The bound is for the exact rescaled weight. Rounding it to the weight's dtype moves
    # each entry by at most u times itself, so the norm stays below 1 + u sqrt(min(m, n)),
    # but it does go above coeff, as the Notes of AOLLinear say.
    norms = []
    for seed in range(20):
        torch.manual_seed(seed)
        layer = kleros.layers.AOLLinear(in_features=16, out_features=16).to(dtype)
        norms.append(_norm(layer._weight().detach().double()))
    assert max(norms) > 1
    assert max(norms) <= 1 + unit_roundoff * 16**0.5


def test_autocast_rounds_a_float32_weight_and_can_exceed_the_bound() -> None:
    # The rescaling runs with autocast off, but the product after it does not: under
    # autocast to bfloat16 a float32 layer applies its weight rounded to bfloat16, as the
    # Notes of AOLLinear say. On the identity the product is exact, so the output is
    # that rounded weight.
    norms = []
    for seed in range(20):
        torch.manual_seed(seed)
        layer = kleros.layers.AOLLinear(in_features=16, out_features=16, bias=False)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            applied = layer(torch.eye(16)).T
        assert applied.dtype == torch.bfloat16
        assert torch.equal(applied, layer._weight().detach().to(torch.bfloat16))
        norms.append(_norm(applied.double()))
    assert max(norms) > 1
    assert max(norms) <= 1 + 2**-8 * 16**0.5


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_weights_start_orthogonal(dtype) -> None:
    # QR has no float16 or bfloat16 kernel: the start is drawn in float32, both when the
    # layer is built in that dtype and when reset_parameters runs after a cast.
    torch.manual_seed(0)
    default = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        built = [
            kleros.layers.AOLLinear(in_features=5, out_features=8),
            kleros.layers.AOLConv1d(in_channels=4, out_channels=6, kernel_size=3, groups=2),
        ]
    finally:
        torch.set_default_dtype(default)
    cast = [
        kleros.layers.AOLLinear(in_features=5, out_features=8).to(dtype),
        kleros.layers.AOLConv1d(in_channels=4, out_channels=6, kernel_size=3, groups=2).to(dtype),
    ]
    for linear, conv in (built, cast):
        linear.reset_parameters()
        conv.reset_parameters()
        assert linear.weight.dtype == conv.weight.dtype == dtype
        w = linear.weight.detach().float()
        torch.testing.assert_close(w.T @ w, torch.eye(5), rtol=0, atol=2e-2)
        for g in range(2):  # the centre tap of each group, (3, 2), has orthonormal columns
            block = conv.weight.detach().float()[3 * g : 3 * g + 3, :, 1]
            torch.testing.assert_close(block.T @ block, torch.eye(2), rtol=0, atol=2e-2)


# ---------------------------------------------------------------- the convolutions

CONV_CASES = [
    (kleros.layers.AOLConv2d, {"in_channels": 2, "out_channels": 3, "kernel_size": 3}),
    (
        kleros.layers.AOLConv2d,
        {"in_channels": 2, "out_channels": 3, "kernel_size": (3, 2), "padding": 1, "stride": 2},
    ),
    (
        kleros.layers.AOLConv2d,
        {"in_channels": 4, "out_channels": 6, "kernel_size": 3, "padding": 2, "groups": 2},
    ),
    (
        kleros.layers.AOLConv1d,
        {"in_channels": 3, "out_channels": 2, "kernel_size": 3, "dilation": 2, "padding": 4},
    ),
    (
        kleros.layers.AOLConv1d,
        {"in_channels": 4, "out_channels": 4, "kernel_size": 4, "padding": 3, "groups": 4},
    ),
]


@pytest.mark.parametrize(("cls", "kwargs"), CONV_CASES)
def test_conv_rescaling_matches_the_explicit_correlations(cls, kwargs) -> None:
    torch.manual_seed(0)
    layer = cls(coeff=0.6, **kwargs).double()
    with torch.no_grad():
        layer.weight.normal_()
    want = _conv_reference(layer.weight.detach(), layer.groups, 0.6)
    torch.testing.assert_close(layer._weight().detach(), want, rtol=1e-6, atol=0)


@pytest.mark.parametrize(("cls", "kwargs"), CONV_CASES)
def test_conv_operator_norm_is_bounded_on_every_input_size(cls, kwargs) -> None:
    gen = torch.Generator().manual_seed(0)
    layer = cls(coeff=0.6, **kwargs).double()
    worst = 0.0
    for _ in range(10):
        with torch.no_grad():
            layer.weight.copy_(torch.randn(layer.weight.shape, generator=gen))
        applied = layer._weight().detach()
        for n in (5, 8):
            size = (n,) * layer._dims
            worst = max(worst, _norm(_operator(layer, applied, size)) / 0.6)
    assert worst <= 1 + 1e-12
    assert worst > 0.5


def test_conv_with_a_one_by_one_kernel_is_the_linear_layer() -> None:
    torch.manual_seed(0)
    linear = kleros.layers.AOLLinear(in_features=5, out_features=3, coeff=0.9).double()
    conv = kleros.layers.AOLConv1d(in_channels=5, out_channels=3, kernel_size=1, coeff=0.9).double()
    with torch.no_grad():
        linear.weight.normal_()
        conv.weight.copy_(linear.weight[..., None])
    torch.testing.assert_close(conv._weight()[..., 0], linear._weight(), rtol=1e-12, atol=0)


def test_grouped_conv_is_the_separate_convolutions() -> None:
    torch.manual_seed(0)
    grouped = kleros.layers.AOLConv2d(
        in_channels=6, out_channels=4, kernel_size=3, groups=2
    ).double()
    with torch.no_grad():
        grouped.weight.normal_()
    parts = []
    for g in range(2):
        single = kleros.layers.AOLConv2d(in_channels=3, out_channels=2, kernel_size=3).double()
        with torch.no_grad():
            single.weight.copy_(grouped.weight[2 * g : 2 * g + 2])
        parts.append(single._weight())
    torch.testing.assert_close(grouped._weight(), torch.cat(parts), rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    ("cls", "kwargs"),
    [
        (kleros.layers.AOLConv2d, {"in_channels": 3, "out_channels": 5, "kernel_size": 3}),
        (
            kleros.layers.AOLConv1d,
            {"in_channels": 4, "out_channels": 6, "kernel_size": 5, "dilation": 2, "groups": 2},
        ),
    ],
)
def test_conv_starts_as_an_isometry(cls, kwargs) -> None:
    torch.manual_seed(0)
    dilation = kwargs.get("dilation", 1)
    layer = cls(coeff=0.9, padding=dilation * (kwargs["kernel_size"] - 1) // 2, **kwargs)
    size = (6,) * layer._dims
    singular = torch.linalg.svdvals(_operator(layer, layer._weight().detach(), size))
    torch.testing.assert_close(singular, torch.full_like(singular, 0.9), rtol=1e-6, atol=0)
    assert torch.equal(layer.bias.detach(), torch.zeros(layer.out_channels))


@pytest.mark.parametrize("weight_init", ["repeated", "balanced"])
def test_narrowing_conv_starts_tight(weight_init) -> None:
    for seed in range(5):
        torch.manual_seed(seed)
        layer = kleros.layers.AOLConv1d(
            in_channels=12,
            out_channels=4,
            kernel_size=3,
            padding=1,
            groups=2,
            coeff=0.9,
            weight_init=weight_init,
        )
        centre = layer.weight.detach()[:, :, 1]
        assert torch.equal(layer.weight.detach()[:, :, [0, 2]], torch.zeros(4, 6, 2))
        for g in range(2):
            p = centre[2 * g : 2 * g + 2]
            _check_tight_start(p, layer._weight().detach()[2 * g : 2 * g + 2, :, 1], 0.9)
        singular = torch.linalg.svdvals(_operator(layer, layer._weight().detach(), (5,)))
        nonzero = singular[singular > 1e-4]
        torch.testing.assert_close(nonzero, torch.full_like(nonzero, 0.9), rtol=1e-4, atol=1e-5)


def test_conv_with_an_even_kernel_does_not_start_as_an_isometry() -> None:
    # padding (k - 1) // 2 is not "same" for an even k: the output is shorter than the
    # input, so the start drops inputs, as reset_parameters documents.
    torch.manual_seed(0)
    layer = kleros.layers.AOLConv1d(in_channels=2, out_channels=2, kernel_size=2, coeff=0.9)
    matrix = _operator(layer, layer._weight().detach(), (6,))
    assert matrix.shape == (10, 12)
    singular = torch.linalg.svdvals(matrix)  # 10 of them: a 2-dim null space remains
    torch.testing.assert_close(singular, torch.full_like(singular, 0.9), rtol=1e-6, atol=0)


@pytest.mark.parametrize(("kernel_size", "dilation"), [(2, 2), (4, 2)])
def test_conv_with_an_even_kernel_and_dilation_keeps_the_length_but_drops_inputs(
    kernel_size, dilation
) -> None:
    # With an even dilation, padding dilation * (k - 1) // 2 keeps the length, but the
    # tap (k - 1) // 2 is off centre: the output is shifted by dilation / 2 and the
    # inputs at one end are dropped (reset_parameters).
    torch.manual_seed(0)
    layer = kleros.layers.AOLConv1d(
        in_channels=2,
        out_channels=2,
        kernel_size=kernel_size,
        dilation=dilation,
        padding=dilation * (kernel_size - 1) // 2,
        coeff=0.9,
    )
    matrix = _operator(layer, layer._weight().detach(), (6,))
    assert matrix.shape == (12, 12)
    singular = torch.linalg.svdvals(matrix)
    dropped = 2 * (dilation // 2)  # dilation / 2 positions of each input channel
    torch.testing.assert_close(
        singular[:-dropped],
        torch.full((12 - dropped,), 0.9, dtype=torch.float64),
        rtol=1e-6,
        atol=0,
    )
    assert float(singular[-dropped:].max()) < 1e-12


def test_conv_is_stateless_and_takes_any_input_size() -> None:
    torch.manual_seed(0)
    layer = kleros.layers.AOLConv2d(in_channels=2, out_channels=3, kernel_size=3, padding=1)
    with torch.no_grad():
        layer.weight.normal_()
    assert set(layer.state_dict()) == {"weight", "bias"}
    for size in (4, 9):
        x = torch.randn(2, 2, size, size)
        want = F.conv2d(x, layer._weight(), layer.bias, padding=1)
        torch.testing.assert_close(layer.train()(x), want)
        assert torch.equal(layer.eval()(x), layer.train()(x))


def test_conv_gradient_flows_through_the_rescaling() -> None:
    torch.manual_seed(0)
    layer = kleros.layers.AOLConv1d(in_channels=2, out_channels=4, kernel_size=3, groups=2).double()
    x = torch.randn(2, 2, 6, dtype=torch.float64)
    weight = torch.randn(layer.weight.shape, dtype=torch.float64, requires_grad=True)

    def applied(w: torch.Tensor) -> torch.Tensor:
        return torch.func.functional_call(layer, {"weight": w, "bias": layer.bias}, (x,))

    assert torch.autograd.gradcheck(applied, (weight,))


# ---------------------------------------------------------------- export


def _model() -> nn.Sequential:
    torch.manual_seed(0)
    head = kleros.layers.IndependentNormal(event_shape=1)
    model = nn.Sequential(
        kleros.layers.AOLConv2d(in_channels=1, out_channels=4, kernel_size=3, padding=1),
        nn.ReLU(),
        kleros.layers.AOLConv2d(
            in_channels=4, out_channels=4, kernel_size=3, padding=1, groups=2, coeff=0.9
        ),
        nn.Flatten(),
        kleros.layers.AOLLinear(in_features=144, out_features=head.input_size, coeff=0.9),
        head,
    )
    with torch.no_grad():
        for module in model:
            if isinstance(module, kleros.layers.AOLLinear | kleros.layers.AOLConv2d):
                module.weight.add_(0.3 * torch.randn_like(module.weight))
    return model.eval()


@pytest.mark.onnx
def test_onnx_round_trip_folds_the_rescaling(tmp_path) -> None:
    ort = pytest.importorskip("onnxruntime")
    onnx = pytest.importorskip("onnx")
    model = _model()
    path = tmp_path / "m.onnx"
    kleros.serving.export_onnx(model, torch.randn(4, 1, 6, 6), path, summaries=("mean",))
    x = torch.cat([torch.randn(5, 1, 6, 6), 1e3 * torch.randn(2, 1, 6, 6)])
    options = ort.SessionOptions()
    options.optimized_model_filepath = str(tmp_path / "optimized.onnx")
    got = ort.InferenceSession(str(path), options).run(None, {"x": x.numpy()})[0]
    with torch.no_grad():
        want = model[-1].mean(model(x)).numpy()
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5 * np.abs(want).max())
    # onnxruntime folds the rescaling, which acts on constants, into the weights: the
    # session runs the convolutions and the matrix product, as for the plain layers.
    ops = [n.op_type for n in onnx.load(str(tmp_path / "optimized.onnx")).graph.node]
    assert sum("Conv" in op for op in ops) == 2  # Conv, or FusedConv with the ReLU
    assert not {"Abs", "ReduceSum", "Sqrt", "Reciprocal"} & set(ops), ops


@pytest.mark.pt2
def test_pt2_round_trip(tmp_path) -> None:
    model = _model()
    path = tmp_path / "m.pt2"
    kleros.serving.export_pt2(model, torch.randn(4, 1, 6, 6), path, summaries=("mean",))
    x = torch.randn(7, 1, 6, 6)
    with torch.no_grad():
        want = model[-1].mean(model(x))
    torch.testing.assert_close(kleros.serving.load_pt2(path)(x)["mean"], want)
