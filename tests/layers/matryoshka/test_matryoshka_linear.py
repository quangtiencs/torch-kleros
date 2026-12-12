"""MatryoshkaLinear: every nested size against an explicit linear layer (design 0019)."""

import math

import pytest
import torch
import torch.nn as nn

import kleros

L = kleros.layers
SIZES = (2, 4, 8)


def _layer(bias: bool = True, dtype: torch.dtype = torch.float64) -> L.MatryoshkaLinear:
    torch.manual_seed(0)
    return L.MatryoshkaLinear(in_features=8, out_features=3, nested_sizes=SIZES, bias=bias).to(
        dtype
    )


def _blocks(layer: L.MatryoshkaLinear) -> list[torch.Tensor]:
    offsets = [0, *torch.tensor(layer.nested_sizes).cumsum(0).tolist()]
    return [layer.weight[a:b] for a, b in zip(offsets, offsets[1:], strict=False)]


@pytest.mark.parametrize("batch", [(), (5,), (2, 3)])
@pytest.mark.parametrize("bias", [True, False])
def test_every_row_is_a_linear_layer_on_its_prefix(batch, bias) -> None:
    layer = _layer(bias)
    x = torch.randn(*batch, 8, dtype=torch.float64)
    out = layer(x)
    assert out.shape == (*batch, len(SIZES), 3)
    for i, (m, w) in enumerate(zip(SIZES, _blocks(layer), strict=True)):
        ref = nn.Linear(m, 3, bias=bias).double()
        with torch.no_grad():
            ref.weight.copy_(w.T)
            if bias:
                ref.bias.copy_(layer.bias[i])
        torch.testing.assert_close(out[..., i, :], ref(x[..., :m]), rtol=1e-6, atol=0)


def test_a_row_ignores_the_coordinates_after_its_prefix() -> None:
    layer = _layer()
    x = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
    out = layer(x)
    for i, m in enumerate(SIZES):
        (grad,) = torch.autograd.grad(out[:, i].sum(), x, retain_graph=True)
        assert (grad[:, m:] == 0).all()
        assert grad[:, :m].abs().min() > 0


def test_each_size_trains_only_its_own_weights() -> None:
    layer = _layer()
    layer(torch.randn(4, 8, dtype=torch.float64))[:, 1].sum().backward()
    grad = layer.weight.grad  # rows 0:2 for size 2, 2:6 for size 4, 6:14 for size 8
    assert grad[:2].abs().max() == 0 and grad[6:].abs().max() == 0
    assert grad[2:6].abs().min() > 0
    assert layer.bias.grad[[0, 2]].abs().max() == 0


def test_each_size_starts_as_an_nn_linear_of_its_width() -> None:
    torch.manual_seed(0)
    layer = L.MatryoshkaLinear(in_features=256, out_features=64, nested_sizes=(4, 256))
    small, large = _blocks(layer)
    assert small.abs().max() <= 0.5 and small.abs().max() > 0.4
    assert large.abs().max() <= 1 / 16 and large.abs().max() > 0.06
    assert layer.bias[0].abs().max() <= 0.5 and layer.bias[1].abs().max() <= 1 / 16
    assert layer.weight.shape == (260, 64) and layer.bias.shape == (2, 64)


def test_select_size_keeps_one_row() -> None:
    layer = _layer()
    x = torch.randn(6, 8, dtype=torch.float64)
    want = layer(x)[:, 1]
    assert layer.select_size_(4) is layer
    assert layer.selected_size == 4
    assert layer.weight.shape == (4, 3) and layer.bias.shape == (3,)
    torch.testing.assert_close(layer(x), want, rtol=1e-6, atol=0)
    torch.testing.assert_close(layer(x[:, :4]), want, rtol=1e-6, atol=0)
    assert layer.select_size_(4) is layer  # the same size again changes nothing
    assert "selected_size=4" in repr(layer)


def test_select_size_of_the_full_size_takes_only_the_full_width() -> None:
    layer = _layer().select_size_(8)
    assert layer(torch.randn(2, 8, dtype=torch.float64)).shape == (2, 3)
    with pytest.raises(ValueError, match=r"expects x of shape \[B\.\.\., 8\], got \[2, 4\]"):
        layer(torch.randn(2, 4, dtype=torch.float64))


def test_select_size_without_bias() -> None:
    layer = _layer(bias=False)
    x = torch.randn(3, 8, dtype=torch.float64)
    want = layer(x)[:, 0]
    torch.testing.assert_close(layer.select_size_(2)(x[:, :2]), want, rtol=1e-6, atol=0)


def test_a_selected_state_loads_into_a_selected_layer() -> None:
    layer = _layer().select_size_(4)
    fresh = L.MatryoshkaLinear(in_features=8, out_features=3, nested_sizes=SIZES).double()
    with pytest.raises(RuntimeError, match="size mismatch"):
        fresh.load_state_dict(layer.state_dict())
    fresh.select_size_(4).load_state_dict(layer.state_dict())
    x = torch.randn(2, 4, dtype=torch.float64)
    torch.testing.assert_close(fresh(x), layer(x))


def test_select_size_errors() -> None:
    layer = _layer()
    with pytest.raises(
        ValueError, match=r"select_size_ needs one of nested_sizes \(2, 4, 8\), got 3"
    ):
        layer.select_size_(3)
    with pytest.raises(ValueError, match="got True"):
        layer.select_size_(True)
    layer.select_size_(2)
    with pytest.raises(ValueError, match="already serves size 2"):
        layer.select_size_(4)


@pytest.mark.parametrize(
    "sizes",
    [(4, 2, 8), (2, 4), (2, 4, 16), (), (0, 8), (2, 2, 8), (2.0, 8), (True, 8), "28", 8, None],
)
def test_nested_sizes_must_increase_to_in_features(sizes) -> None:
    with pytest.raises(
        ValueError,
        match=r"nested_sizes as strictly increasing positive ints .* for example \(1, 2, 4, 8\)",
    ):
        L.MatryoshkaLinear(in_features=8, out_features=3, nested_sizes=sizes)


def test_a_list_of_sizes_is_accepted() -> None:
    layer = L.MatryoshkaLinear(in_features=8, out_features=3, nested_sizes=[8])
    assert layer.nested_sizes == (8,)
    assert layer(torch.randn(2, 8)).shape == (2, 1, 3)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"in_features": 0}, "int in_features >= 1"),
        ({"out_features": 2.0}, "int out_features >= 1"),
        ({"bias": 1}, "bias=True or bias=False"),
    ],
)
def test_constructor_errors(kwargs, match) -> None:
    args = {"in_features": 8, "out_features": 3, "nested_sizes": SIZES} | kwargs
    with pytest.raises(ValueError, match=match):
        L.MatryoshkaLinear(**args)


def test_the_constructor_is_keyword_only() -> None:
    with pytest.raises(TypeError):
        L.MatryoshkaLinear(8, 3, SIZES)  # type: ignore[misc]


def test_a_wrong_width_names_the_shape() -> None:
    layer = _layer()
    with pytest.raises(ValueError, match=r"expects x of shape \[B\.\.\., 8\], got \[4, 6\]"):
        layer(torch.randn(4, 6, dtype=torch.float64))
    with pytest.raises(ValueError, match="got list"):
        layer([1.0] * 8)
    layer.select_size_(4)
    with pytest.raises(ValueError, match=r"\[B\.\.\., 4\] or \[B\.\.\., 8\], got \[4, 6\]"):
        layer(torch.randn(4, 6, dtype=torch.float64))


def test_the_loss_averages_the_sizes_and_takes_per_size_weights() -> None:
    torch.manual_seed(0)
    head = L.IndependentNormal(event_shape=1)
    proj = L.MatryoshkaLinear(in_features=8, out_features=head.input_size, nested_sizes=SIZES)
    params = head(proj(torch.randn(16, 8)))
    y = torch.randn(16, 1)
    target = y[:, None].expand(-1, 3, 1)
    per_size = torch.stack([head.nll({k: v[:, i] for k, v in params.items()}, y) for i in range(3)])
    loss_fn = kleros.losses.NLLLoss(head)
    torch.testing.assert_close(loss_fn(params, target), per_size.mean())
    c = torch.tensor([0.5, 1.0, 2.0])
    # the weighted sum over samples and sizes, divided by their number: sum_i c_i l_i / g
    weighted = loss_fn(params, target, weight=c[None].expand(16, -1))
    torch.testing.assert_close(weighted, (c[:, None] * per_size).sum() / (3 * 16))


def test_a_kl_per_prefix_is_a_cumsum() -> None:
    torch.manual_seed(0)
    latent = L.IndependentNormal(event_shape=8)
    q = latent(torch.randn(5, latent.input_size))
    prior = {"loc": torch.zeros_like(q["loc"]), "scale": torch.ones_like(q["scale"])}
    kl = latent.kl_divergence(q, prior).cumsum(-1)[:, [m - 1 for m in SIZES]]
    for i, m in enumerate(SIZES):
        small = L.IndependentNormal(event_shape=m)
        p_m = {k: v[:, :m] for k, v in q.items()}
        prior_m = {k: v[:, :m] for k, v in prior.items()}
        torch.testing.assert_close(kl[:, i], small.kl_divergence(p_m, prior_m).sum(-1))


@pytest.mark.parametrize("select", [False, True])
def test_init_bias_sets_every_size(select) -> None:
    torch.manual_seed(0)
    head = L.IndependentNormal(event_shape=1)
    head.estimate_target_stats_(torch.randn(100, 1) * 3 + 10)
    proj = L.MatryoshkaLinear(in_features=8, out_features=head.input_size, nested_sizes=SIZES)
    if select:
        proj.select_size_(4)
    head.init_bias_(proj, zero_weight=True, loc=12.0, scale=0.5)
    params = head(proj(torch.randn(7, 8) * 100))
    assert params["loc"].shape == ((7, 1) if select else (7, 3, 1))
    torch.testing.assert_close(params["loc"], torch.full_like(params["loc"], 12.0))
    torch.testing.assert_close(params["scale"], torch.full_like(params["scale"], 0.5))


def test_init_bias_names_the_layer_when_its_width_is_wrong() -> None:
    head = L.IndependentNormal(event_shape=1)
    proj = L.MatryoshkaLinear(in_features=8, out_features=3, nested_sizes=SIZES)
    with pytest.raises(
        ValueError, match=r"MatryoshkaLinear\(\.\.\., out_features=head.input_size\)"
    ):
        head.init_bias_(proj, loc=0.0)
    with pytest.raises(ValueError, match="kleros.layers.MatryoshkaLinear feeding the head"):
        head.init_bias_(nn.Identity(), loc=0.0)  # type: ignore[arg-type]


def test_nested_training_puts_the_signal_in_the_first_coordinates() -> None:
    # y depends on one direction of x; the backbone is linear. Trained on every prefix,
    # the prefix of size 1 must predict y about as well as the full width does.
    torch.manual_seed(0)
    x = torch.randn(4000, 6)
    y = (x @ torch.tensor([0.3, -0.2, 0.9, 0.1, 0.0, 0.4]))[:, None] + 0.1 * torch.randn(4000, 1)
    head = L.IndependentNormal(event_shape=1).estimate_target_stats_(y)
    backbone = nn.Linear(6, 4)
    proj = L.MatryoshkaLinear(in_features=4, out_features=head.input_size, nested_sizes=(1, 4))
    model = nn.Sequential(backbone, proj, head)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = kleros.losses.NLLLoss(head)
    for _ in range(1500):
        idx = torch.randint(4000, (256,))
        loss = loss_fn(model(x[idx]), y[idx][:, None].expand(-1, 2, 1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        nll = head.nll(model(x), y[:, None].expand(-1, 2, 1)).mean(0)
    # the noise floor is log(0.1 sqrt(2 pi e)) = -0.88; both sizes come within 0.05
    floor = math.log(0.1 * math.sqrt(2 * math.pi * math.e))
    assert nll[0] < floor + 0.05 and nll[1] < floor + 0.05
