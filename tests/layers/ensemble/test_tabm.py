"""TabMBackbone, LinearEnsemble and select_members_ against explicit per-member references."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import kleros

L = kleros.layers
K, D, H = 5, 6, 8

ACTIVATIONS = {
    "relu": torch.relu,
    "leaky_relu": lambda t: F.leaky_relu(t, 0.01),
    "gelu": F.gelu,
    "silu": F.silu,
}


def _backbone(**kwargs: object) -> L.TabMBackbone:
    torch.manual_seed(0)
    args: dict[str, object] = dict(in_features=D, ensemble_size=K, num_layers=3, hidden_size=H)
    args.update(kwargs)
    backbone = L.TabMBackbone(**args)  # type: ignore[arg-type]
    for p in backbone.parameters():  # leave the start: every member different everywhere
        nn.init.normal_(p, 0.0, 0.5)
    return backbone.double().eval()


def _member(backbone: L.TabMBackbone, x: torch.Tensor, i: int) -> torch.Tensor:
    """Member ``i`` as an explicit MLP: the linear layers of weight ``W ∘ (s_i r_iᵀ)``."""
    act = ACTIVATIONS[backbone.activation]
    h = x
    if backbone.affine is not None:
        h = h * backbone.affine.weight[i]
    for block in backbone.blocks:
        linear = block[0]
        if backbone.sharing == "batch":
            weight = linear.weight * (linear.s[i][:, None] * linear.r[i][None, :])
            bias = linear.bias[i]
        else:
            weight, bias = linear.weight, linear.bias
        h = act(h @ weight.T + bias)
    return h


# ---------------------------------------------------------------------------- formulas


@pytest.mark.parametrize("sharing", ["batch", "mini"])
@pytest.mark.parametrize("activation", list(ACTIVATIONS))
def test_every_member_is_an_explicit_mlp(sharing: str, activation: str) -> None:
    backbone = _backbone(sharing=sharing, activation=activation)
    x = 3 * torch.randn(20, D, dtype=torch.float64)
    out = backbone(x)
    assert out.shape == (20, K, H)
    for i in range(K):
        torch.testing.assert_close(out[:, i], _member(backbone, x, i), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("sharing", ["batch", "mini"])
def test_any_batch_shape(sharing: str) -> None:
    backbone = _backbone(sharing=sharing)
    x = torch.randn(3, 4, D, dtype=torch.float64)
    out = backbone(x)
    assert out.shape == (3, 4, K, H)
    torch.testing.assert_close(out[1, 2], backbone(x[1, 2][None])[0])
    assert backbone(x[0, 0]).shape == (K, H)
    assert backbone.output_shape == (K, H)


@pytest.mark.parametrize("sharing", ["batch", "mini"])
def test_per_member_batches_send_row_i_to_member_i(sharing: str) -> None:
    shared = _backbone(sharing=sharing, dropout=0.0)
    per_member = _backbone(sharing=sharing, dropout=0.0, per_member_batches=True)
    per_member.load_state_dict(shared.state_dict())
    x = torch.randn(7, K, D, dtype=torch.float64)
    out = per_member.train()(x)
    assert out.shape == (7, K, H)
    for i in range(K):
        torch.testing.assert_close(out[:, i], shared(x[:, i])[:, i])
    # eval mode: one row for every member, as without per-member batches
    torch.testing.assert_close(per_member.eval()(x[:, 0]), shared(x[:, 0]))


def test_dropout_only_in_training() -> None:
    backbone = _backbone(dropout=0.5)
    x = torch.randn(30, D, dtype=torch.float64)
    torch.testing.assert_close(backbone.eval()(x), backbone(x))
    torch.manual_seed(1)
    assert not torch.equal(backbone.train()(x), backbone.eval()(x))
    still = _backbone(dropout=0.0)
    torch.testing.assert_close(still.train()(x), still.eval()(x))


# ---------------------------------------------------------------------- initialisation


@pytest.mark.parametrize("sharing", ["batch", "mini"])
@pytest.mark.parametrize(
    ("feature_sizes", "scaling_init", "expected"),
    [
        (1, "auto", "random-signs"),
        (3, "auto", "normal"),
        ((2, 1, 3), "auto", "normal"),
        (1, "normal", "normal"),
        (2, "random-signs", "random-signs"),
    ],
)
def test_the_first_scaling_is_random_per_member_and_feature(
    sharing: str, feature_sizes: int | tuple[int, ...], scaling_init: str, expected: str
) -> None:
    torch.manual_seed(0)
    backbone = L.TabMBackbone(
        in_features=D,
        feature_sizes=feature_sizes,
        ensemble_size=16,
        hidden_size=H,
        sharing=sharing,
        scaling_init=scaling_init,
    )
    assert f"scaling_init={expected!r}" in repr(backbone)
    scale = backbone.affine.weight if backbone.affine is not None else backbone.blocks[0][0].r
    sizes = feature_sizes
    if isinstance(sizes, int):
        sizes = (sizes,) * (D // sizes)
    start = 0
    for size in sizes:  # one scale per member and feature
        block = scale[:, start : start + size]
        assert torch.equal(block, block[:, :1].expand_as(block))
        start += size
    if expected == "random-signs":
        assert set(scale.unique().tolist()) == {-1.0, 1.0}
    else:
        assert not set(scale.unique().tolist()) <= {-1.0, 1.0}
    assert not torch.equal(scale[0], scale[1])  # the members start different


def test_batch_ensemble_start_differs_only_in_the_first_scaling() -> None:
    torch.manual_seed(0)
    backbone = L.TabMBackbone(in_features=D, ensemble_size=K, hidden_size=H)
    for i, block in enumerate(backbone.blocks):
        linear = block[0]
        bound = linear.weight.shape[1] ** -0.5
        assert linear.weight.abs().max() <= bound
        assert torch.equal(linear.s, torch.ones_like(linear.s))
        assert torch.equal(linear.bias, linear.bias[:1].expand_as(linear.bias))
        if i:
            assert torch.equal(linear.r, torch.ones_like(linear.r))


def test_linear_ensemble_is_a_linear_layer_per_member() -> None:
    torch.manual_seed(0)
    proj = L.LinearEnsemble(in_features=H, out_features=3, ensemble_size=K).double()
    assert proj.weight.abs().max() <= H**-0.5
    x = torch.randn(4, 2, K, H, dtype=torch.float64)
    out = proj(x)
    assert out.shape == (4, 2, K, 3)
    for i in range(K):
        torch.testing.assert_close(out[..., i, :], x[..., i, :] @ proj.weight[i] + proj.bias[i])
    plain = L.LinearEnsemble(in_features=H, out_features=3, ensemble_size=K, bias=False)
    assert plain.bias is None
    assert plain(torch.randn(K, H)).shape == (K, 3)


# ------------------------------------------------------------------ heads and training


def _model(k: int = K) -> tuple[nn.Sequential, L.IndependentNormal]:
    torch.manual_seed(0)
    head = L.IndependentNormal(event_shape=1)
    backbone = L.TabMBackbone(in_features=D, ensemble_size=k, num_layers=2, hidden_size=H)
    proj = L.LinearEnsemble(in_features=H, out_features=head.input_size, ensemble_size=k)
    return nn.Sequential(backbone, proj, head).double(), head


def test_nll_loss_is_the_mean_of_the_member_losses() -> None:
    model, head = _model()
    x = torch.randn(9, D, dtype=torch.float64)
    y = torch.randn(9, 1, dtype=torch.float64)
    params = model(x)
    assert params["loc"].shape == (9, K, 1)
    loss = kleros.losses.NLLLoss(head)(params, y[:, None].expand(-1, K, -1))
    members = [
        kleros.losses.NLLLoss(head)({n: v[:, i] for n, v in params.items()}, y) for i in range(K)
    ]
    torch.testing.assert_close(loss, torch.stack(members).mean())


@pytest.mark.parametrize("zero_weight", [False, True])
def test_init_bias_sets_every_member(zero_weight: bool) -> None:
    model, head = _model()
    proj = model[1]
    head.init_bias_(proj, zero_weight=zero_weight, loc=2.0, scale=0.5)
    params = model(torch.randn(6, D, dtype=torch.float64))
    if zero_weight:
        torch.testing.assert_close(params["loc"], torch.full_like(params["loc"], 2.0))
        torch.testing.assert_close(params["scale"], torch.full_like(params["scale"], 0.5))
    assert torch.equal(proj.bias, proj.bias[:1].expand_as(proj.bias))


def test_init_bias_errors_for_a_linear_ensemble() -> None:
    head = L.IndependentNormal(event_shape=1)
    with pytest.raises(ValueError, match=r"or LinearEnsemble\(\.\.\., out_features=head"):
        head.init_bias_(L.LinearEnsemble(in_features=4, out_features=3, ensemble_size=2), loc=0.0)
    with pytest.raises(ValueError, match="proj has no bias"):
        head.init_bias_(
            L.LinearEnsemble(in_features=4, out_features=2, ensemble_size=2, bias=False), loc=0.0
        )
    with pytest.raises(ValueError, match="nn.Linear, kleros.layers.LinearEnsemble or"):
        head.init_bias_(nn.Conv1d(1, 2, 1), loc=0.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("sharing", ["batch", "mini"])
def test_gradients_reach_every_parameter(sharing: str) -> None:
    head = L.IndependentNormal(event_shape=1)
    backbone = L.TabMBackbone(
        in_features=D, feature_sizes=2, ensemble_size=K, hidden_size=H, sharing=sharing
    )
    proj = L.LinearEnsemble(in_features=H, out_features=head.input_size, ensemble_size=K)
    model = nn.Sequential(backbone, proj, head)
    y = torch.randn(10, 1)
    kleros.losses.NLLLoss(head)(model(torch.randn(10, D)), y[:, None].expand(-1, K, -1)).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


@pytest.mark.parametrize("sharing", ["batch", "mini"])
def test_compiles_without_graph_breaks(sharing: str) -> None:
    backbone = _backbone(sharing=sharing)
    proj = L.LinearEnsemble(in_features=H, out_features=2, ensemble_size=K).double()
    model = nn.Sequential(backbone, proj).eval()
    x = torch.randn(4, D, dtype=torch.float64)
    compiled = torch.compile(model, fullgraph=True, backend="eager")
    torch.testing.assert_close(compiled(x), model(x))


def test_dtypes_follow_the_weights() -> None:
    backbone = L.TabMBackbone(in_features=D, ensemble_size=K, hidden_size=H)
    assert backbone(torch.randn(2, D)).dtype == torch.float32
    assert backbone.double()(torch.randn(2, D, dtype=torch.float64)).dtype == torch.float64


# ------------------------------------------------------------------------ select_members_


@pytest.mark.parametrize("sharing", ["batch", "mini"])
def test_select_members_keeps_the_chosen_members(sharing: str) -> None:
    torch.manual_seed(0)
    head = L.IndependentNormal(event_shape=1)
    backbone = L.TabMBackbone(in_features=D, ensemble_size=K, hidden_size=H, sharing=sharing)
    proj = L.LinearEnsemble(in_features=H, out_features=head.input_size, ensemble_size=K)
    model = nn.Sequential(backbone, proj, head).eval()
    x = torch.randn(7, D)
    full = model(x)
    keep = [3, 0, 4]
    assert L.select_members_(model, torch.tensor(keep)) is model
    assert backbone.ensemble_size == proj.ensemble_size == 3
    assert backbone.output_shape == (3, H)
    pruned = model(x)
    for name in full:
        torch.testing.assert_close(pruned[name], full[name][:, keep])
    assert all(p.requires_grad for p in model.parameters())

    torch.manual_seed(1)
    fresh = nn.Sequential(
        L.TabMBackbone(in_features=D, ensemble_size=3, hidden_size=H, sharing=sharing),
        L.LinearEnsemble(in_features=H, out_features=head.input_size, ensemble_size=3),
        L.IndependentNormal(event_shape=1),
    ).eval()
    fresh.load_state_dict(model.state_dict())
    torch.testing.assert_close(fresh(x)["loc"], pruned["loc"])


def test_select_members_errors() -> None:
    model, _ = _model()
    with pytest.raises(ValueError, match="found no TabMBackbone or LinearEnsemble"):
        L.select_members_(nn.Linear(2, 2), [0])
    with pytest.raises(ValueError, match="at least one member"):
        L.select_members_(model, [])
    with pytest.raises(ValueError, match=r"indices \[5\] outside \[0, 5\)"):
        L.select_members_(model, [0, 5])
    with pytest.raises(ValueError, match=r"members \[1\] more than once"):
        L.select_members_(model, [1, 2, 1])
    with pytest.raises(ValueError, match="sequence of ints"):
        L.select_members_(model, [0.5])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="1-D integer tensor"):
        L.select_members_(model, torch.tensor([[0, 1]]))
    mixed = nn.Sequential(
        L.TabMBackbone(in_features=D, ensemble_size=4, hidden_size=H),
        L.LinearEnsemble(in_features=H, out_features=2, ensemble_size=3),
    )
    with pytest.raises(ValueError, match="the same ensemble_size"):
        L.select_members_(mixed, [0])
    assert model[0].ensemble_size == K  # nothing was changed by the failed calls


# ---------------------------------------------------------------------------- errors


def test_constructors_are_keyword_only() -> None:
    with pytest.raises(TypeError):
        L.TabMBackbone(D)  # type: ignore[misc]
    with pytest.raises(TypeError):
        L.LinearEnsemble(4, 2, 3)  # type: ignore[misc]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (dict(in_features=0), "int in_features >= 1"),
        (dict(ensemble_size=True), "int ensemble_size >= 1"),
        (dict(num_layers=0), "int num_layers >= 1"),
        (dict(hidden_size=2.0), "int hidden_size >= 1"),
        (dict(feature_sizes=4), "divides in_features=6"),
        (dict(feature_sizes=(2, 2)), r"add up to in_features=6, got \(2, 2\)"),
        (dict(feature_sizes=(3, 0, 3)), "an int >= 1 or a tuple"),
        (dict(dropout=1.0), r"dropout in \[0, 1\)"),
        (dict(activation="tanh"), "activation in"),
        (dict(sharing="packed"), r"sharing in \{'batch', 'mini'\}"),
        (dict(scaling_init="ones"), "scaling_init in"),
        (dict(per_member_batches=1), "per_member_batches=True or"),
    ],
)
def test_backbone_argument_errors(kwargs: dict[str, object], match: str) -> None:
    args: dict[str, object] = dict(in_features=D)
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        L.TabMBackbone(**args)  # type: ignore[arg-type]


def test_forward_errors_name_the_fix() -> None:
    backbone = L.TabMBackbone(in_features=D, ensemble_size=K, hidden_size=H)
    with pytest.raises(ValueError, match="build the backbone with in_features=4"):
        backbone(torch.randn(3, 4))
    per_member = L.TabMBackbone(
        in_features=D, ensemble_size=K, hidden_size=H, per_member_batches=True
    )
    with pytest.raises(ValueError, match=r"one batch per member, got \[3, 6\].*model.eval\(\)"):
        per_member.train()(torch.randn(3, D))
    proj = L.LinearEnsemble(in_features=H, out_features=2, ensemble_size=K)
    with pytest.raises(ValueError, match=r"\[B\.\.\., 5, 8\], one row per member, got \[3, 4, 8\]"):
        proj(torch.randn(3, 4, H))
    with pytest.raises(ValueError, match="int out_features >= 1"):
        L.LinearEnsemble(in_features=H, out_features=0, ensemble_size=K)
