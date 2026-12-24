"""AnyOrderCategorical: the chain, the random-order loss, masks and conditionals (design 0037)."""

import itertools
import math
import warnings

import pytest
import torch

import kleros

F64 = torch.float64


def _head(e: int = 3, c: int = 3, seed: int = 0) -> kleros.layers.AnyOrderCategorical:
    head = kleros.layers.AnyOrderCategorical(event_shape=e, num_categories=c, hidden_size=8)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for w in head.parameters():
            w.copy_(torch.randn(w.shape, generator=g))
    return head.double()


def _params(head, batch=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    return head(torch.randn(batch, head.input_size, generator=g, dtype=F64))


def _grid(head) -> torch.Tensor:
    e, c = head.event_shape[0], head.num_categories
    return torch.tensor(list(itertools.product(range(c), repeat=e)), dtype=F64)


def _chain_by_hand(head, p, y, order, observed=None) -> torch.Tensor:
    """log p of the labels in ``order`` given those before, from conditional_probs only."""
    seen = torch.zeros_like(y, dtype=torch.bool)
    total = torch.zeros(y.shape[:-1], dtype=F64)
    for i in order:
        probs = head.conditional_probs(p, y, seen)[..., i, :]
        term = torch.log(torch.gather(probs, -1, y[..., i : i + 1].long())[..., 0])
        if observed is not None:
            term = torch.where(observed[..., i], term, torch.zeros_like(term))
            seen[..., i] = observed[..., i]
        else:
            seen[..., i] = True
        total = total + term
    return total


def _expand(p, n):
    return {k: v[:, None].expand(-1, n, *v.shape[1:]) for k, v in p.items()}


def test_log_prob_is_the_chain_in_the_order_of_the_labels() -> None:
    head = _head()
    p = _params(head)
    grid = _grid(head)
    wide = _expand(p, len(grid))
    y = grid.expand(2, -1, -1)
    lp = head.log_prob(wide, y)
    torch.testing.assert_close(lp, _chain_by_hand(head, wide, y, range(3)), rtol=1e-12, atol=0)
    torch.testing.assert_close(lp.exp().sum(-1), torch.ones(2, dtype=F64), rtol=1e-12, atol=0)


def test_out_of_support_labels_give_minus_inf() -> None:
    head = _head()
    p = _params(head, batch=4)
    y = torch.tensor([[0.0, 1.0, 2.0], [0.0, 3.0, 1.0], [0.5, 1.0, 1.0], [-1.0, 0.0, 0.0]])
    lp = head.log_prob(p, y.double())
    assert torch.isfinite(lp[0]) and torch.all(lp[1:] == -math.inf)


def test_probs_of_the_first_label_are_the_marginal_of_the_chain() -> None:
    head = _head()
    p = _params(head)
    grid = _grid(head)
    mass = head.pdf(_expand(p, len(grid)), grid.expand(2, -1, -1))
    marginal = torch.stack([mass[:, grid[:, 0] == k].sum(-1) for k in range(3)], -1)
    torch.testing.assert_close(head.probs(p)[:, 0], marginal, rtol=1e-12, atol=0)


def test_train_nll_draws_one_order_per_row() -> None:
    """In training mode each row is the chain NLL of one of the E! orders, each as often."""
    head = _head()
    p = _params(head, batch=1)
    y = torch.tensor([[2.0, 0.0, 1.0]], dtype=F64)
    orders = list(itertools.permutations(range(3)))
    by_order = torch.stack([-_chain_by_hand(head, p, y, o)[0] for o in orders])
    assert by_order.std() > 0.1  # the orders differ at these weights
    n = 6000
    torch.manual_seed(0)
    wide = {k: v.expand(n, -1) for k, v in p.items()}
    loss = head.train().train_nll(wide, y.expand(n, -1))
    which = (loss[:, None] - by_order).abs().argmin(-1)
    torch.testing.assert_close(loss, by_order[which], rtol=1e-12, atol=0)
    share = torch.bincount(which, minlength=6).double() / n
    assert torch.all((share - 1 / 6).abs() <= 6 * math.sqrt((1 / 6) * (5 / 6) / n))
    head.eval()
    torch.testing.assert_close(head.train_nll(p, y), -head.log_prob(p, y), rtol=0, atol=0)


def test_masked_loss_is_the_chain_over_the_observed_labels() -> None:
    head = _head().eval()
    p = _params(head, batch=3)
    y = torch.tensor([[2.0, float("nan"), 1.0], [float("nan")] * 3, [0.0, 1.0, float("nan")]])
    mask = ~torch.isnan(y)
    loss = kleros.losses.NLLLoss(head, reduction="none")(p, y, mask=mask)
    y_safe = torch.nan_to_num(y.double())
    want = -_chain_by_hand(head, p, y_safe, range(3), observed=mask)
    want = torch.where(mask.any(-1), want, torch.zeros_like(want))
    torch.testing.assert_close(loss, want, rtol=1e-12, atol=0)
    assert loss[1] == 0  # no label observed: no term
    # In training mode, the observed labels in a random order: finite, and a mass <= 1.
    head.train()
    torch.manual_seed(0)
    loss = kleros.losses.NLLLoss(head, reduction="none")(p, y, mask=mask)
    assert torch.isfinite(loss).all() and torch.all(loss >= 0)


def test_conditional_probs() -> None:
    head = _head()
    p = _params(head)
    y = torch.tensor([[1.0, float("nan"), float("nan")], [2.0, 0.0, float("nan")]], dtype=F64)
    observed = ~torch.isnan(y)
    cond = head.conditional_probs(p, y, observed)
    torch.testing.assert_close(cond.sum(-1), torch.ones(2, 3, dtype=F64))
    torch.testing.assert_close(cond[0, 0], torch.tensor([0.0, 1.0, 0.0], dtype=F64))
    torch.testing.assert_close(cond[1, 1], torch.tensor([1.0, 0.0, 0.0], dtype=F64))
    nothing = torch.zeros_like(observed)
    torch.testing.assert_close(head.conditional_probs(p, y, nothing), head.probs(p))
    # Given the first label, the second is the chain's conditional of the second step.
    y_full = torch.nan_to_num(y)
    first = torch.tensor([[True, False, False]] * 2)
    chain = _chain_by_hand(head, p, y_full, range(2)) - _chain_by_hand(head, p, y_full, range(1))
    got = head.conditional_probs(p, y_full, first)[:, 1]
    torch.testing.assert_close(torch.log(got.gather(-1, y_full[:, 1:2].long()))[:, 0], chain)


def test_conditional_probs_errors() -> None:
    head = _head()
    p = _params(head)
    y = torch.zeros(2, 3, dtype=F64)
    with pytest.raises(TypeError, match="bool"):
        head.conditional_probs(p, y, torch.ones(2, 3))
    with pytest.raises(ValueError, match="shape of y"):
        head.conditional_probs(p, y, torch.ones(2, 1, dtype=torch.bool))
    with pytest.raises(ValueError, match="class index"):
        head.conditional_probs(p, y + 0.5, torch.ones(2, 3, dtype=torch.bool))


def test_transform_noise_matches_the_inverse_cdf_of_each_step() -> None:
    head = _head()
    p = _params(head)
    noise = head.base_noise(p, (5,), generator=torch.Generator().manual_seed(0))
    y = head.transform_noise(p, noise)
    seen = torch.zeros_like(y, dtype=torch.bool)
    wide = {k: v.expand(5, *v.shape) for k, v in p.items()}
    for i in range(3):
        cum = torch.cumsum(head.conditional_probs(wide, y, seen)[..., i, :], -1)
        want = (cum < noise[..., i : i + 1]).sum(-1).clamp(max=2)
        assert torch.equal(y[..., i], want.double())
        seen[..., i] = True


def test_float32_matches_float64() -> None:
    head = _head()
    p = _params(head, batch=6)
    y = head.sample(p, (), generator=torch.Generator().manual_seed(0))
    head32 = _head().float()
    p32 = {k: v.float() for k, v in p.items()}
    torch.testing.assert_close(
        head32.log_prob(p32, y.float()).double(), head.log_prob(p, y), rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(head32.probs(p32).double(), head.probs(p), rtol=1e-5, atol=1e-6)


def test_gradients_reach_the_conditioner() -> None:
    head = _head().float().train()
    raw = torch.randn(4, head.input_size, requires_grad=True)
    y = torch.tensor([[0.0, 1.0, 2.0]] * 4)
    kleros.losses.NLLLoss(head)(head(raw), y).backward()
    for name, w in [("raw", raw), *head.named_parameters()]:
        assert w.grad is not None and torch.isfinite(w.grad).all(), name
        assert w.grad.abs().sum() > 0, name


def test_training_learns_every_conditional() -> None:
    """Three copies of one coin: any observed label gives the others, in any order."""
    torch.manual_seed(0)
    head = kleros.layers.AnyOrderCategorical(event_shape=3, num_categories=2, hidden_size=16)
    proj = torch.nn.Linear(1, head.input_size)
    model = torch.nn.Sequential(proj, head)
    loss_fn = kleros.losses.NLLLoss(head)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(300):
        y = torch.randint(0, 2, (256, 1)).float().expand(-1, 3)
        loss = loss_fn(model(torch.ones(256, 1)), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        p = model(torch.ones(2, 1))
        torch.testing.assert_close(head.probs(p)[0], torch.full((3, 2), 0.5), atol=0.1, rtol=0)
        y = torch.tensor([[float("nan"), float("nan"), 1.0], [float("nan"), 0.0, float("nan")]])
        cond = head.conditional_probs(p, y, ~torch.isnan(y))
        assert torch.all(cond[0, :2, 1] > 0.95) and torch.all(cond[1, [0, 2], 0] > 0.95)
        s = head.sample(p, (2000,), generator=torch.Generator().manual_seed(0))
        assert (s == s[..., :1]).all(-1).double().mean() > 0.95
        assert abs(float(head.nll(p, torch.ones(2, 3)).mean()) - math.log(2)) < 0.1


def test_constructor_errors() -> None:
    make = kleros.layers.AnyOrderCategorical
    for bad in (1, (3, 2), (), 2.0):
        with pytest.raises(ValueError, match="E >= 2"):
            make(event_shape=bad, num_categories=2)
    with pytest.raises(ValueError, match="num_categories >= 2"):
        make(event_shape=3, num_categories=1)
    with pytest.raises(ValueError, match="hidden_size >= 1"):
        make(event_shape=3, num_categories=2, hidden_size=0)
    with pytest.raises(ValueError, match="num_categories >= 2"):
        make(event_shape=3, num_categories=True)
    assert make(event_shape=(4,), num_categories=2).event_shape == (4,)
    assert make.params_size(event_shape=3, num_categories=2, hidden_size=5) == 5


class _FillIn(torch.nn.Module):
    """A served model that predicts the unknown labels from the observed ones."""

    def __init__(self, head: kleros.layers.AnyOrderCategorical) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(4, head.input_size)
        self.head = head

    def forward(self, x: torch.Tensor, y: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        return self.head.conditional_probs(self.head(self.proj(x)), y, observed)


def _fill_in_inputs(head, batch: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    e, c = head.event_shape[0], head.num_categories
    x = torch.cat([torch.randn(batch - 4, 4, generator=g), torch.full((2, 4), 40.0)])
    x = torch.cat([x, torch.full((2, 4), -40.0)])
    y = torch.randint(0, c, (batch, e), generator=g).float()
    observed = torch.rand(batch, e, generator=g) < 0.5
    return x, y, observed


@pytest.mark.onnx
def test_a_module_that_calls_conditional_probs_exports_to_onnx(tmp_path) -> None:
    import onnxruntime as ort

    torch.manual_seed(0)
    model = _FillIn(kleros.layers.AnyOrderCategorical(event_shape=4, num_categories=3)).eval()
    batch = torch.export.Dim("batch")
    program = torch.onnx.export(
        model,
        _fill_in_inputs(model.head, 8, seed=0),
        dynamo=True,
        dynamic_shapes=({0: batch}, {0: batch}, {0: batch}),
    )
    path = tmp_path / "fill_in.onnx"
    program.save(str(path))
    sess = ort.InferenceSession(str(path))
    x, y, observed = _fill_in_inputs(model.head, 13, seed=1)  # another batch size
    names = [i.name for i in sess.get_inputs()]
    (got,) = sess.run(None, dict(zip(names, (x.numpy(), y.numpy(), observed.numpy()), strict=True)))
    with torch.no_grad():
        want = model(x, y, observed)
    torch.testing.assert_close(torch.from_numpy(got), want, rtol=1e-4, atol=1e-5)


@pytest.mark.pt2
def test_a_module_that_calls_conditional_probs_exports_to_pt2() -> None:
    torch.manual_seed(0)
    model = _FillIn(kleros.layers.AnyOrderCategorical(event_shape=4, num_categories=3)).eval()
    batch = torch.export.Dim("batch")
    program = torch.export.export(
        model,
        _fill_in_inputs(model.head, 8, seed=0),
        dynamic_shapes=({0: batch}, {0: batch}, {0: batch}),
    )
    x, y, observed = _fill_in_inputs(model.head, 13, seed=1)
    with torch.no_grad():
        want = model(x, y, observed)
        got = program.module()(x, y, observed)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    # The check of the observed labels is eager only: in the graph a label out of range
    # gives a row of zeros (documented in Raises of conditional_probs).
    bad = torch.where(observed, torch.full_like(y, 7.0), y)
    with torch.no_grad():
        rows = program.module()(x, bad, observed).sum(-1)
    assert torch.all(rows[observed] == 0)
    with pytest.raises(ValueError, match="class index"):
        model(x, bad, observed)


def test_constructor_warns_when_the_one_hot_inputs_are_large() -> None:
    # E^2 * (C + 1): 20^2 * 1001 = 400,400 warns; 14^2 * 3 and 15^2 * 1001 = 225,225 do not.
    with pytest.warns(UserWarning, match=r"E\^2 \* \(C \+ 1\) = 400400 one-hot inputs"):
        kleros.layers.AnyOrderCategorical(event_shape=20, num_categories=1000, hidden_size=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kleros.layers.AnyOrderCategorical(event_shape=14, num_categories=2)
        kleros.layers.AnyOrderCategorical(event_shape=15, num_categories=1000, hidden_size=1)
