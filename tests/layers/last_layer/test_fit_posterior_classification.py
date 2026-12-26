"""``fit_posterior_`` of the classification last layers (design 0020): MM to the optimum."""

import math
import warnings

import numpy as np
import pytest
import torch

import kleros
from kleros.layers.last_layer import _fit

Disc = kleros.layers.VariationalDiscriminativeClassificationCategorical
GP = kleros.layers.SparseGPClassificationCategorical
F64 = torch.float64
DISC_POSTERIOR = ("weight_loc", "bias_loc", "scale_tril_raw")
GP_POSTERIOR = ("inducing_loc", "constant", "scale_tril_raw")
TOL = 1e-14  # the default 1e-9 stops within ~1e-5 of the optimal probabilities


def _data(N=400, D=5, K=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    phi = torch.randn(N, D, generator=g, dtype=F64)
    logits = 2 * phi @ torch.randn(D, K, generator=g, dtype=F64)
    y = torch.distributions.Categorical(logits=logits).sample()
    return phi, y


def _spiral(N=400, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(N, 2, generator=g, dtype=F64) * 4 - 2
    y = (torch.atan2(x[:, 1], x[:, 0]) / (2 * math.pi) * 3 + 1.5).long().clamp(0, 2)
    return x, y


def _gp_head(x, kernel="rbf", **kwargs):
    head = GP(in_features=x.shape[1], num_categories=3, num_inducing=20, kernel=kernel, **kwargs)
    head.init_inducing_(x.float(), generator=torch.Generator().manual_seed(0))
    return head.double()


def _bound(head, x, y, kl_weight=1.0, mask=None):
    """The bound summed over the rows, ``num_train = len(x)``, and its gradients."""
    loss_fn = kleros.losses.ELBOLoss(head, head, num_train=len(x), kl_weight=kl_weight)
    head.zero_grad()
    loss = loss_fn(head(x), y, mask=mask) * len(x)
    loss.backward()
    grads = {k: float(p.grad.abs().max()) for k, p in head.named_parameters() if p.grad is not None}
    return float(loss.detach()), grads


def _assert_same(a, b, rtol=1e-7, atol=1e-9) -> None:
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        np.testing.assert_allclose(p.detach(), q.detach(), rtol=rtol, atol=atol)


# ---------------------------------------------------------------- the optimum


@pytest.mark.parametrize("covariance", ["dense", "diagonal"])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("kl_weight", [1.0, 0.1])
def test_discriminative_bound_is_stationary(covariance, bias, kl_weight) -> None:
    phi, y = _data()
    head = Disc(in_features=5, num_categories=4, covariance=covariance, bias=bias).double()
    batches = [(phi[:150], y[:150]), (phi[150:], y[150:])]
    head.fit_posterior_(batches, kl_weight=kl_weight, tol=TOL)
    _, grads = _bound(head, phi, y, kl_weight)
    for name in DISC_POSTERIOR:
        if name in grads:
            assert grads[name] < 1e-5, (name, grads)


@pytest.mark.parametrize("kernel", ["rbf", "matern52"])
def test_sparse_gp_bound_is_stationary(kernel) -> None:
    x, y = _spiral()
    head = _gp_head(x, kernel).fit_posterior_([(x, y)], kl_weight=0.5, tol=TOL)
    _, grads = _bound(head, x, y, kl_weight=0.5)
    for name in GP_POSTERIOR:
        assert grads[name] < 1e-5, (kernel, name, grads)


def test_the_optimum_does_not_depend_on_the_start() -> None:
    """The bound is convex in the means: two starts reach one optimum."""
    phi, y = _data()
    a = Disc(in_features=5, num_categories=4).double()
    torch.manual_seed(5)
    b = Disc(in_features=5, num_categories=4).double()
    with torch.no_grad():
        b.weight_loc.mul_(30)
    a.fit_posterior_([(phi, y)], tol=TOL)
    b.fit_posterior_([(phi, y)], tol=TOL)
    _assert_same(a, b, rtol=1e-5, atol=1e-6)


def test_the_bound_never_rises() -> None:
    phi, y = _data(seed=2)
    start = Disc(in_features=5, num_categories=4).double()
    state = {k: v.clone() for k, v in start.state_dict().items()}
    values = [_bound(start, phi, y)[0]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for steps in range(1, 8):
            head = Disc(in_features=5, num_categories=4).double()
            head.load_state_dict(state)
            head.fit_posterior_([(phi, y)], max_iter=steps, tol=1e-15)
            values.append(_bound(head, phi, y)[0])
    assert all(b <= a + 1e-9 * abs(a) for a, b in zip(values, values[1:], strict=False)), values
    assert values[-1] < values[0] - 1.0


# ---------------------------------------------------------------- batches


def test_event_shape_and_masks() -> None:
    phi, y = _data()
    y2 = torch.stack([y, (y + 1) % 4], -1)
    observed = torch.rand(y2.shape, generator=torch.Generator().manual_seed(3)) > 0.3
    y_masked = torch.where(observed, y2, torch.full_like(y2, -1))
    head = Disc(in_features=5, num_categories=4, event_shape=2).double()
    head.fit_posterior_([(phi, y_masked, observed)], tol=TOL)
    _, grads = _bound(head, phi, y_masked, mask=observed)
    assert max(grads[k] for k in DISC_POSTERIOR) < 1e-5, grads
    rows = observed[:, 0]
    # MM stops about 3e-7 from the optimum, depending on the start: both heads start from
    # the same state, so that only the mask differs.
    a = Disc(in_features=5, num_categories=4).double()
    b = Disc(in_features=5, num_categories=4).double()
    b.load_state_dict(a.state_dict())
    a.fit_posterior_([(phi, y, rows)], tol=TOL)
    b.fit_posterior_([(phi[rows], y[rows])], tol=TOL)
    _assert_same(a, b, rtol=1e-6, atol=1e-8)


def test_generator_chunks_batch_dims_and_num_train(monkeypatch) -> None:
    phi, y = _data(N=240)
    # The MM steps start from the head's means and stop on the change of the bound, which
    # leaves the means about 3e-7 from the optimum, depending on the start: every head
    # starts from the same state, so that only the way the data come in differs.
    start = Disc(in_features=5, num_categories=4).double().state_dict()

    def head() -> Disc:
        out = Disc(in_features=5, num_categories=4).double()
        out.load_state_dict(start)
        return out

    one = head().fit_posterior_([(phi, y)], tol=TOL)
    gen = (pair for pair in [(phi[:100], y[:100]), (phi[100:], y[100:])])
    chunks = head().fit_posterior_(gen, tol=TOL)
    grid = head()
    grid.fit_posterior_([(phi.reshape(4, 60, 5), y.reshape(4, 60))], tol=TOL)
    monkeypatch.setattr(_fit, "CHUNK", 7)  # several float64 chunks per step
    small = head().fit_posterior_([(phi, y)], tol=TOL)
    for other in (chunks, grid, small):
        _assert_same(one, other, rtol=1e-6, atol=1e-8)
    twice = head()
    twice.fit_posterior_([(phi.repeat(2, 1), y.repeat(2))], tol=TOL)
    scaled = head()
    scaled.fit_posterior_([(phi, y)], num_train=480, tol=TOL)
    _assert_same(twice, scaled, rtol=1e-6, atol=1e-8)


def test_changes_only_the_posterior_and_keeps_the_state_dict_layout() -> None:
    phi, y = _data()
    head = Disc(in_features=5, num_categories=4)
    before = {k: v.clone() for k, v in head.state_dict().items()}
    assert head.fit_posterior_([(phi.float(), y)]) is head
    after = head.state_dict()
    assert {k: (v.shape, v.dtype) for k, v in before.items()} == {
        k: (v.shape, v.dtype) for k, v in after.items()
    }
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed == set(DISC_POSTERIOR)
    x, t = _spiral()
    gp = GP(in_features=2, num_categories=3, num_inducing=10)
    gp.init_inducing_(x.float())
    with torch.no_grad():
        gp.estimate_feature_density_([(x.float(), t)])
    before = {k: v.clone() for k, v in gp.state_dict().items()}
    assert gp.fit_posterior_([(x.float(), t)]) is gp
    changed = {k for k, v in gp.state_dict().items() if not torch.equal(before[k], v)}
    assert changed == set(GP_POSTERIOR)


def test_float32_head_matches_float64() -> None:
    phi, y = _data()
    h64 = Disc(in_features=5, num_categories=4).double().fit_posterior_([(phi, y)], tol=TOL)
    h32 = Disc(in_features=5, num_categories=4).fit_posterior_([(phi.float(), y)], tol=TOL)
    with torch.no_grad():
        p64, p32 = h64(phi), h32(phi.float())
    for name in ("logits", "epistemic_scale"):
        np.testing.assert_allclose(p32[name], p64[name].float(), rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_mps_heads() -> None:
    phi, y = _data()
    head = Disc(in_features=5, num_categories=4).to("mps")
    # tol=TOL: the default 1e-9 stops up to 7e-5 from the optimum, depending on the start.
    head.fit_posterior_([(phi.float().to("mps"), y.to("mps"))], tol=TOL)
    ref = Disc(in_features=5, num_categories=4).double().fit_posterior_([(phi, y)], tol=TOL)
    np.testing.assert_allclose(
        head.weight_loc.detach().cpu(), ref.weight_loc.detach().float(), rtol=1e-4, atol=1e-5
    )
    x, t = _spiral()
    gp = GP(in_features=2, num_categories=3, num_inducing=10)
    gp.init_inducing_(x.float())
    gp.to("mps").fit_posterior_([(x.float().to("mps"), t.to("mps"))])
    assert bool(torch.isfinite(gp.inducing_loc.detach().cpu()).all())


# ---------------------------------------------------------------- errors and warnings


def test_warns_when_not_converged() -> None:
    phi, y = _data()
    head = Disc(in_features=5, num_categories=4).double()
    with pytest.warns(UserWarning, match="stopped after max_iter=1 steps"):
        head.fit_posterior_([(phi, y)], max_iter=1)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"kl_weight": 0.0}, "finite kl_weight > 0"),
        ({"num_train": 0}, "num_train=None"),
        ({"max_iter": 0}, "int max_iter >= 1"),
        ({"max_iter": 10.0}, "int max_iter >= 1"),
        ({"tol": 0.0}, "finite tol > 0"),
        ({"tol": math.nan}, "finite tol > 0"),
    ],
)
def test_argument_errors(kwargs, match) -> None:
    head = Disc(in_features=2, num_categories=3)
    with pytest.raises(ValueError, match=match):
        head.fit_posterior_([(torch.randn(4, 2), torch.tensor([0, 1, 2, 0]))], **kwargs)


def test_batch_errors() -> None:
    head = Disc(in_features=2, num_categories=3)
    x = torch.randn(4, 2)
    with pytest.raises(ValueError, match=r"class indices 0, \.\.\., 2 in y, got 3"):
        head.fit_posterior_([(x, torch.tensor([0, 1, 2, 3]))])
    with pytest.raises(ValueError, match=r"class indices 0, \.\.\., 2 in y, got 0\.5"):
        head.fit_posterior_([(x, torch.tensor([0.0, 0.5, 1.0, 2.0]))])
    with pytest.raises(ValueError, match="got no rows"):
        head.fit_posterior_([])
    with pytest.raises(ValueError, match="per-row statistics and weights are not supported"):
        head.fit_posterior_([(x, torch.zeros(4), torch.ones(4, dtype=torch.bool), x)])
    gp = GP(in_features=2, num_categories=3, num_inducing=3)
    gp.init_inducing_(torch.randn(10, 2))
    mask = torch.zeros(4, dtype=torch.bool)
    with pytest.raises(ValueError, match="no observed label"):
        gp.fit_posterior_([(x, torch.zeros(4, dtype=torch.long), mask)])


def test_delta_raises() -> None:
    x, y = _spiral()
    head = _gp_head(x, expected_nll="delta")
    with pytest.raises(ValueError, match='needs expected_nll="jensen"'):
        head.fit_posterior_([(x, y)])
