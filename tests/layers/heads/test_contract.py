"""Every SPEC rule, run against every head in cases."""

import inspect
import math
import re

import numpy as np
import pytest
import torch
import torch.nn as nn
from cases import CASES, IDS, Case, numpy_params, random_params, ref_target

import kleros

pytestmark = pytest.mark.parametrize("case", CASES, ids=IDS)

RTOL = 1e-6  # reference comparisons in float64


def _close(a: torch.Tensor, b: object, rtol: float = RTOL, atol: float = 0.0) -> None:
    if isinstance(b, torch.Tensor):
        b = b.detach()
    np.testing.assert_allclose(
        np.asarray(a.detach().double()), np.asarray(b, dtype=np.float64), rtol=rtol, atol=atol
    )


def _has_roles(case: Case) -> bool:
    return case.make()._has_buffers


def _scale_only(case: Case) -> bool:
    return case.make()._scale_only


def _stats(case: Case, loc: float, scale: float) -> dict[str, object]:
    """Constructor statistics for the head's kind of standardisation (SPEC §7)."""
    if not _has_roles(case):
        return {}
    e = case.event_shape
    stats = {"target_loc": torch.full(e, loc), "target_scale": torch.full(e, scale)}
    if _scale_only(case):
        del stats["target_loc"]
    return stats


def _constructor_args(case: Case) -> set[str]:
    return set(inspect.signature(case.cls.__init__).parameters)


def _samples_directly(head: kleros.layers.DistributionHead) -> bool:
    """Heads with implicit reparameterisation sample without transform_noise (design D9)."""
    return type(head)._sample_direct is not kleros.layers.DistributionHead._sample_direct


# Draws through transform_noise in the statistical tests. Bisecting heads evaluate a series of
# up to 511 terms per element and step there, so 40 000 draws of a (2, 3) event need gigabytes.
SERVED_DRAWS = 4_000


def _std_tol(x: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Six standard errors of the sample standard deviation, from the fourth moment of ``x``."""
    centred = x - x.mean(0)
    var4 = (centred**2).var(0)  # Var((x - mean)^2), estimated
    return 6 * torch.sqrt(var4 / len(x)) / (2 * std) + 1e-3


def _batch_e(head: kleros.layers.DistributionHead, batch=(64,)) -> tuple[int, ...]:
    return batch + head.event_shape


# ---------------------------------------------------------------- construction (§4, §5)


def test_keyword_only_constructor(case: Case) -> None:
    with pytest.raises(TypeError):
        case.cls(next(iter(case.kwargs.values())))  # type: ignore[misc]


def test_sizes(case: Case) -> None:
    head = case.make()
    if case.last_layer:  # the input is the features of the layer below
        assert head.input_size == case.kwargs["in_features"] == case.cls.params_size(**case.kwargs)
        return
    expected = sum(
        kleros.constraints.get(s.constraint).raw_size(s.shape)
        for s in head.param_specs().values()
        if s.source == "raw"  # known and head-owned values take no raw (design 0003)
    )
    assert head.input_size == expected == case.cls.params_size(**case.kwargs)


def test_input_size_error(case: Case) -> None:
    head = case.make()
    with pytest.raises(ValueError, match=rf"expects {head.input_size} input features .*got 64"):
        head(torch.zeros(3, 64))


def test_forward_shapes_and_plain_dict(case: Case) -> None:
    head = case.make()
    p = head(torch.zeros(5, 4, head.input_size))
    assert type(p) is dict
    assert list(p) == list(head.param_specs())
    for name, spec in head.param_specs().items():
        assert p[name].shape == (5, 4) + spec.shape


def test_positive_floor(case: Case) -> None:
    positive = [n for n, s in case.make().param_specs().items() if s.constraint.startswith("pos")]
    if not positive:
        pytest.skip("no positive distribution parameter")
    if "min_positive" not in _constructor_args(case):
        pytest.skip("no min_positive: the positive distribution parameters are computed")
    head = case.make(min_positive=1e-3)
    p = head(torch.full((2, head.input_size), -1e4))
    for name in positive:
        assert torch.all(p[name] >= 1e-3)


# ---------------------------------------------------------------- densities (§9)


def test_log_prob_matches_reference(case: Case) -> None:
    head = case.make()
    p = random_params(head)
    y = ref_target(case, p)
    ref = case.reference(p).log_prob(y)
    _close(head.log_prob(p, y), ref)
    _close(head.pdf(p, y), ref.exp())


def test_nll_and_to_torch(case: Case) -> None:
    head = case.make()
    p = random_params(head)
    y = ref_target(case, p)
    nll = head.nll(p, y)
    assert nll.shape == (64,)
    e = tuple(range(1, 1 + len(head.event_shape) - head.joint_ndims))
    _close(nll, -head.log_prob(p, y).sum(e) if e else -head.log_prob(p, y))
    if case.torch_equivalent:
        _close(head.to_torch(p).log_prob(y), -nll)
    else:
        with pytest.raises(NotImplementedError, match="no torch.distributions equivalent"):
            head.to_torch(p)
    if case.last_layer:  # the bound of design 0002; test_last_layer.py checks it
        assert torch.all(head.train_nll(p, y) >= -head.log_prob(p, y) - 1e-9)
    elif case.any_order:  # a random order in training mode; test_any_order_categorical.py
        _close(head.eval().train_nll(p, y), -head.log_prob(p, y))
    else:
        _close(head.train_nll(p, y), -head.log_prob(p, y))


def test_cdf_matches_reference(case: Case) -> None:
    head = case.make()
    p = random_params(head)
    y = ref_target(case, p)
    if case.nominal or case.directional or case.matrix:
        with pytest.raises(NotImplementedError, match="no order"):
            head.cdf(p, y)
        return
    _close(head.cdf(p, y), case.ref_cdf(numpy_params(p), y.numpy()), atol=1e-12)


def _atoms(case: Case) -> list[float]:
    """Points where the head puts a mass besides integers: bounds, the zero of a gate."""
    # By name: the tests of one family import no other head (Bazel, design 0044).
    if case.cls.__name__ == "IndependentCensoredNormal":
        return [float(case.kwargs[k]) for k in ("low", "high") if case.kwargs.get(k) is not None]
    if case.cls.__name__ == "IndependentZeroOneInflatedBeta":
        return [0.0, 1.0]
    if case.zero_atom or "ZeroInflated" in case.cls.__name__:
        return [0.0]
    return []


def test_cdf_below_matches_reference(case: Case) -> None:
    # P(Y < y) = P(Y <= y) - P(Y = y): the reference cdf minus the reference mass at an atom
    # (integers, bounds, the zero of a gate), the reference cdf itself elsewhere.
    head = case.make()
    p = random_params(head)
    y = ref_target(case, p)
    if case.nominal or case.directional or case.matrix:
        with pytest.raises(NotImplementedError, match="no order"):
            head.cdf_below(p, y)
        return
    atoms = _atoms(case)
    for point in [y] + [torch.full_like(y, a) for a in atoms]:
        at_atom = torch.full(point.shape, case.discrete, dtype=torch.bool)
        for a in atoms:
            at_atom |= point == a
        ref = case.ref_cdf(numpy_params(p), point.numpy())
        if case.discrete or atoms:  # elementwise heads; joint references give a joint mass
            mass = case.reference(p).log_prob(point).exp().double()
            ref = ref - torch.where(at_atom, mass, 0).numpy()
        _close(head.cdf_below(p, point), ref, atol=1e-12)
        _close(head.bind(p).cdf_below(point), ref, atol=1e-12)
    assert torch.all(head.cdf_below(p, y) <= head.cdf(p, y))


def test_out_of_support_is_minus_inf_not_nan(case: Case) -> None:
    head = case.make()
    p = random_params(head, batch=(3,))
    shape = (3,) + head.event_shape
    for value in (-math.inf, math.inf, -1.0 if case.positive_support else 1e30, 0.0):
        lp = head.log_prob(p, torch.full(shape, value, dtype=torch.float64))
        assert not torch.isnan(lp).any()
        if case.positive_support and value <= 0:
            assert torch.all(lp == -math.inf)
    if case.discrete:
        assert torch.all(head.log_prob(p, torch.full(shape, 0.5, dtype=torch.float64)) == -math.inf)


def test_y_shape_must_match(case: Case) -> None:
    head = case.make()
    p = random_params(head, batch=(4,))
    with pytest.raises(ValueError, match="expects y of shape"):
        head.log_prob(p, torch.zeros((4,) + head.event_shape + (1,)))


def test_params_must_be_the_plain_dict(case: Case) -> None:
    head = case.make()
    p = random_params(head, batch=(4,))
    with pytest.raises(TypeError, match="to_torch"):
        head.safe_value({k: v for k, v in list(p.items())[:-1]})


# ---------------------------------------------------------------- summaries and quantiles


def test_mean_and_stddev(case: Case) -> None:
    head = case.make()
    p = random_params(head)
    ref = case.reference(p)
    supported = head.supported_summaries()
    if "mean" in supported:
        # atol: a censored mean can be ~1e-32 when nearly all mass sits on a zero bound.
        _close(head.mean(p), ref.mean, atol=1e-14)
    else:
        with pytest.raises(ValueError, match="does not support the summary 'mean'"):
            head.mean(p)
    if "stddev" in supported:
        _close(head.stddev(p), ref.stddev, atol=1e-14)
    else:
        with pytest.raises(ValueError, match="does not support the summary 'stddev'"):
            head.stddev(p)
    assert set(head.default_summaries()) <= set(supported)


LEVELS = (1e-4, 0.01, 0.1, 0.5, 0.9, 0.99, 1 - 1e-4)


def test_quantiles(case: Case) -> None:
    head = case.make()
    p = random_params(head)
    if case.nominal or case.directional or case.matrix:
        with pytest.raises(NotImplementedError, match="no order"):
            head.quantiles(p, LEVELS)
        assert head.default_quantiles() == ()
        return
    if case.no_quantiles:  # a cdf, but no quantiles (Tweedie)
        with pytest.raises(NotImplementedError, match="has no quantiles: .* head.sample"):
            head.quantiles(p, LEVELS)
        with pytest.raises(NotImplementedError, match="has no quantiles"):
            head.bind(p).quantile(0.5)
        assert head.default_quantiles() == ()
        return
    qs = head.quantiles(p, LEVELS)
    assert qs.shape == _batch_e(head) + (len(LEVELS),)
    if case.closed_form_quantiles:
        ref = np.stack([case.ref_ppf(numpy_params(p), q) for q in LEVELS], -1)
        _close(qs, ref)
    if not case.discrete:  # a discrete cdf jumps over most levels
        for i, q in enumerate(LEVELS):
            qi = qs[..., i].contiguous()
            c = head.cdf(p, qi)
            # Format floor: the cdf jumps over q between qi and a neighbouring float, so qi is
            # as good as any representable answer (y rounding to 0 or 1, say).
            below = head.cdf(p, torch.nextafter(qi, torch.full_like(qi, -math.inf)))
            above = head.cdf(p, torch.nextafter(qi, torch.full_like(qi, math.inf)))
            straddles = ((c > q) & (below < q)) | ((c < q) & (above > q))
            ok = ((c - q).abs() <= case.quantile_tol) | straddles
            assert torch.all(ok), (q, (c - q).abs().max())
    _close(head.quantile(p, 0.9), qs[..., 4])


def test_quantile_accuracy_float32(case: Case) -> None:
    if case.discrete or case.nominal or case.directional or case.matrix or case.no_quantiles:
        pytest.skip("discrete quantiles are compared exactly in test_quantiles; the rest: none")
    head = case.make()
    p = random_params(head, dtype=torch.float32)
    qs = head.quantiles(p, LEVELS)
    p64 = numpy_params({k: v.double() for k, v in p.items()})
    q64 = head.quantiles({k: v.double() for k, v in p.items()}, LEVELS)
    info = torch.finfo(torch.float32)  # beyond its range float32 overflows or underflows
    representable = (q64.abs() < info.max) & ((q64 == 0) | (q64.abs() > info.tiny))
    for i, q in enumerate(LEVELS):
        # Format floor: where rounding the exact quantile to float32 alone misses the
        # tolerance (y within 6e-8 of 1, say), float32 cannot do better.
        floor = np.abs(case.ref_cdf(p64, q64[..., i].float().double().numpy()) - q)
        keep = representable[..., i].numpy() & (floor <= case.quantile_tol / 2)
        if case.float32_valid is not None:
            keep &= case.float32_valid(p64)
        err = np.abs(case.ref_cdf(p64, qs[..., i].double().numpy()) - q)
        err = err[keep]
        assert err.max(initial=0.0) <= case.quantile_tol, (q, err.max(initial=0.0))


def test_quantile_levels_validated(case: Case) -> None:
    head = case.make()
    p = random_params(head, batch=(2,))
    for bad in ((0.0,), (1.0,), (0.5, 0.5), ()):
        with pytest.raises(ValueError):
            head.quantiles(p, bad)


# ---------------------------------------------------------------- sampling (§9)


def test_sample_shapes_and_determinism(case: Case) -> None:
    head = case.make()
    p = random_params(head, batch=(3,))
    s1 = head.sample(p, (7,), generator=torch.Generator().manual_seed(5))
    s2 = head.sample(p, (7,), generator=torch.Generator().manual_seed(5))
    assert s1.shape == (7, 3) + head.event_shape
    assert torch.equal(s1, s2) and not s1.requires_grad
    if case.no_quantiles:  # sample draws directly; there is no noise to transform
        with pytest.raises(NotImplementedError, match="has no base_noise"):
            head.base_noise(p, (7,))
        return
    noise = head.base_noise(p, (7,), generator=torch.Generator().manual_seed(5))
    if not _samples_directly(head):
        assert torch.equal(head.transform_noise(p, noise), s1)


def test_sample_statistics(case: Case) -> None:
    head = case.make()
    p = random_params(head, batch=(2,), spread=0.3)
    n = SERVED_DRAWS if case.root_finding_sampler else 40_000
    s = head.sample(p, (n,), generator=torch.Generator().manual_seed(0))
    if case.any_order:  # the joint frequencies, against the mass of every label vector
        k, e = head.num_categories, head.event_shape[0]
        grid = torch.cartesian_prod(*[torch.arange(k, dtype=s.dtype)] * e).reshape(-1, e)
        codes = (s * k ** torch.arange(e - 1, -1, -1, dtype=s.dtype)).sum(-1).long()
        freq = torch.stack([(codes == j).double().mean(0) for j in range(len(grid))], -1)
        wide = {name: v[:, None].expand(-1, len(grid), *v.shape[1:]) for name, v in p.items()}
        mass = head.pdf(wide, grid.expand(2, -1, -1).to(p["context"].dtype))
        torch.testing.assert_close(mass.sum(-1), torch.ones(2, dtype=mass.dtype))
        assert torch.all((freq - mass).abs() <= 6 * torch.sqrt(mass * (1 - mass) / n) + 1e-12)
        return
    if case.nominal or case.ordered_classes:
        k = head.num_categories
        freq = torch.stack([(s == j).double().mean(0) for j in range(k)], -1)
        probs = head.probs(p)
        assert torch.all((freq - probs).abs() <= 6 * torch.sqrt(probs * (1 - probs) / n))
        return
    if case.directional or case.matrix:  # unit vectors or SPD matrices: mean and stddev per entry
        draws = {"sample": s}
        if _samples_directly(head):  # the serving path must have the same distribution
            m = SERVED_DRAWS
            noise = head.base_noise(p, (m,), generator=torch.Generator().manual_seed(1))
            draws["transform_noise"] = head.transform_noise(p, noise)
        mean, std = head.mean(p), head.stddev(p)
        for path, x in draws.items():
            if case.directional:
                torch.testing.assert_close(x.norm(dim=-1), torch.ones(x.shape[:-1], dtype=x.dtype))
            else:
                torch.testing.assert_close(x, x.mT)
            assert torch.all((x.mean(0) - mean).abs() <= 6 * std / math.sqrt(len(x))), path
            std_tol = 0.05 * std + 1e-3 if path == "sample" else _std_tol(x, std)
            assert torch.all((x.std(0) - std).abs() <= std_tol), path
        return
    if case.no_quantiles:  # the mean and stddev, the mass at 0 and the cdf at the mean
        mean, std = head.mean(p), head.stddev(p)
        assert torch.all((s.mean(0) - mean).abs() <= 6 * std / math.sqrt(n))
        assert torch.all((s.std(0) - std).abs() <= _std_tol(s, std))
        for point in (torch.zeros_like(mean), mean):
            target = head.cdf(p, point)
            frac = (s <= point).double().mean(0)
            assert torch.all((frac - target).abs() <= 6 * torch.sqrt(target * (1 - target) / n))
        return
    if case.discrete:
        tol = 6 * head.stddev(p) / math.sqrt(n)
        assert torch.all((s.mean(0) - head.mean(p)).abs() <= tol)
        if _samples_directly(head):  # the serving path must have the same distribution
            m = SERVED_DRAWS
            noise = head.base_noise(p, (m,), generator=torch.Generator().manual_seed(1))
            served = head.transform_noise(p, noise)
            served_tol = 6 * head.stddev(p) / math.sqrt(m)
            assert torch.all((served.mean(0) - head.mean(p)).abs() <= served_tol)
        return
    # The sample median is robust for every head, heavy tails included.
    median = s.median(0).values
    q25, q75 = head.quantile(p, 0.25), head.quantile(p, 0.75)
    tol = 6 * (q75 - q25) / math.sqrt(n)
    assert torch.all((median - head.quantile(p, 0.5)).abs() <= tol)
    q90 = head.quantile(p, 0.9)
    target = head.cdf(p, q90)  # 0.9 for continuous heads; more on an atom (censored heads)
    frac = (s <= q90).double().mean(0)
    assert torch.all((frac - target).abs() <= 6 * torch.sqrt(target * (1 - target) / n) + 1e-12)
    if _samples_directly(head):  # the serving path must have the same distribution
        m = SERVED_DRAWS
        noise = head.base_noise(p, (m,), generator=torch.Generator().manual_seed(1))
        frac = (head.transform_noise(p, noise) <= q90).double().mean(0)
        assert torch.all((frac - target).abs() <= 6 * torch.sqrt(target * (1 - target) / m))


def test_sample_has_no_gradient_even_from_trainable_params(case: Case) -> None:
    head = case.make()
    p = head(torch.randn(3, head.input_size, requires_grad=True))
    assert not head.sample(p, (2,)).requires_grad


def test_rsample(case: Case) -> None:
    head = case.make()
    raw = torch.randn(3, head.input_size, dtype=torch.float64, requires_grad=True)
    p = head(raw)
    if head.has_rsample:
        s = head.rsample(p, (4,), generator=torch.Generator().manual_seed(0))
        s.sum().backward()
        assert raw.grad is not None and torch.isfinite(raw.grad).all()
    else:
        with pytest.raises(NotImplementedError):
            head.rsample(p, (4,))


def test_quantile_gradients_match_finite_differences(case: Case) -> None:
    """Quantiles found by a root finder have implicit gradients, as closed forms have exact ones."""
    if case.nominal or case.discrete or case.directional or case.matrix or case.no_quantiles:
        pytest.skip("whole-number quantiles are piecewise constant; the rest have none")
    head = case.make()
    g = torch.Generator().manual_seed(0)
    raw0 = torch.randn((3, head.input_size), generator=g, dtype=torch.float64) * 0.7
    for name, _, offset, size in head._layout:
        if name == "gate_logits":  # keep the atom below the levels: the quantile jumps there
            raw0[:, offset : offset + size] = -3.0
    levels = (0.1, 0.5, 0.9)
    raw = raw0.clone().requires_grad_(True)
    q = head.quantiles(head(raw), levels)
    (grad,) = torch.autograd.grad(q.sum(), raw)
    # eps = 1e-2: bisections (mixtures) resolve their variable to about 2e-7, so
    # smaller steps measure their rounding rather than the derivative. Richardson's
    # extrapolation from eps and eps/2 removes the error of order eps^2, which a quantile
    # of large curvature (a log-logistic of concentration 0.2 at q = 0.9) would show.

    def central(eps: float) -> torch.Tensor:
        fd = torch.zeros_like(raw0)
        with torch.no_grad():
            for j in range(head.input_size):
                d = torch.zeros_like(raw0)
                d[:, j] = eps
                hi, lo = (
                    head.quantiles(head(raw0 + d), levels),
                    head.quantiles(head(raw0 - d), levels),
                )
                fd[:, j] = (hi - lo).reshape(3, -1).sum(-1) / (2 * eps)
        return fd

    fd = (4 * central(5e-3) - central(1e-2)) / 3
    assert torch.isfinite(grad).all()
    torch.testing.assert_close(grad, fd, rtol=0, atol=2e-3 * float(fd.abs().max()) + 1e-9)


def test_samples_stay_in_the_support(case: Case) -> None:
    """Float32 draws never round onto a bound or to infinity: log_prob of a sample is finite."""
    head = case.make()
    for spread in (1.0, 3.0):
        g = torch.Generator().manual_seed(0)
        p = head(torch.randn((256, head.input_size), generator=g) * spread)
        wide = {k: v.expand((16,) + v.shape) for k, v in p.items()}
        draws = {"sample": head.sample(p, (16,), generator=torch.Generator().manual_seed(1))}
        if not case.no_quantiles:
            noise = head.base_noise(p, (16,), generator=torch.Generator().manual_seed(1))
            draws["transform_noise"] = head.transform_noise(p, noise)
        for path, x in draws.items():
            lp = head.log_prob(wide, x)
            assert torch.isfinite(lp).all(), (path, spread, x[~torch.isfinite(lp)][:4])


def test_bad_noise_shape(case: Case) -> None:
    head = case.make()
    p = random_params(head, batch=(3,))
    if case.no_quantiles:
        with pytest.raises(NotImplementedError, match="has no transform_noise"):
            head.transform_noise(p, torch.zeros(2, 3, *head.event_shape))
        return
    noise = head.base_noise(p, (2,))
    bad = (
        {k: v[..., :1] if v.ndim > 1 else v[:1] for k, v in noise.items()}
        if isinstance(noise, dict)
        else torch.zeros(2, 4)
    )
    with pytest.raises(ValueError):
        head.transform_noise(p, bad)


def test_kl_divergence(case: Case) -> None:
    head = case.make()
    p, q = random_params(head, seed=0), random_params(head, seed=1)
    if not head.has_kl:
        assert type(head)._kl is kleros.layers.DistributionHead._kl
        with pytest.raises(NotImplementedError, match="no closed-form KL divergence"):
            head.kl_divergence(p, q)
        return
    kl = head.kl_divergence(p, q)
    y = ref_target(case, p)
    assert kl.shape == head.log_prob(p, y).shape
    assert torch.all(kl >= -1e-12)
    _close(head.kl_divergence(p, p), torch.zeros_like(kl), atol=1e-12)
    total = kl.sum(tuple(range(1, kl.ndim))) if kl.ndim > 1 else kl
    try:
        ref = torch.distributions.kl_divergence(head.to_torch(p), head.to_torch(q))
    except NotImplementedError:
        pass  # no torch formula (Weibull, von Mises): test_kl.py integrates numerically
    else:
        _close(total, ref, atol=1e-10)
    with pytest.raises(ValueError, match="same batch shape"):
        head.kl_divergence(p, random_params(head, batch=(3,)))


def test_entropy(case: Case) -> None:
    head = case.make()
    assert ("entropy" in head.supported_summaries()) == head.has_entropy
    p = random_params(head, batch=(16,))
    if not head.has_entropy:
        with pytest.raises(NotImplementedError, match="no closed-form entropy"):
            head.entropy(p)
        return
    h = head.entropy(p)
    y = ref_target(case, p)
    assert h.shape == head.log_prob(p, y).shape
    try:
        ref = case.reference(p).entropy()
    except (NotImplementedError, AttributeError):
        pass  # no torch formula (asymmetric Laplace): the Monte Carlo check below
    else:
        _close(h, ref, atol=1e-10)
    # -E[log p(Y)] by Monte Carlo, six standard errors.
    draws = 20_000
    z = head.sample(p, (draws,), generator=torch.Generator().manual_seed(0))
    nll = -head.log_prob({k: v.expand(draws, *v.shape) for k, v in p.items()}, z)
    tol = 6 * nll.std(0) / math.sqrt(draws) + 1e-3
    ok = (nll.mean(0) - h).abs() <= tol
    if case.mc_valid is not None:
        ok |= ~torch.as_tensor(case.mc_valid(numpy_params(p)))
    assert torch.all(ok)
    # float32: absolute in nats, relative to the size of the entropy.
    p32 = {k: v.float() for k, v in p.items()}
    h32 = head.entropy(p32)
    assert h32.dtype == torch.float32
    ref64 = head.entropy({k: v.double() for k, v in p32.items()})
    _close(h32, ref64, rtol=1e-6, atol=1e-6 * float(ref64.abs().max().clamp(min=1)))


CVAR_LEVELS = (0.01, 0.3, 0.9, 0.999)


def _excess_reference(case: Case, p: dict[str, np.ndarray], k: np.ndarray) -> np.ndarray:
    """The integral of the survival function of the scipy cdf above ``k``, per element."""
    from scipy import integrate

    out = np.empty(k.shape)
    marginal = case.extra.get("marginal")
    if callable(marginal):  # elementwise parameters of the marginals
        p = marginal(p)
    for idx in np.ndindex(k.shape):
        # Per-sample values (the sparse GP's ood_score) have no event axes.
        one = {n: np.asarray(v[idx[: v.ndim]]) for n, v in p.items()}

        def survival(x: float, one: dict[str, np.ndarray] = one) -> float:
            if case.ref_sf is not None:
                return float(case.ref_sf(one, np.asarray(x)))
            return float(1 - case.ref_cdf(one, np.asarray(x)))

        lower = float(k[idx])
        if case.ref_excess is not None:
            out[idx] = case.ref_excess(one, lower)
            continue
        if case.discrete:
            # The survival function is constant on [n, n + 1): a sum of unit pieces, which
            # quad over a staircase would miss.
            first = math.floor(lower)
            total = (first + 1 - lower) * survival(first)
            for start in range(first + 1, first + 10**6, 4096):
                xs = np.arange(start, start + 4096, dtype=np.float64)
                piece = float(sum(survival(x) for x in xs))
                total += piece
                if piece <= 1e-17 * total:
                    break
            out[idx] = total
            continue
        # A bounded support ends the integral at its upper bound, where the survival
        # function drops to 0 with a kink that quad over [k, inf) misses.
        high = one["high"] if "high" in one else case.kwargs.get("high", case.support_end)
        if high is not None and math.isfinite(float(high)):  # type: ignore[arg-type]
            end = float(high)  # type: ignore[arg-type]
            out[idx] = (
                0.0
                if lower >= end
                else integrate.quad(survival, lower, end, epsabs=0, epsrel=1e-12, limit=500)[0]
            )
            continue
        if "edges" in one:
            # A histogram with tails: the survival function has a kink at every edge, which
            # one quad over [k, inf) does not resolve; integrate between the edges.
            cuts = [lower, *(float(x) for x in one["edges"] if x > lower)]
            out[idx] = (
                sum(
                    integrate.quad(survival, a, b, epsabs=0, epsrel=1e-12, limit=500)[0]
                    for a, b in zip(cuts[:-1], cuts[1:], strict=True)
                )
                + integrate.quad(survival, cuts[-1], np.inf, epsabs=0, epsrel=1e-11, limit=500)[0]
            )
            continue
        if not (case.positive_support and lower > 0):
            out[idx] = integrate.quad(survival, lower, np.inf, epsabs=0, epsrel=1e-11, limit=500)[0]
            continue
        # A positive head may reach far beyond its quantiles (a Weibull of concentration
        # 0.03 has its mean at 1e36 of its scale), where one quad over [k, inf) misses the
        # mass: in t = log x, in pieces of width 2 until they no longer add.
        total, t = 0.0, math.log(lower)
        for _ in range(1000):
            piece = integrate.quad(
                lambda s, f=survival: f(math.exp(s)) * math.exp(s),
                t,
                t + 2,
                epsabs=0,
                epsrel=1e-12,
                limit=200,
            )[0]
            total, t = total + piece, t + 2
            if piece <= 1e-16 * total or t > 700:
                break
        out[idx] = total
    return out


def _lower_tail_reference(
    case: Case, one: dict[str, np.ndarray], upper: float, level: float
) -> float:
    """The lower tail mean of a positive head below its quantile ``upper``, from scipy.

    ``E[Y; Y <= q] = q F(q) - int_0^q F``, so the value is ``q - int_0^q F / level``.
    """
    from scipy import integrate

    # Pieces a decade wide from the bulk up: the cdf rises steeply near the scale.
    cuts = [0.0, *(c for c in upper * np.logspace(-8, 0, 33) if c > 0)]
    area = sum(
        integrate.quad(
            lambda x, one=one: float(case.ref_cdf(one, np.asarray(x))),
            a,
            b,
            epsabs=0,
            epsrel=1e-13,
            limit=200,
        )[0]
        for a, b in zip(cuts[:-1], cuts[1:], strict=True)
    )
    return upper - area / level


def _check_lower_tail_only(
    case: Case, head: kleros.layers.DistributionHead, p: dict[str, torch.Tensor]
) -> None:
    """A positive head without a mean: its lower tail mean against the scipy cdf."""
    pn = numpy_params(p)
    for level in CVAR_LEVELS:
        q = head.quantile(p, level)
        lower = head.lower_cvar(p, level)
        assert lower.shape == q.shape and torch.all((lower > 0) & (lower <= q))
        ref = np.empty(q.shape)
        for idx in np.ndindex(q.shape):
            one = {n: np.asarray(v[idx]) for n, v in pn.items()}
            ref[idx] = _lower_tail_reference(case, one, float(q[idx]), level)
        _close(lower, ref, rtol=1e-7)
        _close(head.bind(p).lower_cvar(level), lower)
    p32 = {k: v.float() for k, v in p.items()}
    for level in (0.05, 0.95):
        got = head.lower_cvar(p32, level)
        want = head.lower_cvar({k: v.double() for k, v in p32.items()}, level)
        assert got.dtype == torch.float32
        _close(got, want, rtol=1e-6)


def test_quantile_tail_and_entropy_gradients_are_finite(case: Case) -> None:
    """Every closed form backpropagates without nan, in branches not taken too.

    Integer quantiles carry no gradient (§9.2); the conditional values at risk built on
    them still do, through the excess.
    """
    head = case.make()
    p = random_params(head, batch=(5,))
    leaves = {k: v.detach().requires_grad_() for k, v in p.items() if v.is_floating_point()}
    p = {**p, **leaves}
    has_mean = "mean" in head.supported_summaries()
    calls = []
    if not (case.nominal or case.directional or case.matrix or case.no_quantiles):
        calls.append(lambda: head.quantiles(p, (0.05, 0.5, 0.95)))
    if head.has_cvar and has_mean:
        k = head.quantiles(p, (0.05, 0.5, 0.95)).detach()
        calls += [lambda i=i: head.expected_excess(p, k[..., i]) for i in range(3)]
        calls += [lambda: head.upper_cvar(p, 0.9), lambda: head.lower_cvar(p, 0.1)]
    if head.has_entropy:
        calls.append(lambda: head.entropy(p))
    for call in calls:
        for v in leaves.values():
            v.grad = None
        out = call()
        if not out.requires_grad:  # an integer quantile
            continue
        out.sum().backward()
        for name, v in leaves.items():
            assert v.grad is None or torch.isfinite(v.grad).all(), name


def test_expected_excess_and_cvar(case: Case) -> None:
    head = case.make()
    p = random_params(head, batch=(5,))
    if not head.has_cvar:
        # A head whose tail has no meaning says why (§9.17); the others point to samples.
        reason = "has_cvar is False" if head._tail_error is None else re.escape(head._tail_error)
        with pytest.raises(NotImplementedError, match=reason):
            head.expected_excess(p, head.safe_value(p))
        with pytest.raises(NotImplementedError, match=reason):
            head.upper_cvar(p, 0.9)
        with pytest.raises(NotImplementedError, match=reason):
            head.lower_cvar(p, 0.1)
        return
    if "mean" not in head.supported_summaries():  # Student's t with df <= 1, Lévy
        infinite = [
            lambda: head.expected_excess(p, head.safe_value(p)),
            lambda: head.upper_cvar(p, 0.9),
        ]
        if not case.positive_support:  # an unbounded lower tail has no mean either
            infinite.append(lambda: head.lower_cvar(p, 0.1))
        for call in infinite:
            with pytest.raises(ValueError, match="no mean"):
                call()
        if case.positive_support:
            _check_lower_tail_only(case, head, p)
        return
    # Where the mean depends on a distribution parameter, the elements without one are
    # inf (excess, upper tail) and NaN (lower tail), and the checks below use the others.
    # Only element-wise heads declare mean_exists; the others keep their shapes.
    pn = numpy_params(p)
    some, exists = pn, None
    if case.mean_exists is not None:
        exists = torch.as_tensor(case.mean_exists(pn))
        some = {name: v[exists.numpy()] for name, v in pn.items()}

    def sel(x: torch.Tensor) -> torch.Tensor:
        return x if exists is None else x[exists]

    def missing(x: torch.Tensor) -> torch.Tensor:
        return x[:0] if exists is None else x[~exists]

    # Without a mean, the lower tail mean of some elements is finite (design 0033).
    heavy = None
    if exists is not None:
        heavy = torch.zeros_like(exists)
        if case.lower_exists is not None:
            heavy = ~exists & torch.as_tensor(case.lower_exists(pn))

    # The excess against the integral of the reference survival function, at quantiles.
    qs = head.quantiles(p, (0.05, 0.5, 0.95))
    for i in range(qs.shape[-1]):
        k = qs[..., i] + (0.25 if case.discrete else 0.0)  # off the atoms too
        got = head.expected_excess(p, k)
        assert got.shape == k.shape and torch.all(got >= 0)
        assert torch.all(torch.isinf(missing(got)))
        ref = _excess_reference(case, some, sel(k).numpy())
        _close(sel(got), ref, rtol=1e-6, atol=1e-12)
    mean = head.mean(p)
    for level in CVAR_LEVELS:
        q = head.quantile(p, level)
        upper, lower = head.upper_cvar(p, level), head.lower_cvar(p, level)
        assert upper.shape == q.shape == lower.shape
        assert torch.all(torch.isinf(missing(upper)))
        if exists is not None and heavy is not None:
            assert torch.all(torch.isnan(lower[~exists & ~heavy]))
            for idx in zip(*torch.nonzero(heavy, as_tuple=True), strict=True):
                one = {n: np.asarray(v[tuple(int(i) for i in idx)]) for n, v in pn.items()}
                ref = _lower_tail_reference(case, one, float(q[idx]), level)
                assert 0 < float(lower[idx]) <= float(q[idx])
                assert abs(float(lower[idx]) / ref - 1) < 1e-7, (idx, level)
        upper, lower, q, m = sel(upper), sel(lower), sel(q), sel(mean)
        assert torch.all(lower <= q + 1e-12) and torch.all(q <= upper + 1e-12)
        # Rockafellar-Uryasev, and the mean as the mixture of the two tails.
        excess = sel(head.expected_excess(p, head.quantile(p, level)))
        _close(upper, q + excess / (1 - level), rtol=1e-9, atol=1e-12)
        _close(level * lower + (1 - level) * upper, m, rtol=1e-9, atol=1e-12)
        d = head.bind(p)
        _close(sel(d.upper_cvar(level)), upper)
        _close(sel(d.lower_cvar(level)), lower)
    _close(head.bind(p).expected_excess(mean), head.expected_excess(p, mean))
    with pytest.raises(ValueError, match="must lie in"):
        head.upper_cvar(p, 1.0)
    with pytest.raises(TypeError, match="one level"):
        head.lower_cvar(p, (0.1, 0.2))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="expects y of shape"):
        head.expected_excess(p, mean[:2])
    # float32 against float64 on the same distribution parameters.
    p32 = {k: v.float() for k, v in p.items()}
    p64 = {k: v.double() for k, v in p32.items()}
    for level in (0.05, 0.95):
        for fn in (head.upper_cvar, head.lower_cvar):
            got, want = fn(p32, level), fn(p64, level)
            assert got.dtype == torch.float32
            got, want = sel(got), sel(want)
            _close(got, want, rtol=1e-4, atol=1e-5 * float(want.abs().max().clamp(min=1)))
    k32 = head.quantile(p32, 0.5)
    got = sel(head.expected_excess(p32, k32))
    want = sel(head.expected_excess(p64, k32.double()))
    _close(got, want, rtol=1e-4, atol=1e-6 * float(want.abs().max()))


def test_bind(case: Case) -> None:
    head = case.make()
    p = random_params(head, batch=(4,))
    y = ref_target(case, p)
    d = head.bind(p)
    _close(d.log_prob(y), head.log_prob(p, y))
    if not (case.nominal or case.directional or case.matrix):
        _close(d.cdf(y), head.cdf(p, y))
    if not (case.nominal or case.directional or case.matrix or case.no_quantiles):
        _close(d.quantiles((0.2, 0.7)), head.quantiles(p, (0.2, 0.7)))
    _close(d.safe_value(), head.safe_value(p))
    if "mean" in head.supported_summaries():
        _close(d.mean, head.mean(p))


def test_safe_value_in_support_and_detached(case: Case) -> None:
    head = case.make()
    # A fixed draw: the test runs in any order under xdist (AGENTS.md, "Tests").
    g = torch.Generator().manual_seed(0)
    raw = torch.randn(4, head.input_size, generator=g, requires_grad=True) * 30
    p = head(raw)
    v = head.safe_value(p)
    assert v.shape == (4,) + head.event_shape and not v.requires_grad
    assert torch.isfinite(head.log_prob(p, v)).all()
    assert head._in_support(v).all()


# ---------------------------------------------------------------- dtypes (§8)


def test_compute_dtype(case: Case) -> None:
    head = case.make()
    p16 = head(torch.zeros(2, head.input_size, dtype=torch.float16))
    assert all(v.dtype == torch.float32 for v in p16.values())
    p64 = head(torch.zeros(2, head.input_size, dtype=torch.float64))
    assert all(v.dtype == torch.float64 for v in p64.values())


def test_autocast_is_disabled(case: Case) -> None:
    head = case.make()
    proj = nn.Linear(4, head.input_size)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        p = head(proj(torch.randn(3, 4)))
        lp = head.log_prob(p, head.safe_value(p))
    assert lp.dtype == torch.float32


def test_half_buffers_rejected(case: Case) -> None:
    if not _has_roles(case):
        pytest.skip("no standardisation buffers")
    head = case.make().half()
    with pytest.raises(TypeError, match="autocast"):
        head(torch.zeros(2, head.input_size))


# ---------------------------------------------------------------- standardisation (§7)


def test_heads_without_roles_reject_stats(case: Case) -> None:
    if _has_roles(case):
        pytest.skip("the head has a location or scale role")
    if case.kwargs.get("bounds") == "auto":
        pytest.skip("bounds='auto': estimate_target_stats_ sets the bins of the histogram")
    with pytest.raises(TypeError):  # the constructor does not even take them
        case.cls(**case.kwargs, target_loc=1.0)
    with pytest.raises(TypeError, match="no target stats"):
        case.make().estimate_target_stats_(torch.zeros((4,) + case.event_shape))


def test_standardisation_transforms_roles(case: Case) -> None:
    if not _has_roles(case):
        pytest.skip("no location or scale role")
    head0, head1 = case.make(), case.make(**_stats(case, 3.0, 7.0))
    raw = torch.randn(5, head0.input_size, dtype=torch.float64)
    p0, p1 = head0(raw), head1(raw)
    for name, spec in head0.param_specs().items():
        if spec.role == "location":
            _close(p1[name], 3.0 + 7.0 * p0[name])  # only affine heads have a location role
        elif spec.role == "scale":
            _close(p1[name], 7.0 * p0[name])
        else:
            _close(p1[name], p0[name])


def test_nll_offset(case: Case) -> None:
    if case.log_target:
        pytest.skip("the log-normal offset includes the Jacobian; see test_lognormal.py")
    if not _has_roles(case):
        pytest.skip("no location or scale role")
    if case.discrete:
        pytest.skip("count heads scale the rate, not y, so there is no offset (SPEC §7)")
    if case.bounded:
        pytest.skip("the bounds are in original units, so the two heads differ in support")
    if case.zero_atom:
        pytest.skip("the atom at 0 is a mass: the offset applies to positive targets only")
    e = case.event_shape
    head0 = case.make()
    head1 = case.make(**_stats(case, -2.0, 5.0))
    raw = torch.randn(6, head0.input_size, dtype=torch.float64)
    y_std = ref_target(case, head0(raw))
    y = (0.0 if _scale_only(case) else -2.0) + 5.0 * y_std
    offset = math.prod(e) * math.log(5.0)
    _close(head1.nll(head1(raw), y), head0.nll(head0(raw), y_std) + offset)


def test_estimate_target_stats(case: Case) -> None:
    if not _has_roles(case):
        pytest.skip("no location or scale role")
    e = case.event_shape
    g = torch.Generator().manual_seed(0)
    y = torch.rand((50,) + e, generator=g, dtype=torch.float64) * 4 + 1
    if case.discrete:
        y = torch.floor(y)  # counts
    if case.bounded:  # inside [low, high]
        lo, hi = case.make()._lo, case.make()._hi
        y = lo + (min(hi, lo + 4.0) - lo) * (y - 1) / 4
    y[0] = float("nan")
    mask = torch.ones(50, dtype=torch.bool)
    mask[1] = False
    head = case.make().estimate_target_stats_(y, mask=mask)
    t = torch.log(y[2:]) if case.log_target else y[2:]
    if _scale_only(case):
        # The harmonic mean for the Lévy head, whose mean does not exist, and the geometric
        # mean for the log-logistic and Dagum heads, whose mean may not exist (SPEC §7.2).
        want = {
            "mean": lambda: t.mean(0),
            "harmonic": lambda: 1 / (1 / t).mean(0),
            "geometric": lambda: t.log().mean(0).exp(),
        }[case.scale_statistic]()
        _close(head.target_scale, want, rtol=1e-6)
        assert not hasattr(head, "target_loc")
        return
    if case.quartile_stats:  # the stable head: no mean or variance need exist
        q25, q50, q75 = torch.quantile(t, torch.tensor([0.25, 0.5, 0.75]).double(), dim=0)
        _close(head.target_loc, q50, rtol=1e-6)
        _close(head.target_scale, (q75 - q25) / 2, rtol=1e-6)
        return
    _close(head.target_loc, t.mean(0), rtol=1e-6)
    _close(head.target_scale, t.std(0, correction=0), rtol=1e-6)
    assert head.target_loc.dtype == torch.float32


def test_estimate_target_stats_errors(case: Case) -> None:
    if not _has_roles(case):
        pytest.skip("no location or scale role")
    e = case.event_shape
    head = case.make()
    if _scale_only(case):
        # zeros are out of support for positive heads; for counts their mean is not positive
        with pytest.raises(ValueError, match="mean of y|out of support"):
            head.estimate_target_stats_(torch.zeros((5,) + e))
        with pytest.raises(ValueError, match="out of support"):
            head.estimate_target_stats_(-torch.ones((5,) + e))
        return
    with pytest.raises(ValueError, match="at least 2"):
        head.estimate_target_stats_(torch.ones((1,) + e))
    with pytest.raises(ValueError, match="zero spread"):
        head.estimate_target_stats_(torch.ones((5,) + e))
    if e:
        with pytest.raises(ValueError, match="event_shape"):
            head.estimate_target_stats_(torch.ones(5, 7, 7, 7))
    with pytest.raises(TypeError, match="bool"):
        head.estimate_target_stats_(torch.ones((5,) + e), mask=torch.ones(5))
    if case.positive_support:
        with pytest.raises(ValueError, match="out of support"):
            head.estimate_target_stats_(-torch.ones((5,) + e))


def test_per_row_stats(case: Case) -> None:
    """forward(raw, target_loc=, target_scale=) standardises each row with its own stats."""
    head = case.make()
    e = case.event_shape
    g = torch.Generator().manual_seed(0)
    raw = torch.randn(3, head.input_size, generator=g, dtype=torch.float64)
    # forward never sees a target, so per-row stats cannot leak y through the head.
    assert "y" not in inspect.signature(head.forward).parameters
    if not _has_roles(case):
        for name in ("target_loc", "target_scale"):
            with pytest.raises(TypeError, match="location or scale role"):
                head(raw, **{name: torch.ones((3,) + e)})
        return
    locs, scales = (-2.0, 0.5, 7.0), (0.25, 1.0, 40.0)
    row: dict[str, torch.Tensor] = {
        "target_scale": torch.stack([torch.full(e, s, dtype=torch.float64) for s in scales])
    }
    if not _scale_only(case):
        row["target_loc"] = torch.stack([torch.full(e, v, dtype=torch.float64) for v in locs])
    p = head(raw, **row)
    for i in range(3):
        # Row i equals a head built with row i's stats, and a batch of one gives the same.
        ref = case.make(**_stats(case, locs[i], scales[i]))(raw[i : i + 1])
        alone = head(raw[i : i + 1], **{k: v[i : i + 1] for k, v in row.items()})
        for name in p:  # NaN: a summary not estimated yet (ood_rank)
            torch.testing.assert_close(
                p[name][i : i + 1], ref[name].double(), rtol=1e-6, atol=0, equal_nan=True
            )
            # Exact for elementwise heads; a last layer's matmul sums in a batch-size order.
            exact = 1e-12 if case.last_layer else 0.0
            torch.testing.assert_close(
                alone[name], p[name][i : i + 1], rtol=exact, atol=exact, equal_nan=True
            )
    # One statistic alone replaces only its own buffer.
    only_scale = head(raw, target_scale=row["target_scale"])
    ref = [case.make(**_stats(case, 0.0, s))(raw[i : i + 1]) for i, s in enumerate(scales)]
    for name in only_scale:
        torch.testing.assert_close(
            only_scale[name],
            torch.cat([r[name] for r in ref]).double(),
            rtol=1e-6,
            atol=0,
            equal_nan=True,
        )
    with pytest.raises(ValueError, match=r"shape \[B\.\.\., \*event_shape\]"):
        head(raw, target_scale=torch.ones((4,) + e))
    with pytest.raises(TypeError, match="as a Tensor"):
        head(raw, target_scale=2.0)  # type: ignore[arg-type]
    if _scale_only(case):
        with pytest.raises(TypeError, match="scale-only"):
            head(raw, target_loc=torch.zeros((3,) + e))


def test_constructor_stats_validated(case: Case) -> None:
    if not _has_roles(case):
        pytest.skip("no location or scale role")
    with pytest.raises(ValueError, match="target_scale must be > 0"):
        case.make(target_scale=0.0)
    with pytest.raises(ValueError, match="scalar or exactly event_shape"):
        case.make(target_scale=torch.ones(9, 9))
    with pytest.raises(ValueError, match="finite"):
        case.make(target_scale=float("nan"))
    if _scale_only(case):
        with pytest.raises(TypeError):  # the constructor does not take target_loc
            case.cls(**case.kwargs, target_loc=1.0)


# ---------------------------------------------------------------- initialisation (§11)


def _init_values(head: kleros.layers.DistributionHead) -> dict[str, object]:
    values: dict[str, object] = {}
    for name, spec in head.param_specs().items():
        if spec.source != "raw":
            continue  # known and head-owned values are not set through proj (design 0003)
        k = spec.shape[-1] if spec.shape else 1
        base = torch.linspace(0.5, 2.0, k, dtype=torch.float64)
        base = base[0] if spec.shape == () else base.expand(spec.shape).clone()
        if spec.constraint == "logits_softmax":
            values[name.replace("logits", "probs")] = torch.softmax(base, -1)
        elif spec.constraint == "logits_sigmoid":
            values[name.replace("logits", "probs")] = base / 2.5  # inside (0, 1)
        elif spec.constraint == "unit_interval":
            values[name] = base / 2.5
        elif spec.constraint == "unit_vector":
            values[name] = base / base.norm(dim=-1, keepdim=True)
        elif spec.constraint == "lower_cholesky":
            n = spec.shape[-1]
            values[name] = torch.diag(torch.linspace(0.5, 2.0, n, dtype=torch.float64)) * 4
        elif spec.role == "location":
            values[name] = base * 10 - 3
        else:
            values[name] = base * 4
    return values


def test_init_bias_round_trip(case: Case) -> None:
    if case.last_layer:
        with pytest.raises(TypeError, match="no proj to initialise"):
            case.make().init_bias_(nn.Linear(5, 3))
        return
    head = case.make(**_stats(case, 10.0, 3.0))
    proj = nn.Linear(5, head.input_size)
    values = _init_values(head)
    head.init_bias_(proj, zero_weight=True, **values)
    p = head(proj(torch.randn(3, 5)))
    for key, value in values.items():
        name = key.replace("probs", "logits")
        constraint = head.param_specs()[name].constraint
        squash = torch.sigmoid if constraint == "logits_sigmoid" else lambda t: torch.softmax(t, -1)
        got = squash(p[name]) if key != name else p[name]
        expected = torch.as_tensor(value).expand_as(got).to(got.dtype)
        np.testing.assert_allclose(got.detach().numpy(), expected.numpy(), rtol=1e-4, atol=3e-5)


def test_init_bias_errors(case: Case) -> None:
    if case.last_layer:
        pytest.skip("no raw layout: init_bias_ raises TypeError (test_init_bias_round_trip)")
    head = case.make()
    proj = nn.Linear(5, head.input_size)
    first = next(iter(head.param_specs()))
    with pytest.raises(ValueError, match="unknown name"):
        head.init_bias_(proj, nonsense=1.0)
    with pytest.raises(ValueError, match="out_features"):
        head.init_bias_(nn.Linear(5, head.input_size + 1), **{first: 0.0})
    with pytest.raises(ValueError, match="LazyLinear"):
        head.init_bias_(nn.LazyLinear(head.input_size), **{first: 0.0})
    with pytest.raises(ValueError, match="must be a scalar"):
        head.init_bias_(proj, **{first: torch.zeros(11, 13)})
    for name, spec in head.param_specs().items():
        if spec.source != "raw":
            with pytest.raises(ValueError, match="does not come from proj"):
                head.init_bias_(proj, **{name: torch.ones(spec.shape)})
        elif spec.constraint.startswith("pos"):
            with pytest.raises(ValueError, match="min_positive"):
                head.init_bias_(proj, **{name: torch.zeros(spec.shape)})


def test_init_bias_keeps_other_slices(case: Case) -> None:
    if case.last_layer:
        pytest.skip("no raw layout")
    head = case.make()
    proj = nn.Linear(5, head.input_size)
    before = proj.bias.detach().clone()
    key, value = next(iter(_init_values(head).items()))  # a valid value of the first one
    head.init_bias_(proj, **{key: value})
    _, spec, offset, size = head._layout[0]
    changed = torch.zeros(head.input_size, dtype=torch.bool)
    changed[offset : offset + size] = True
    assert torch.equal(proj.bias.detach()[~changed], before[~changed])


# ---------------------------------------------------------------- compile and serving


def test_compile_fullgraph(case: Case) -> None:
    head = case.make()
    p = random_params(head, batch=(4,), dtype=torch.float32)
    y = head.safe_value(p)
    torch._dynamo.reset()  # each case recompiles the same code; stay under the cache limit
    compiled = torch.compile(head.nll, fullgraph=True, backend="eager")
    _close(compiled(p, y), head.nll(p, y), rtol=1e-6)


def _served_tails(head: kleros.layers.DistributionHead) -> dict[str, tuple[float, ...]]:
    """The tail means a round trip serves: every head with them whose mean exists.

    Without a mean, a positive head still serves its lower tail (the Lévy head).
    """
    if not head.has_cvar or head._serve_tail_error is not None:
        return {}
    if "mean" not in head.supported_summaries():
        positive = head._in_support(torch.tensor([-1.0, 1.0])).tolist() == [False, True]
        return {"lower_cvar": (0.05, 0.5)} if positive else {}
    return {"upper_cvar": (0.9, 0.99), "lower_cvar": (0.05,)}


def _expected_tails(
    head: kleros.layers.DistributionHead, p: dict[str, torch.Tensor], tails: dict
) -> dict[str, torch.Tensor]:
    out = {}
    for level in tails.get("upper_cvar", ()):
        out[f"upper_cvar{int(round(level * 100))}"] = head.upper_cvar(p, level)
    for level in tails.get("lower_cvar", ()):
        out[f"lower_cvar{int(round(level * 100))}"] = head.lower_cvar(p, level)
    return out


def _without_quantiles(case: Case) -> bool:
    """Heads whose round trips serve no quantile levels."""
    return case.nominal or case.directional or case.matrix or case.no_quantiles


def _round_trip_noise(case: Case, head: kleros.layers.DistributionHead, p: dict):
    """Noise for the round trips, or None for a head without transform_noise (Tweedie)."""
    if case.no_quantiles:
        return None
    return head.base_noise(p, (3,), generator=torch.Generator().manual_seed(0))


@pytest.mark.onnx
def test_onnx_round_trip(case: Case, tmp_path) -> None:
    import onnxruntime as ort

    torch.manual_seed(0)  # the weights of proj decide the raw values; keep them fixed
    # Log-space statistics stay realistic for the log-normal head: exp amplifies their errors.
    tl, ts = (1.0, 2.0) if case.log_target else (50.0, 20.0)
    # Few bisection steps keep the export fast; parity does not depend on their number.
    fast = {"bisection_steps": 6} if "bisection_steps" in _constructor_args(case) else {}
    head = case.make(**_stats(case, tl, ts), **fast)
    ts = ts if _has_roles(case) else 1.0
    proj = nn.Linear(4, head.input_size)
    model = nn.Sequential(proj, head)
    path = tmp_path / "head.onnx"
    summaries = head.supported_summaries()
    levels = () if _without_quantiles(case) else (0.05, 0.5, 0.95)
    tails = _served_tails(head)
    kleros.serving.export_onnx(
        model,
        torch.randn(8, 4),
        path,
        summaries=summaries,
        quantiles=levels,
        **tails,
        include_params=True,
        noise_input=not case.no_quantiles,
    )
    sess = ort.InferenceSession(str(path))
    # A different batch size, and raw outputs far from zero in both directions.
    x = torch.cat([torch.randn(11, 4), torch.full((2, 4), 40.0), torch.full((2, 4), -40.0)])
    with torch.no_grad():
        p = model(x)
        noise = _round_trip_noise(case, head, p)
    feeds = {"x": x.numpy()}
    if isinstance(noise, dict):
        feeds.update({f"noise.{k}": v.numpy() for k, v in noise.items()})
    elif noise is not None:
        feeds["noise"] = noise.numpy()
    names = [o.name for o in sess.get_outputs()]
    out = dict(zip(names, sess.run(None, feeds), strict=True))
    atol = 1e-5 * ts
    # Two stages: the graph's params against eager params, then everything else against
    # eager evaluated on the graph's own params. One float32 ulp of a param (sigmoid differs
    # by an ulp between torch and onnxruntime) can move a summary by more than the tolerance
    # near a boundary, e.g. the beta stddev through 1 - proportion.
    p_graph = {k: torch.from_numpy(out[f"params.{k}"]) for k in p}
    with torch.no_grad():
        expected = {f"params.{k}": v for k, v in p.items()}
        expected.update({s: getattr(head, s)(p_graph) for s in summaries})
        if levels:
            qs = head.quantiles(p_graph, levels)
            expected.update({f"p{int(q * 100)}": qs[..., i] for i, q in enumerate(levels)})
        expected.update(_expected_tails(head, p_graph, tails))
        if noise is not None:
            expected["sample"] = head.transform_noise(p_graph, noise)
    assert sorted(out) == sorted(expected)
    valid = (
        case.float32_valid({k: v.double().numpy() for k, v in p_graph.items()})
        if case.float32_valid is not None
        else None
    )
    for key, value in expected.items():
        # Integer quantiles and samples may differ by one where q sits on a jump of the cdf.
        integer = case.discrete and not key.startswith("params.") and key not in summaries
        tol = max(atol, 1.0) if integer else atol
        got, want = out[key], value.numpy()
        if valid is not None and not key.startswith("params."):  # documented float32 range
            mask = np.broadcast_to(
                valid.reshape(valid.shape + (1,) * (want.ndim - valid.ndim))
                if key != "sample"
                else valid,
                want.shape,
            )
            got, want = got[mask], want[mask]
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=tol, err_msg=key)


@pytest.mark.pt2
def test_pt2_round_trip(case: Case, tmp_path) -> None:
    torch.manual_seed(0)
    tl, ts = (1.0, 2.0) if case.log_target else (50.0, 20.0)
    fast = {"bisection_steps": 6} if "bisection_steps" in _constructor_args(case) else {}
    head = case.make(**_stats(case, tl, ts), **fast)
    ts = ts if _has_roles(case) else 1.0
    model = nn.Sequential(nn.Linear(4, head.input_size), head)
    path = tmp_path / "head.pt2"
    levels = () if _without_quantiles(case) else (0.05, 0.5, 0.95)
    summaries = head.supported_summaries()
    tails = _served_tails(head)
    kleros.serving.export_pt2(
        model,
        torch.randn(8, 4),
        path,
        summaries=summaries,
        quantiles=levels,
        **tails,
        include_params=True,
        noise_input=not case.no_quantiles,
    )
    program = kleros.serving.load_pt2(path)
    # A different batch size, and raw outputs far from zero in both directions.
    x = torch.cat([torch.randn(11, 4), torch.full((2, 4), 40.0), torch.full((2, 4), -40.0)])
    with torch.no_grad():
        p = model(x)
        noise = _round_trip_noise(case, head, p)
        expected = {s: getattr(head, s)(p) for s in summaries}
        if levels:
            qs = head.quantiles(p, levels)
            expected.update({f"p{int(q * 100)}": qs[..., i] for i, q in enumerate(levels)})
        expected.update(_expected_tails(head, p, tails))
        expected.update({f"params.{k}": v for k, v in p.items()})
        if noise is not None:
            expected["sample"] = head.transform_noise(p, noise)
    feeds = {"x": x}
    if isinstance(noise, dict):
        feeds.update({f"noise.{k}": v for k, v in noise.items()})
    elif noise is not None:
        feeds["noise"] = noise
    out = program(feeds)
    assert sorted(out) == sorted(expected)
    for key, value in expected.items():
        assert out[key].dtype == value.dtype, key
        torch.testing.assert_close(
            out[key], value, rtol=1e-4, atol=1e-5 * max(1.0, ts), equal_nan=True, msg=key
        )
