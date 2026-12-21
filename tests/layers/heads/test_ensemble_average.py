"""EnsembleAverageDistribution (design 0018): the average of the members against references."""

import math
import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

import kleros

L = kleros.layers
K = 3  # members

MEMBERS = {
    "normal": lambda: L.IndependentNormal(event_shape=2),
    "laplace": lambda: L.IndependentLaplace(event_shape=2),
    "logistic": lambda: L.IndependentLogistic(),
    "lognormal": lambda: L.IndependentLogNormal(event_shape=2),
    "student_t": lambda: L.IndependentStudentT(df=4.0, event_shape=2),
    "mixture_normal": lambda: L.IndependentMixtureNormal(num_components=2, event_shape=2),
    "mixture_laplace": lambda: L.IndependentMixtureLaplace(num_components=2),
    "mixture_logistic": lambda: L.IndependentMixtureLogistic(num_components=2),
    "mixture_student_t": lambda: L.IndependentMixtureStudentT(df=5.0, num_components=2),
    "mixture_lognormal": lambda: L.IndependentMixtureLogNormal(num_components=2),
    "mixture_mvn_diag": lambda: L.MixtureMultivariateNormalDiag(num_components=2, event_shape=3),
    "mvn_tril": lambda: L.MultivariateNormalTriL(event_shape=3),
    "mvn_lowrank": lambda: L.MultivariateNormalLowRank(event_shape=3, rank=1),
    "mvt_tril": lambda: L.MultivariateStudentTTriL(event_shape=3, df=5.0),
    "mvt_lowrank": lambda: L.MultivariateStudentTLowRank(event_shape=3, df=5.0, rank=2),
    "categorical": lambda: L.IndependentCategorical(num_categories=4, event_shape=2),
    "ordinal": lambda: L.IndependentOrdinalLogistic(num_categories=4, event_shape=2),
    "bernoulli": lambda: L.IndependentBernoulli(event_shape=2),
    "histogram": lambda: L.IndependentHistogram(bounds=(-3.0, 3.0), num_bins=8, event_shape=2),
}
NOMINAL = {"categorical"}
DISCRETE = {"ordinal", "bernoulli"}
ORDERED = sorted(set(MEMBERS) - NOMINAL)


def _make(name: str, k: int = K) -> kleros.layers.EnsembleAverageDistribution:
    head = L.EnsembleAverageDistribution(member=MEMBERS[name](), ensemble_size=k)
    return head.double().eval()


def _params(head, batch: int = 5, seed: int = 0, spread: float = 1.0):
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(batch, head.ensemble_size, head.input_size, generator=g, dtype=torch.float64)
    with torch.no_grad():
        return head(raw * spread)


def _k_dim(t: torch.Tensor, trailing: int) -> int:
    return t.ndim - trailing - 1


# ---------------------------------------------------------------- construction and shapes


def test_layout_and_state_are_the_members() -> None:
    member = L.IndependentNormal(event_shape=2)
    head = L.EnsembleAverageDistribution(member=member, ensemble_size=4)
    assert head.input_size == member.input_size
    assert head.event_shape == (2,)
    assert head.member is member
    assert set(head.state_dict()) == {
        "member.target_loc",
        "member.target_scale",
        "member.calibration_scale",
    }
    assert "ensemble_size=4" in repr(head) and "IndependentNormal" in repr(head)
    p = head(torch.zeros(3, 4, head.input_size))
    assert p["loc"].shape == (3, 4, 2)
    assert head.mean(p).shape == (3, 2)
    assert head.quantiles(p, (0.1, 0.9)).shape == (3, 2, 2)
    assert head.sample(p, (7,)).shape == (7, 3, 2)


@pytest.mark.parametrize("bad", [0, -1, 2.0, True, "4"])
def test_invalid_ensemble_size(bad) -> None:
    with pytest.raises(ValueError, match="needs an int ensemble_size >= 1"):
        L.EnsembleAverageDistribution(member=L.IndependentNormal(), ensemble_size=bad)


@pytest.mark.parametrize(
    "member",
    [
        L.IndependentGamma(),
        L.IndependentStudentTLearnedDf(),
        L.EnsembleAverageDistribution(member=L.IndependentNormal(), ensemble_size=2),
    ],
)
def test_unsupported_member(member) -> None:
    with pytest.raises(TypeError, match=rf"supports the members .*got {type(member).__name__}"):
        L.EnsembleAverageDistribution(member=member, ensemble_size=2)


def test_raw_needs_one_vector_per_member() -> None:
    head = L.EnsembleAverageDistribution(member=L.IndependentNormal(), ensemble_size=4)
    with pytest.raises(
        ValueError, match=r"\[B\.\.\., 4, 2\], one raw vector per member, got \[3, 2\]"
    ):
        head(torch.zeros(3, 2))
    with pytest.raises(ValueError, match=r"got \[3, 5, 2\]"):
        head(torch.zeros(3, 5, 2))


def test_params_need_the_member_dim() -> None:
    head = L.EnsembleAverageDistribution(member=L.IndependentNormal(), ensemble_size=4)
    p = L.IndependentNormal()(torch.zeros(3, 2))  # one member's params, [3]
    with pytest.raises(
        ValueError, match=r"member dim last .*\[B\.\.\., 4, \.\.\.\].*got the batch shape \[3\]"
    ):
        head.mean(p)


def test_y_has_one_target_per_row() -> None:
    head = L.EnsembleAverageDistribution(member=L.IndependentNormal(event_shape=2), ensemble_size=4)
    p = head(torch.zeros(3, 4, head.input_size))
    with pytest.raises(ValueError, match=r"expects y of shape .*\[3, 2\], got \[3, 4, 2\]"):
        head.cdf(p, torch.zeros(3, 4, 2))


def test_member_target() -> None:
    head = L.EnsembleAverageDistribution(member=L.IndependentNormal(event_shape=2), ensemble_size=4)
    y = torch.randn(6, 2)
    yk = head.member_target(y)
    assert yk.shape == (6, 4, 2)
    assert yk.data_ptr() == y.data_ptr()  # a view
    torch.testing.assert_close(yk, y[:, None].expand(-1, 4, -1))
    with pytest.raises(
        ValueError, match=r"member_target expects y of shape .*\[B\.\.\., 2\].*got \[6\]"
    ):
        head.member_target(torch.zeros(6))


def test_per_row_statistics_are_the_same_for_every_member() -> None:
    member = L.IndependentNormal()
    head = L.EnsembleAverageDistribution(member=member, ensemble_size=3)
    raw = torch.randn(4, 3, 2)
    loc = torch.arange(4.0)
    p = head(raw, target_loc=loc)
    torch.testing.assert_close(p["loc"], member(raw, target_loc=loc[:, None].expand(4, 3))["loc"])
    with pytest.raises(ValueError, match=r"expects target_loc of shape .*B\.\.\. = \[4\]"):
        head(raw, target_loc=torch.zeros(5))


# ---------------------------------------------------------------- formulas


@pytest.mark.parametrize("name", list(MEMBERS))
def test_log_prob_is_the_log_of_the_mean_density(name: str) -> None:
    head = _make(name)
    p = _params(head)
    y = head.sample(p, generator=torch.Generator().manual_seed(1))
    member = head.member
    lp = member.log_prob(p, head.member_target(y))
    density = torch.exp(lp).mean(_k_dim(lp, len(head.event_shape) - head.joint_ndims))
    torch.testing.assert_close(head.log_prob(p, y), torch.log(density), rtol=1e-6, atol=0)
    nll = head.nll(p, y)
    assert nll.shape == (5,)
    torch.testing.assert_close(nll, -torch.log(density).reshape(5, -1).sum(-1), rtol=1e-6, atol=0)


NO_TORCH = {"histogram", "mvt_tril", "mvt_lowrank"}  # no torch.distributions equivalent


@pytest.mark.parametrize("name", [n for n in MEMBERS if n not in NO_TORCH])
def test_to_torch_has_the_same_density(name: str) -> None:
    head = _make(name)
    p = _params(head)
    y = head.sample(p, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(head.to_torch(p).log_prob(y), -head.nll(p, y), rtol=1e-6, atol=0)


@pytest.mark.parametrize("name", ORDERED)
def test_cdf_is_the_mean_cdf(name: str) -> None:
    head = _make(name)
    p = _params(head)
    y = head.sample(p, generator=torch.Generator().manual_seed(1))
    c = head.member.cdf(p, head.member_target(y))
    torch.testing.assert_close(head.cdf(p, y), c.mean(_k_dim(c, len(head.event_shape))))


@pytest.mark.parametrize("name", ORDERED)
def test_cdf_below_is_the_mean_cdf_below(name: str) -> None:
    head = _make(name)
    p = _params(head)
    y = head.sample(p, generator=torch.Generator().manual_seed(1))
    c = head.member.cdf_below(p, head.member_target(y))
    torch.testing.assert_close(head.cdf_below(p, y), c.mean(_k_dim(c, len(head.event_shape))))
    if name in DISCRETE:  # the mass at y is the mixed probability of y
        mass = head.cdf(p, y) - head.cdf_below(p, y)
        torch.testing.assert_close(mass, torch.exp(head.log_prob(p, y)))
    else:
        torch.testing.assert_close(head.cdf_below(p, y), head.cdf(p, y))


@pytest.mark.parametrize("name", ORDERED)
def test_quantiles_invert_the_cdf(name: str) -> None:
    head = _make(name)
    p = _params(head, spread=2.0)
    levels = (1e-4, 0.05, 0.5, 0.95, 1 - 1e-4)
    q = head.quantiles(p, levels)
    target = torch.tensor(levels, dtype=torch.float64)
    at = torch.stack([head.cdf(p, q[..., i].contiguous()) for i in range(len(levels))], -1)
    if name in DISCRETE:
        below = torch.stack(
            [head.cdf(p, q[..., i].contiguous() - 1) for i in range(len(levels))], -1
        )
        assert (at >= target - 1e-12).all() and (below < target).all()
    else:
        tol = 0.0 if name == "histogram" else 1e-6
        assert float((at - target).abs().max()) <= max(tol, 1e-12)


@pytest.mark.parametrize("name", [n for n in MEMBERS if n not in NOMINAL | {"ordinal"}])
def test_moments_split_into_noise_and_disagreement(name: str) -> None:
    head = _make(name)
    p = _params(head)
    m, s = head.member.mean(p), head.member.stddev(p)
    kd = _k_dim(m, len(head.event_shape))
    mean = m.mean(kd)
    noise = (s**2).mean(kd)
    epistemic = ((m - mean.unsqueeze(kd)) ** 2).mean(kd)
    torch.testing.assert_close(head.mean(p), mean)
    torch.testing.assert_close(head.noise_stddev(p), noise.sqrt())
    torch.testing.assert_close(head.epistemic_stddev(p), epistemic.sqrt())
    torch.testing.assert_close(head.stddev(p) ** 2, noise + epistemic)


@pytest.mark.parametrize("name", ["normal", "mixture_normal", "mvn_tril", "bernoulli", "histogram"])
def test_samples_follow_the_average_distribution(name: str) -> None:
    head = _make(name)
    p = _params(head)
    n = 40_000
    z = head.sample(p, (n,), generator=torch.Generator().manual_seed(2))
    assert z.shape == (n, 5, *head.event_shape)
    sd = head.stddev(p)
    # The sample mean is within 5 standard errors of the mean.
    assert ((z.mean(0) - head.mean(p)).abs() <= 5 * sd / math.sqrt(n)).all()
    # The sample cdf at the median of the average distribution.
    if name != "bernoulli":
        med = head.quantile(p, 0.5)
        frac = (z <= med).double().mean(0)
        assert ((frac - 0.5).abs() <= 5 * 0.5 / math.sqrt(n)).all()


def test_one_member_per_element_or_per_vector() -> None:
    # Members far apart: every sampled element (vector) comes from one member.
    for name, joint in (("normal", False), ("mvn_tril", True)):
        head = _make(name)
        raw = torch.zeros(1, K, head.input_size, dtype=torch.float64)
        p = head(raw)
        p = {
            **p,
            "loc": p["loc"]
            + torch.tensor([-100.0, 0.0, 100.0], dtype=torch.float64)[None, :, None],
        }
        z = head.sample(p, (4000,), generator=torch.Generator().manual_seed(0))
        which = torch.round(z / 100)  # -1, 0 or 1
        if joint:
            assert (which == which[..., :1]).all()
        else:  # elements choose their member independently
            assert (which[..., 0] != which[..., 1]).any()
        counts = torch.stack([(which == c).double().mean() for c in (-1, 0, 1)])
        assert ((counts - 1 / 3).abs() < 0.03).all()


@pytest.mark.parametrize("name", ["normal", "mixture_normal", "histogram", "bernoulli"])
def test_crps_against_the_integral(name: str) -> None:
    head = _make(name)
    p = {k: v[:2] for k, v in _params(head).items()}
    y = head.sample(p, generator=torch.Generator().manual_seed(1))
    if name == "bernoulli":
        ref = (y - head.mean(p)) ** 2
        torch.testing.assert_close(head.crps(p, y), ref, rtol=1e-12, atol=0)
        return
    # CRPS = int_0^inf F(y - s)^2 + (1 - F(y + s))^2 ds: smooth integrands on a fine grid.
    step = torch.linspace(0, 40, 200_001, dtype=torch.float64)
    shift = step.reshape(-1, *[1] * y.ndim)
    pp = {k: v.expand(step.numel(), *v.shape) for k, v in p.items()}
    left = head.cdf(pp, (y - shift).contiguous()) ** 2
    right = (1 - head.cdf(pp, (y + shift).contiguous())) ** 2
    ref = torch.trapezoid(left + right, step, dim=0)
    torch.testing.assert_close(head.crps(p, y), ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name", ["categorical", "ordinal", "bernoulli", "histogram"])
def test_kl_of_the_averaged_probabilities(name: str) -> None:
    head = _make(name)
    p, q = _params(head, seed=0), _params(head, seed=1)
    if name == "bernoulli":
        pp = torch.sigmoid(p["logits"]).mean(1)
        qq = torch.sigmoid(q["logits"]).mean(1)
        ref = pp * torch.log(pp / qq) + (1 - pp) * torch.log((1 - pp) / (1 - qq))
    else:
        if name == "ordinal":
            pp = head.member.probs(p).mean(1)
            qq = head.member.probs(q).mean(1)
        else:
            pp = torch.softmax(p["logits"], -1).mean(1)
            qq = torch.softmax(q["logits"], -1).mean(1)
        ref = (pp * torch.log(pp / qq)).sum(-1)
    torch.testing.assert_close(head.kl_divergence(p, q), ref)


@pytest.mark.parametrize("name", ["categorical", "ordinal"])
def test_probs_and_mode(name: str) -> None:
    head = _make(name)
    p = _params(head)
    probs = (head.member.probs(p) if name == "ordinal" else torch.softmax(p["logits"], -1)).mean(1)
    torch.testing.assert_close(head.probs(p), probs)
    torch.testing.assert_close(head.mode(p), probs.argmax(-1))


def test_nominal_classes_have_no_cdf_or_quantiles() -> None:
    head = _make("categorical")
    p = _params(head)
    with pytest.raises(NotImplementedError, match="class labels have no order"):
        head.cdf(p, torch.zeros(5, 2, dtype=torch.float64))
    with pytest.raises(NotImplementedError, match="class labels have no order"):
        head.cdf_below(p, torch.zeros(5, 2, dtype=torch.float64))
    with pytest.raises(NotImplementedError, match="class labels have no order"):
        head.quantiles(p, (0.5,))
    with pytest.raises(ValueError, match="does not support the summary 'noise_stddev'"):
        head.noise_stddev(p)


@pytest.mark.parametrize(
    ("name", "kl", "crps"),
    [
        ("normal", False, True),
        ("mixture_normal", False, True),
        ("laplace", False, False),
        ("mvn_tril", False, False),
        ("histogram", True, True),
        ("categorical", True, False),
        ("ordinal", True, False),
        ("bernoulli", True, True),
    ],
)
def test_closed_forms(name: str, kl: bool, crps: bool) -> None:
    head = _make(name)
    assert head.has_kl is kl and head.has_crps is crps
    assert not head.has_rsample


def test_summaries_follow_the_member() -> None:
    head = L.EnsembleAverageDistribution(member=L.IndependentStudentT(df=1.5), ensemble_size=2)
    assert head.supported_summaries() == ("mean",)
    head = _make("mvn_tril")
    assert head.default_summaries() == ("mean", "stddev")
    assert _make("categorical").default_summaries() == ("probs",)


@pytest.mark.parametrize(
    "member",
    [
        lambda: L.IndependentStudentT(df=2.0, event_shape=2),
        lambda: L.IndependentMixtureStudentT(df=1.5, num_components=2),
        lambda: L.MultivariateStudentTTriL(event_shape=3, df=1.5),
    ],
)
def test_mean_without_a_stddev(member) -> None:
    # The mean is served for 1 < df <= 2, where the members have no stddev: it used to
    # compute their stddev anyway and raise.
    head = L.EnsembleAverageDistribution(member=member(), ensemble_size=K)
    assert head.default_summaries() == ("mean",)
    p = head(torch.randn(5, K, head.member.input_size, dtype=torch.float64))
    expected = head.member.mean(p).mean(-1 - len(head.event_shape))
    torch.testing.assert_close(head.mean(p), expected, rtol=1e-12, atol=0)


TAILED = sorted(set(MEMBERS) - NOMINAL - {"ordinal"})


@pytest.mark.parametrize("name", TAILED)
def test_expected_excess_is_the_mean_member_excess(name: str) -> None:
    # E[(Y - k)+] is linear in the distribution: the mean of the members' excesses.
    head = _make(name)
    assert head.has_cvar
    p = _params(head, spread=2.0)
    for level in (0.05, 0.5, 0.95):
        k = head.quantile(p, level) + (0.25 if name in DISCRETE else 0.0)
        target = head.member_target(k)
        for got, member in (
            (head.expected_excess(p, k), head.member.expected_excess(p, target)),
            (head._expected_deficit(p, k), head.member._expected_deficit(p, target)),
        ):
            ref = member.mean(_k_dim(member, len(head.event_shape)))
            torch.testing.assert_close(got, ref, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name", TAILED)
def test_cvar_of_the_average(name: str) -> None:
    head = _make(name)
    p = _params(head, spread=2.0)
    mean = head.mean(p)
    for level in (0.01, 0.3, 0.9, 0.999):
        q = head.quantile(p, level)
        upper, lower = head.upper_cvar(p, level), head.lower_cvar(p, level)
        assert torch.all(lower <= q + 1e-9) and torch.all(q <= upper + 1e-9)
        # Rockafellar-Uryasev at the quantile, and the mean as the mixture of the tails.
        excess = head.expected_excess(p, q)
        torch.testing.assert_close(upper, q + excess / (1 - level), rtol=1e-9, atol=1e-10)
        torch.testing.assert_close(level * lower + (1 - level) * upper, mean, rtol=1e-9, atol=1e-10)


def test_labels_and_infinite_means_have_no_cvar() -> None:
    for name in ("categorical", "ordinal"):
        head = _make(name)
        assert not head.has_cvar
        with pytest.raises(NotImplementedError, match="has no upper_cvar"):
            head.upper_cvar(_params(head), 0.9)
    head = L.EnsembleAverageDistribution(member=L.IndependentStudentT(df=1.0), ensemble_size=2)
    p = head(torch.randn(4, 2, head.input_size))
    for call in (
        lambda: head.expected_excess(p, torch.zeros(4)),
        lambda: head.upper_cvar(p, 0.9),
        lambda: head.lower_cvar(p, 0.1),
    ):
        with pytest.raises(ValueError, match="has no mean for df <= 1"):
            call()


# ---------------------------------------------------------------- training goes through the member


def test_every_loss_refuses_the_head() -> None:
    head = L.EnsembleAverageDistribution(member=L.IndependentNormal(), ensemble_size=2)
    message = (
        r"EnsembleAverageDistribution is for evaluation and serving: .*NLLLoss\(head\.member\)"
    )
    with pytest.raises(TypeError, match=message):
        kleros.losses.NLLLoss(head)
    with pytest.raises(TypeError, match=message):
        kleros.losses.CRPSLoss(head)
    model = nn.Sequential(L.BayesianLinear(in_features=2, out_features=2), head)
    with pytest.raises(TypeError, match=message):
        kleros.losses.ELBOLoss(head, model, num_train=10)


def test_the_member_loss_is_the_mean_member_loss() -> None:
    member = L.IndependentNormal(event_shape=2)
    head = L.EnsembleAverageDistribution(member=member, ensemble_size=4)
    p = head(torch.randn(6, 4, head.input_size))
    y = torch.randn(6, 2)
    loss = kleros.losses.NLLLoss(head.member)(p, head.member_target(y))
    nll = member.nll(p, head.member_target(y))  # [6, 4]
    torch.testing.assert_close(loss, nll.mean())
    # Jensen: the mean member loss is never below the NLL of the average distribution.
    with torch.no_grad():
        assert float(nll.mean()) >= float(head.nll(p, y).mean())


def test_log_prob_warns_in_training_with_gradients() -> None:
    head = L.EnsembleAverageDistribution(member=L.IndependentNormal(), ensemble_size=2)
    p = head(torch.randn(3, 2, 2, requires_grad=True))
    y = torch.zeros(3)
    with pytest.warns(
        UserWarning, match=r"density of the average distribution.*NLLLoss\(head\.member\)"
    ):
        head.nll(p, y)
    with pytest.warns(UserWarning, match="density of the average distribution"):
        head.log_prob(p, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with torch.no_grad():
            head.nll(p, y)
        head.nll({k: v.detach() for k, v in p.items()}, y)  # params without gradients
        head.eval()
        head.log_prob(p, y)


# ---------------------------------------------------------------- the member's state


def test_estimate_target_stats_and_init_bias_go_to_the_member() -> None:
    member = L.IndependentNormal(event_shape=2)
    head = L.EnsembleAverageDistribution(member=member, ensemble_size=3)
    y = torch.randn(100, 2) * 5 + 10
    assert head.estimate_target_stats_(y) is head
    torch.testing.assert_close(member.target_loc, y.double().mean(0).float())
    proj = L.LinearEnsemble(in_features=4, out_features=head.input_size, ensemble_size=3)
    head.init_bias_(proj, zero_weight=True, loc=[1.0, 2.0], scale=0.5)
    p = head(proj(torch.randn(5, 3, 4)))
    torch.testing.assert_close(head.mean(p), torch.tensor([1.0, 2.0]).expand(5, 2))
    torch.testing.assert_close(head.epistemic_stddev(p), torch.zeros(5, 2))
    torch.testing.assert_close(head.stddev(p), torch.full((5, 2), 0.5))


def test_select_members_updates_the_head() -> None:
    member = L.IndependentMixtureNormal(num_components=2)
    head = L.EnsembleAverageDistribution(member=member, ensemble_size=6)
    backbone = L.TabMBackbone(in_features=3, ensemble_size=6, hidden_size=8)
    proj = L.LinearEnsemble(in_features=8, out_features=head.input_size, ensemble_size=6)
    model = nn.Sequential(backbone, proj, head).eval()
    x = torch.randn(4, 3)
    with torch.no_grad():
        full = model(x)
    L.select_members_(model, [5, 0])
    assert head.ensemble_size == 2
    with torch.no_grad():
        p = model(x)
        torch.testing.assert_close(p["loc"], full["loc"][:, [5, 0]])
        assert head.quantiles(p, (0.1, 0.9)).shape == (4, 2)
    other = L.EnsembleAverageDistribution(member=L.IndependentNormal(), ensemble_size=3)
    with pytest.raises(ValueError, match=r"EnsembleAverageDistribution\(ensemble_size=3\)"):
        L.select_members_(nn.Sequential(backbone, other), [0])


# ---------------------------------------------------------------- serving


def _model(name: str):
    torch.manual_seed(0)
    member = MEMBERS[name]()
    ts = 1.0
    if member._has_buffers:  # statistics far from 0 and 1
        tl, ts = (1.0, 2.0) if name == "lognormal" else (50.0, 20.0)
        member.target_loc.fill_(tl)
        member.target_scale.fill_(ts)
    if hasattr(member, "bisection_steps"):
        member.bisection_steps = 6
    head = L.EnsembleAverageDistribution(member=member, ensemble_size=K)
    backbone = L.TabMBackbone(in_features=4, ensemble_size=K, hidden_size=8)
    proj = L.LinearEnsemble(in_features=8, out_features=head.input_size, ensemble_size=K)
    return nn.Sequential(backbone, proj, head).eval(), head, ts


SERVED = ["normal", "mixture_normal", "mvt_lowrank", "ordinal", "histogram", "categorical"]


@pytest.mark.onnx
@pytest.mark.parametrize("name", SERVED)
def test_onnx_round_trip(name: str, tmp_path) -> None:
    import onnxruntime as ort

    model, head, ts = _model(name)
    path = tmp_path / "m.onnx"
    summaries = head.supported_summaries()
    levels = () if name in NOMINAL else (0.05, 0.5, 0.95)
    tails = (0.9,) if head.has_cvar else ()
    kleros.serving.export_onnx(
        model,
        torch.randn(8, 4),
        path,
        summaries=summaries,
        quantiles=levels,
        upper_cvar=tails,
        lower_cvar=tails,
        include_params=True,
        noise_input=True,
    )
    sess = ort.InferenceSession(str(path))
    x = torch.cat([torch.randn(11, 4), torch.full((2, 4), 40.0), torch.full((2, 4), -40.0)])
    with torch.no_grad():
        p = model(x)
        noise = head.base_noise(p, (3,), generator=torch.Generator().manual_seed(0))
    feeds = {"x": x.numpy(), **{f"noise.{k}": v.numpy() for k, v in noise.items()}}
    names = [o.name for o in sess.get_outputs()]
    out = dict(zip(names, sess.run(None, feeds), strict=True))
    p_graph = {k: torch.from_numpy(out[f"params.{k}"]) for k in p}
    with torch.no_grad():
        expected = {f"params.{k}": v for k, v in p.items()}
        expected.update({s: getattr(head, s)(p_graph) for s in summaries})
        if levels:
            qs = head.quantiles(p_graph, levels)
            expected.update({f"p{int(q * 100)}": qs[..., i] for i, q in enumerate(levels)})
        if tails:
            expected["upper_cvar90"] = head.upper_cvar(p_graph, 0.9)
            expected["lower_cvar90"] = head.lower_cvar(p_graph, 0.9)
        expected["sample"] = head.transform_noise(p_graph, noise)
    assert sorted(out) == sorted(expected)
    for key, value in expected.items():
        integer = name in DISCRETE | NOMINAL and not key.startswith("params.") and key != "probs"
        tol = 1.0 if integer else 1e-5 * ts
        np.testing.assert_allclose(out[key], value.numpy(), rtol=1e-4, atol=tol, err_msg=key)


@pytest.mark.pt2
def test_pt2_round_trip(tmp_path) -> None:
    model, head, ts = _model("mvn_tril")
    path = tmp_path / "m.pt2"
    kleros.serving.export_pt2(
        model, torch.randn(8, 4), path, summaries=head.supported_summaries(), noise_input=True
    )
    program = kleros.serving.load_pt2(path)
    x = torch.randn(11, 4)
    with torch.no_grad():
        p = model(x)
        noise = head.base_noise(p, (3,), generator=torch.Generator().manual_seed(0))
        out = program({"x": x, **{f"noise.{k}": v for k, v in noise.items()}})
        for s in head.supported_summaries():
            torch.testing.assert_close(out[s], getattr(head, s)(p), rtol=1e-4, atol=1e-5 * ts)
        torch.testing.assert_close(
            out["sample"], head.transform_noise(p, noise), rtol=1e-4, atol=1e-5 * ts
        )
