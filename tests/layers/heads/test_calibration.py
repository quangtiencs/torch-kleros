"""Calibration after training: fit_calibration_ with sigma, Platt and vector scaling (design 0034).

Temperature scaling has its own tests in ``test_temperature.py``.
"""

import copy
import math

import numpy as np
import pytest
import torch
from cases import CASES, IDS, Case
from scipy import optimize, special

import kleros

L = kleros.layers
SIGMA = [c for c in CASES if c.cls(**c.kwargs).calibration_methods == ("sigma",)]
SIGMA_IDS = [i for c, i in zip(CASES, IDS, strict=True) if c in SIGMA]


def _raw(head: kleros.layers.DistributionHead, n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return 0.5 * torch.randn(n, head.input_size, generator=g, dtype=torch.float64)


def _scaled_sample(
    head: kleros.layers.DistributionHead, raw: torch.Tensor, factor: float, seed: int = 1
) -> torch.Tensor:
    """Targets drawn from the head with every scale-role parameter times ``factor``."""
    wide = copy.deepcopy(head)
    wide.calibration_scale.fill_(factor)
    with torch.no_grad():
        return wide.sample(wide(raw), generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------- which heads


def test_calibration_methods_follow_the_roles() -> None:
    """Every head with a location and a scale role has sigma; the classifiers their maps."""
    for case in CASES:
        head = case.cls(**case.kwargs)
        roles = {spec.role for spec in head.param_specs().values()}
        if isinstance(head, L.IndependentBernoulli):
            assert head.calibration_methods == ("temperature", "platt")
        elif isinstance(head, L.IndependentCategorical):
            assert head.calibration_methods == ("temperature", "vector")
        elif {"location", "scale"} <= roles:
            assert head.calibration_methods == ("sigma",)
            assert "calibration_scale" in dict(head.named_buffers())
        else:
            assert head.calibration_methods == ()
            assert "calibration_scale" not in dict(head.named_buffers())


def test_a_head_without_a_map_raises() -> None:
    head = L.IndependentGamma()
    raw = torch.zeros(4, head.input_size)
    with pytest.raises(NotImplementedError, match="IndependentGamma has no calibration map"):
        head.fit_calibration_(raw, torch.ones(4))


# ---------------------------------------------------------------- sigma


@pytest.mark.parametrize("case", SIGMA, ids=SIGMA_IDS)
def test_sigma_recovers_the_factor_of_the_data(case: Case) -> None:
    head = case.cls(**case.kwargs).double()
    raw = _raw(head, 3000)
    y = _scaled_sample(head, raw, 2.0)
    head.fit_calibration_(raw, y)
    s = head.calibration_scale
    assert s.shape == head.event_shape
    np.testing.assert_allclose(s.numpy(), 2.0, rtol=0.15)
    if head.joint_ndims:  # one factor per vector
        assert bool((s == s.reshape(-1)[0]).all())


@pytest.mark.parametrize("case", SIGMA, ids=SIGMA_IDS)
def test_sigma_scales_the_scale_roles_only(case: Case) -> None:
    head = case.cls(**case.kwargs).double()
    raw = _raw(head, 5)
    with torch.no_grad():
        before = head(raw)
        head.calibration_scale.fill_(3.0)
        after = head(raw)
    for name, spec in head.param_specs().items():
        factor = 3.0 if spec.role == "scale" else 1.0
        torch.testing.assert_close(
            after[name], factor * before[name], rtol=1e-12, atol=0, equal_nan=True
        )


@pytest.mark.parametrize("case", SIGMA, ids=SIGMA_IDS)
def test_init_bias_inverts_the_sigma_factor(case: Case) -> None:
    head = case.cls(**case.kwargs)
    if isinstance(head, kleros.layers.last_layer._base._LastLayerHead):
        pytest.skip("a last-layer head owns its last layer: no proj to initialise")
    proj = torch.nn.Linear(3, head.input_size)
    torch.nn.init.zeros_(proj.weight)
    head.calibration_scale.fill_(3.0)
    scale, spec = next((n, s) for n, s in head.param_specs().items() if s.role == "scale")
    value = torch.full(spec.shape, 0.5)
    if spec.constraint == "lower_cholesky":
        value = 0.5 * torch.eye(spec.shape[-1]).expand(spec.shape)
    head.init_bias_(proj, **{scale: value})
    with torch.no_grad():
        got = head(proj(torch.zeros(1, 3)))[scale][0]
    torch.testing.assert_close(got, value, rtol=1e-5, atol=1e-6)


def test_sigma_is_the_maximum_likelihood_of_the_normal() -> None:
    head = L.IndependentNormal(event_shape=2, target_loc=1.0, target_scale=3.0).double()
    raw = _raw(head, 2000)
    y = _scaled_sample(head, raw, 0.6)
    y[:100, 0] = math.nan
    head.calibration_scale.fill_(5.0)  # the fit does not depend on the current factor
    head.fit_calibration_(raw, y)
    p = L.IndependentNormal(event_shape=2, target_loc=1.0, target_scale=3.0).double()(raw)
    z = ((y - p["loc"]) / p["scale"]).numpy()
    ref = np.sqrt(np.nanmean(z**2, 0))
    # Golden-section search on a flat minimum stops near sqrt(eps) of the factor.
    np.testing.assert_allclose(head.calibration_scale.numpy(), ref, rtol=5e-8)


def test_sigma_finds_the_minimum_of_a_mixture() -> None:
    head = L.IndependentMixtureNormal(num_components=3).double()
    raw = _raw(head, 2000)
    y = _scaled_sample(head, raw, 1.7)
    with torch.no_grad():
        p = head(raw)

    def nll(log_s: float) -> float:
        q = {**p, "scale": p["scale"] * math.exp(log_s)}
        return float(-head.log_prob(q, y).mean())

    ref = optimize.minimize_scalar(nll, bounds=(-2, 2), method="bounded", options={"xatol": 1e-12})
    head.fit_calibration_(raw, y)
    assert float(head.calibration_scale) == pytest.approx(math.exp(ref.x), rel=1e-6)


def test_sigma_takes_the_keywords_of_forward() -> None:
    """Per-row statistics and known values reach the fit as they reach forward."""
    head = L.IndependentNormal().double()
    raw = _raw(head, 3000)
    row_scale = torch.rand(3000, dtype=torch.float64) + 0.5
    with torch.no_grad():
        p = head(raw, target_scale=row_scale)
    y = p["loc"] + 2.0 * p["scale"] * torch.randn(3000, dtype=torch.float64)
    head.fit_calibration_(raw, y, target_scale=row_scale)
    assert float(head.calibration_scale) == pytest.approx(2.0, rel=0.05)
    censored = L.IndependentRightCensoredLogNormal().double()
    uncensored = torch.ones(3000, dtype=torch.float64)
    with torch.no_grad():
        p = censored(raw, uncensored=uncensored)
    y = torch.exp(p["loc"] + 2.0 * p["scale"] * torch.randn(3000, dtype=torch.float64))
    censored.fit_calibration_(raw, y, uncensored=uncensored)
    assert float(censored.calibration_scale) == pytest.approx(2.0, rel=0.05)
    with pytest.raises(TypeError, match="unexpected keywords"):
        head.fit_calibration_(raw, y, uncensored=uncensored)


def test_sigma_with_a_mask_of_a_joint_head() -> None:
    head = L.MultivariateNormalTriL(event_shape=3).double()
    raw = _raw(head, 3000)
    y = _scaled_sample(head, raw, 0.5)
    mask = torch.rand(y.shape, generator=torch.Generator().manual_seed(2)) < 0.8
    head.fit_calibration_(raw, y, mask)
    np.testing.assert_allclose(head.calibration_scale.numpy(), 0.5, rtol=0.05)


def test_sigma_errors() -> None:
    head = L.IndependentNormal(event_shape=2).double()
    raw = _raw(head, 200)
    y = _scaled_sample(head, raw, 1.0)
    with pytest.raises(ValueError, match=r"takes method in \('sigma',\)"):
        head.fit_calibration_(raw, y, method="temperature")
    with pytest.raises(ValueError, match="an element without an observed target"):
        head.fit_calibration_(raw, y, torch.tensor([True, False]).expand(200, 2))
    with pytest.raises(ValueError, match=r"at an end of \[1e-3, 1e3\]"):
        head.fit_calibration_(raw, 1e6 * y)
    assert torch.equal(head.calibration_scale, torch.ones(2, dtype=torch.float64))


# ---------------------------------------------------------------- Platt and vector


def test_platt_is_the_logistic_regression_on_the_logits() -> None:
    head = L.IndependentBernoulli(event_shape=2, link="probit", temperature=3.0)
    g = torch.Generator().manual_seed(0)
    raw = 2 * torch.randn(4000, 2, generator=g, dtype=torch.float64)
    logits = head._untempered_logits(raw)
    y = torch.rand(4000, 2, generator=g, dtype=torch.float64) < torch.sigmoid(0.5 * logits - 1)
    y = y.double()
    y[:300, 1] = math.nan
    head.fit_calibration_(raw, y, method="platt")
    assert float(head.temperature) == 1.0
    for e in range(2):
        keep = ~torch.isnan(y[:, e])
        ell, t = logits[keep, e].numpy(), y[keep, e].numpy()

        def nll(th: np.ndarray, ell: np.ndarray = ell, t: np.ndarray = t) -> float:
            z = th[0] * ell + th[1]
            return float(np.mean(np.logaddexp(0, z) - t * z))

        ref = optimize.minimize(nll, [1.0, 0.0], method="BFGS", options={"gtol": 1e-12}).x
        got = [float(head.logit_scale[e]), float(head.logit_bias[e])]
        np.testing.assert_allclose(got, ref, rtol=1e-6)
    p = head(raw.float())["logits"]
    expected = head.logit_scale * logits.float() + head.logit_bias
    torch.testing.assert_close(p, expected.float(), rtol=1e-5, atol=1e-6)


def test_vector_scaling_is_the_multinomial_regression_on_the_logits() -> None:
    k = 4
    head = L.IndependentCategorical(num_categories=k)
    g = torch.Generator().manual_seed(0)
    raw = 3 * torch.randn(5000, k, generator=g, dtype=torch.float64)
    a_true = torch.tensor([0.5, 0.8, 0.3, 1.0], dtype=torch.float64)
    b_true = torch.tensor([0.3, -0.2, 0.0, 0.5], dtype=torch.float64)
    y = torch.multinomial(torch.softmax(a_true * raw + b_true, -1), 1, generator=g)[:, 0]
    head.fit_calibration_(raw, y.double(), method="vector")
    ell, t = raw.numpy(), y.numpy()

    def nll(th: np.ndarray) -> float:
        z = th[:k] * ell + np.r_[th[k:], 0.0]
        return float(np.mean(special.logsumexp(z, 1) - z[np.arange(len(t)), t]))

    start = np.r_[np.ones(k), np.zeros(k - 1)]
    ref = optimize.minimize(nll, start, method="BFGS", options={"gtol": 1e-12}).x
    b = np.r_[ref[k:], 0.0]
    np.testing.assert_allclose(head.logit_scale.numpy(), ref[:k], rtol=1e-6)
    np.testing.assert_allclose(head.logit_bias.numpy(), b - b.mean(), atol=1e-6)


@pytest.mark.parametrize("method", ["platt", "vector", "temperature"])
def test_a_fit_resets_the_other_maps(method: str) -> None:
    head = (
        L.IndependentBernoulli(temperature=2.0)
        if method == "platt"
        else L.IndependentCategorical(num_categories=3, temperature=2.0)
    )
    g = torch.Generator().manual_seed(0)
    raw = 2 * torch.randn(3000, head.input_size, generator=g, dtype=torch.float64)
    if isinstance(head, L.IndependentBernoulli):
        y = torch.rand(3000, generator=g, dtype=torch.float64) < torch.sigmoid(raw[:, 0] / 2)
    else:
        y = torch.multinomial(torch.softmax(raw / 2, -1), 1, generator=g)[:, 0]
    y = y.double()
    head.logit_scale.fill_(7.0)
    head.logit_bias.fill_(-1.0)
    first = head.fit_calibration_(raw, y, method=method).state_dict()
    again = head.fit_calibration_(raw, y, method=method).state_dict()
    for key, value in first.items():
        torch.testing.assert_close(again[key], value, rtol=1e-6, atol=1e-7)
    if method == "temperature":
        assert bool((head.logit_scale == 1).all()) and bool((head.logit_bias == 0).all())
    else:
        assert float(head.temperature) == 1.0


@pytest.mark.parametrize("kind", ["bernoulli", "categorical"])
def test_init_bias_inverts_the_affine_map(kind: str) -> None:
    if kind == "bernoulli":
        head = L.IndependentBernoulli(event_shape=2, link="cloglog", temperature=1.5)
        probs = torch.tensor([0.2, 0.7])
    else:
        head = L.IndependentCategorical(num_categories=3, temperature=1.5)
        probs = torch.tensor([0.2, 0.5, 0.3])
    head.logit_scale.copy_(
        torch.linspace(0.5, 1.5, head.logit_scale.numel()).reshape_as(head.logit_scale)
    )
    head.logit_bias.copy_(
        torch.linspace(-0.4, 0.4, head.logit_bias.numel()).reshape_as(head.logit_bias)
    )
    proj = torch.nn.Linear(3, head.input_size)
    head.init_bias_(proj, probs=probs)
    logits = head(proj(torch.zeros(1, 3)))["logits"][0]
    got = torch.sigmoid(logits) if kind == "bernoulli" else torch.softmax(logits, -1)
    torch.testing.assert_close(got, probs, rtol=1e-5, atol=1e-6)


def test_affine_errors() -> None:
    bern = L.IndependentBernoulli(event_shape=2)
    raw = torch.randn(400, 2, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    y = (raw > 0).double()
    y[:, 1] = 0.0
    with pytest.raises(ValueError, match=r"all 0 or all 1, at flat indices \[1\]"):
        bern.fit_calibration_(raw, y, method="platt")
    noisy = (raw + torch.randn_like(raw) > 0).double()
    with pytest.raises(ValueError, match=r"scale a <= 0 at \[\(0,\), \(1,\)\]"):
        bern.fit_calibration_(raw, 1 - noisy, method="platt")
    with pytest.raises(ValueError, match="did not converge in 100 Newton steps"):
        bern.fit_calibration_(raw, (raw > 0.3).double(), method="platt")
    cat = L.IndependentCategorical(num_categories=3)
    raw = torch.randn(300, 3, dtype=torch.float64)
    with pytest.raises(ValueError, match=r"no observed target takes, at .* \[\(0, 2\)\]"):
        cat.fit_calibration_(raw, (raw[:, 1] > raw[:, 0]).double(), method="vector")
    with pytest.raises(ValueError, match=r"takes method in \('temperature', 'vector'\)"):
        cat.fit_calibration_(raw, raw.argmax(-1).double(), method="platt")
    with pytest.raises(TypeError, match="takes no target_loc"):
        cat.fit_calibration_(raw, raw.argmax(-1).double(), target_loc=torch.zeros(300))
    assert float(bern.temperature) == 1.0 and bool((bern.logit_scale == 1).all())


# ---------------------------------------------------------------- saved and served


# ---------------------------------------------------------------- device

ACCELERATORS = [
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")),
    pytest.param(
        "mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
    ),
]


def _classifier_data(
    method: str,
) -> tuple[kleros.layers.DistributionHead, torch.Tensor, torch.Tensor]:
    head: kleros.layers.DistributionHead
    g = torch.Generator().manual_seed(0)
    if method == "platt":
        head = L.IndependentBernoulli(event_shape=2)
        raw = 2 * torch.randn(3000, 2, generator=g)
        y = (torch.rand(3000, 2, generator=g) < torch.sigmoid(0.5 * raw - 1)).float()
    else:
        head = L.IndependentCategorical(num_categories=3)
        raw = 2 * torch.randn(3000, 3, generator=g)
        y = torch.multinomial(torch.softmax(raw / 2, -1), 1, generator=g)[:, 0].float()
    return head, raw, y


def _assert_fits_as_on_the_cpu(
    head: kleros.layers.DistributionHead,
    raw: torch.Tensor,
    y: torch.Tensor,
    method: str,
    device: str,
) -> None:
    """The fit on ``device`` writes exactly the buffers of the fit on the CPU, in place."""
    reference = copy.deepcopy(head).fit_calibration_(raw, y, method=method).state_dict()
    moved = head.to(device)
    assert moved.fit_calibration_(raw.to(device), y.to(device), method=method) is moved
    for key, value in moved.state_dict().items():
        assert value.device.type == device, key
        assert value.dtype == reference[key].dtype, key
        torch.testing.assert_close(value.cpu(), reference[key], rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("device", ACCELERATORS)
@pytest.mark.parametrize("case", SIGMA, ids=SIGMA_IDS)
def test_sigma_fits_on_the_cpu_for_a_head_on_an_accelerator(case: Case, device: str) -> None:
    """MPS has no float64: the fit runs on a CPU copy and writes back (design 0034, D9)."""
    head = case.cls(**case.kwargs)
    raw = _raw(head, 300)
    y = _scaled_sample(head.double(), raw, 2.0).float()
    _assert_fits_as_on_the_cpu(head.float(), raw.float(), y, "sigma", device)


@pytest.mark.parametrize("device", ACCELERATORS)
@pytest.mark.parametrize("method", ["temperature", "platt", "vector"])
def test_classifiers_fit_on_the_cpu_for_a_head_on_an_accelerator(method: str, device: str) -> None:
    head, raw, y = _classifier_data(method)
    _assert_fits_as_on_the_cpu(head, raw, y, method, device)


# ---------------------------------------------------------------- state_dict


def test_the_calibration_buffers_are_float32_whatever_the_default_dtype() -> None:
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        normal = L.IndependentNormal(event_shape=2)
        bernoulli = L.IndependentBernoulli()
    finally:
        torch.set_default_dtype(default)
    buffers = (normal.calibration_scale, bernoulli.logit_scale, bernoulli.logit_bias)
    assert all(b.dtype == torch.float32 for b in buffers)


def test_a_state_dict_without_the_calibration_buffers_loads_as_the_identity() -> None:
    normal = L.IndependentNormal(event_shape=2)
    old = {k: v for k, v in normal.state_dict().items() if k != "calibration_scale"}
    normal.calibration_scale.fill_(4.0)
    normal.load_state_dict(old)
    assert bool((normal.calibration_scale == 1).all())
    model = torch.nn.Sequential(torch.nn.Linear(2, 3), L.IndependentCategorical(num_categories=3))
    old = {k: v for k, v in model.state_dict().items() if "logit_" not in k}
    model[1].logit_bias.fill_(2.0)
    model.load_state_dict(old)
    assert bool((model[1].logit_bias == 0).all())


@pytest.mark.onnx
@pytest.mark.parametrize("method", ["sigma", "platt", "vector"])
def test_export_serves_the_calibration(method: str, tmp_path: object) -> None:
    pytest.importorskip("onnxruntime")
    import onnxruntime as ort

    head: kleros.layers.DistributionHead
    if method == "sigma":
        head = L.IndependentStudentT(event_shape=2, df=4.0)
        head.calibration_scale.copy_(torch.tensor([1.7, 0.4]))
        outputs = ("loc", "scale")
    else:
        head = (
            L.IndependentBernoulli(event_shape=2)
            if method == "platt"
            else L.IndependentCategorical(num_categories=3)
        )
        head.logit_scale.copy_(
            torch.linspace(0.5, 2.0, head.logit_scale.numel()).reshape_as(head.logit_scale)
        )
        head.logit_bias.copy_(
            torch.linspace(-1.0, 1.0, head.logit_bias.numel()).reshape_as(head.logit_bias)
        )
        outputs = ("logits",)
    model = torch.nn.Sequential(torch.nn.Linear(3, head.input_size), head).eval()
    path = f"{tmp_path}/model.onnx"
    kleros.serving.export_onnx(model, torch.randn(4, 3), path, include_params=True)
    x = 30 * torch.randn(7, 3)
    session = ort.InferenceSession(path)
    feed = {session.get_inputs()[0].name: x.numpy()}
    names = [o.name for o in session.get_outputs()]
    got = dict(zip(names, session.run(None, feed), strict=True))
    with torch.no_grad():
        want = model(x)
    for name in outputs:
        np.testing.assert_allclose(got[f"params.{name}"], want[name].numpy(), rtol=1e-4, atol=1e-5)
