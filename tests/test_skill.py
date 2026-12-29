"""The agent skill in skills/kleros stays runnable and in sync with the public API."""

import importlib
import inspect
import re
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import kleros

SKILL = Path(__file__).parents[1] / "skills" / "kleros"
FILES = sorted(SKILL.rglob("*.md"))
BLOCK = re.compile(r"^```python\n(.*?)^```", re.S | re.M)


def _blocks() -> list[tuple[str, int, str]]:
    out = []
    for path in FILES:
        for i, match in enumerate(BLOCK.finditer(path.read_text())):
            out.append((path.relative_to(SKILL).as_posix(), i, match.group(1)))
    return out


def _heads() -> set[str]:
    return {
        name
        for name in kleros.layers.__all__
        if isinstance(obj := getattr(kleros.layers, name), type)
        and issubclass(obj, kleros.layers.DistributionHead)
        and obj is not kleros.layers.DistributionHead
    }


def test_frontmatter_follows_the_agent_skills_format() -> None:
    text = (SKILL / "SKILL.md").read_text()
    match = re.match(r"---\n(.*?)\n---\n", text, re.S)
    assert match, "SKILL.md must start with YAML frontmatter"
    fields = dict(line.split(": ", 1) for line in match.group(1).splitlines())
    assert fields["name"] == SKILL.name
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", fields["name"]) and len(fields["name"]) <= 64
    assert 0 < len(fields["description"]) <= 1024 and "<" not in fields["description"]
    assert len(text.splitlines()) < 500, "keep SKILL.md short; move details to references/"


@pytest.mark.parametrize(
    ("path", "index", "code"),
    [pytest.param(*b, marks=pytest.mark.onnx) if "onnx" in b[2] else b for b in _blocks()],
    ids=[f"{p}#{i}" for p, i, _ in _blocks()],
)
def test_python_blocks_run(path: str, index: int, code: str) -> None:
    if "onnx" in code:
        pytest.importorskip("onnxruntime")
    exec(compile(code, f"{path}#{index}", "exec"), {"__name__": "__skill__"})


def test_catalog_lists_every_head_exactly_once() -> None:
    text = (SKILL / "references" / "choosing-a-head.md").read_text()
    catalog = text[text.index("## Catalog") :]
    rows = re.findall(r"^\| `(\w+)` \|", catalog, re.M)
    assert sorted(rows) == sorted(_heads())


def test_named_api_exists() -> None:
    text = "\n".join(p.read_text() for p in FILES)
    for path in sorted(set(re.findall(r"\bkleros(?:\.\w+)+", text))):
        parts = path.split(".")
        obj = importlib.import_module("kleros")
        for part in parts[1:]:
            assert hasattr(obj, part), f"{path} does not exist"
            obj = getattr(obj, part)
    # Classes for methods; instances for buffers such as target_loc and temperature and for
    # attributes set by a constructor, such as the levels of the spline quantile head.
    head_classes: list[object] = [getattr(kleros.layers, n) for n in _heads()]
    head_classes.append(kleros.layers.IndependentNormal())
    head_classes.append(kleros.layers.IndependentBernoulli())
    head_classes.append(kleros.layers.IndependentSplineQuantile())
    head_classes.append(_ensemble_average())
    for method in sorted(set(re.findall(r"(?<![\w/-])head\.(?!md\b)(\w+)", text))):
        assert any(hasattr(cls, method) for cls in head_classes), f"head.{method} does not exist"
    for name in sorted(
        set(
            re.findall(
                r"`((?:Independent|Multivariate|Mixture)\w+|Dirichlet|PowerSpherical|VonMisesFisher|Wishart|InverseWishart)`",
                text,
            )
        )
    ):
        assert name in _heads(), f"{name} is not a head"


def test_relative_links_resolve() -> None:
    for path in FILES:
        for target in re.findall(r"\]\(([^)#]+)\)", path.read_text()):
            if "://" not in target:
                assert (path.parent / target).exists(), f"{path.name} links to missing {target}"


# ---------------------------------------------------------------- the catalog matches the code

# Values for the required constructor arguments, to build one instance of every head.
_REQUIRED = {
    "df": 4.0,
    "num_components": 2,
    "num_categories": 3,
    "rank": 1,
    "event_shape": 3,
    "low": 0.0,
    "in_features": 8,
    "num_train": 100,
    "ensemble_size": 2,
    "power": 1.5,
}
_SUMMARIES = (
    "mean",
    "stddev",
    "probs",
    "mode",
    "circular_stddev",
    "noise_stddev",
    "epistemic_stddev",
    "feature_log_density",
    "ood_score",
    "entropy",
    "ood_rank",
)


def _catalog() -> dict[str, list[str]]:
    text = (SKILL / "references" / "choosing-a-head.md").read_text()
    catalog = text[text.index("## Catalog") :]
    rows = re.findall(r"^\| `(\w+)` \|(.*)\|$", catalog, re.M)
    return {name: [c.strip() for c in rest.split("|")] for name, rest in rows}


def _build(name: str) -> kleros.layers.DistributionHead:
    cls = getattr(kleros.layers, name)
    params = inspect.signature(cls.__init__).parameters
    kwargs = {k: v for k, v in _REQUIRED.items() if k in params}
    if "event_shape" in kwargs and params["event_shape"].default is not inspect.Parameter.empty:
        del kwargs["event_shape"]
    if "marginal" in params:  # a copula takes a marginal head
        kwargs["marginal"] = kleros.layers.IndependentGamma(event_shape=3)
    if "member" in params:  # the average of an ensemble takes the head of one member
        kwargs["member"] = kleros.layers.IndependentNormal(event_shape=3)
    if name == "IndependentMixtureDiscretizedLogistic":  # an integer range
        kwargs["low"], kwargs["high"] = 0, 10
    elif "high" in params:  # truncated and censored heads need low and/or high
        kwargs["low"] = 0.0
    elif "low" in kwargs:
        del kwargs["low"]
    if "bounds" in params:  # the histogram head needs a range
        kwargs["bounds"] = (0.0, 1.0)
    if name in ("Wishart", "InverseWishart"):
        kwargs["event_shape"] = (2, 2)
        kwargs["df"] = 7.0
    return cls(**kwargs)


@pytest.mark.parametrize("name", sorted(_heads()))
def test_catalog_row_matches_the_head(name: str) -> None:
    required, specs, standardisation, summaries, rsample, kl, crps, cvar = _catalog()[name]
    head = _build(name)
    cls = type(head)
    # Required arguments: every argument without a default is named, and nothing else is invented.
    named = set(re.findall(r"`(\w+)`", required))
    params = inspect.signature(cls.__init__).parameters
    must = {n for n, p in params.items() if n != "self" and p.default is inspect.Parameter.empty}
    assert must <= named <= set(params), (name, must, named)
    # Distribution parameters, in raw-layout order.
    assert re.findall(r"`(\w+)`", specs) == list(head.param_specs()), name
    # Standardisation kind.
    kind = "none" if not head._has_buffers else "scale-only" if head._scale_only else "affine"
    assert standardisation.split()[0].rstrip(",") == kind, (name, standardisation)
    # Supported and default summaries.
    listed = [s for s in re.findall(r"\b\w+\b", summaries) if s in _SUMMARIES]
    assert set(listed) == set(head.supported_summaries()), (name, summaries)
    if "both default" in summaries:  # "mean, stddev (both default)", then the others
        assert set(head.default_summaries()) == {"mean", "stddev"}, name
    elif "(default)" in summaries:
        assert head.default_summaries() == (summaries.split()[0],)
    elif summaries.endswith("; quantiles"):  # moments that may not exist: quantiles
        assert head.default_summaries() == (), name
    elif "mean" in head.supported_summaries():
        assert head.default_summaries() == ("mean",), name
    else:  # the Cauchy head: entropy only, quantiles by default
        assert head.default_summaries() == (), name
    assert rsample == ("yes" if head.has_rsample else "no"), name
    assert kl == ("yes" if head.has_kl else "no"), name
    assert crps.split()[0] == ("yes" if head.has_crps else "no"), name
    assert cvar.split()[0] == ("yes" if head.has_cvar else "no"), name


def test_every_head_has_a_row_in_the_target_table() -> None:
    text = (SKILL / "references" / "choosing-a-head.md").read_text()
    section = text[text.index("## By target") : text.index("## Catalog")]
    table = "\n".join(line for line in section.splitlines() if line.startswith("|"))
    assert set(re.findall(r"`(\w+)`", table)) >= _heads()


# ---------------------------------------------------------------- the errors are the real ones


def _export(model, inputs, tmp_path, **kwargs) -> None:
    pytest.importorskip("onnxscript")
    kleros.serving.export_onnx(model, inputs, tmp_path / "m.onnx", **kwargs)


def _no_export_extra(tmp_path) -> None:
    head = kleros.layers.IndependentNormal(event_shape=1)
    model = torch.nn.Sequential(torch.nn.Linear(4, head.input_size), head)
    # Hide only onnxscript. mock.patch.dict(sys.modules) would also drop on exit every module
    # imported inside (onnx, protobuf), and importing those C extensions again crashes the
    # process later, in another test of the same worker.
    missing = object()
    saved = sys.modules.get("onnxscript", missing)
    sys.modules["onnxscript"] = None  # type: ignore[assignment]
    try:
        kleros.serving.export_onnx(model, torch.randn(4, 4), tmp_path / "m.onnx")
    finally:
        if saved is missing:
            del sys.modules["onnxscript"]
        else:
            sys.modules["onnxscript"] = saved  # type: ignore[assignment]


def _normal(e=1) -> kleros.layers.DistributionHead:
    return kleros.layers.IndependentNormal(event_shape=e)


def _ending_model() -> tuple[torch.nn.Module, kleros.layers.DistributionHead]:
    head = _normal()
    return torch.nn.Sequential(torch.nn.Linear(4, head.input_size), head), head


def _plain_pt2(tmp_path) -> None:
    program = torch.export.export(torch.nn.Linear(3, 2), (torch.randn(4, 3),))
    torch.export.save(program, tmp_path / "plain.pt2")
    kleros.serving.load_pt2(tmp_path / "plain.pt2")


def _wrong_input_name(tmp_path) -> None:
    kleros.serving.export_pt2(_ending_model()[0], torch.randn(4, 4), tmp_path / "m.pt2")
    kleros.serving.load_pt2(tmp_path / "m.pt2")({"y": torch.randn(2, 4)})


class _TwoInputs(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = _normal()
        self.proj = torch.nn.Linear(4, self.head.input_size)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.head(self.proj(a + b))


_y = torch.tensor([[1.0], [2.0], [4.0]])


def _ensemble_average() -> kleros.layers.EnsembleAverageDistribution:
    member = kleros.layers.IndependentNormal(event_shape=1)
    return kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=3)


def _histogram() -> kleros.layers.DistributionHead:
    return kleros.layers.IndependentHistogram(bounds=(0.0, 1.0))


# One trigger per row of errors.md, keyed by the message the row shows.
def _narrow_posterior() -> None:
    head = kleros.layers.VariationalRegressionNormal(in_features=2).double()
    with torch.no_grad():
        head.noise_rho.fill_(-12.0)  # noise ~6e-6
    phi = 1e4 * torch.randn(2000, 2, dtype=torch.float64)
    head.fit_posterior_([(phi, phi.sum(-1))])


TRIGGERS = {
    "kleros.metrics.pit needs targets observed at y, got ... right-censored targets": lambda t: (
        kleros.metrics.pit(
            kleros.layers.IndependentRightCensoredWeibull(),
            kleros.layers.IndependentRightCensoredWeibull()(
                torch.zeros(2, 2), uncensored=torch.tensor([1.0, 0.0])
            ),
            torch.ones(2),
        )
    ),
    "kleros.metrics.reliability needs a classifier": lambda t: kleros.metrics.reliability(
        kleros.layers.IndependentNormal(),
        {"loc": torch.zeros(2), "scale": torch.ones(2)},
        torch.zeros(2),
    ),
    "kleros.metrics.pit takes the head object as its first argument": lambda t: kleros.metrics.pit(
        {"loc": torch.zeros(2)}, kleros.layers.IndependentNormal(), torch.zeros(2)
    ),
    "kleros.metrics.energy_score measures differences on the real line, got angles from "
    "IndependentVonMises": lambda t: kleros.metrics.energy_score(
        kleros.layers.IndependentVonMises(),
        {"loc": torch.zeros(2), "concentration": torch.ones(2)},
        torch.zeros(2),
    ),
    "IndependentNormal(event_shape=1) expects 2 input features ... got 64": lambda t: _normal()(
        torch.zeros(3, 64)
    ),
    "IndependentNormal.log_prob expects y of shape [B..., *event_shape] = [3, 1], got [3]": (
        lambda t: _normal().log_prob(_normal()(torch.zeros(3, 2)), torch.zeros(3))
    ),
    "__init__() takes 1 positional argument but 2 were given": lambda t: (
        kleros.layers.IndependentNormal(1)
    ),
    "... methods take params, the plain dict returned by head(raw) ...; got Independent": (
        lambda t: _normal().mean(_normal().to_torch(_normal()(torch.zeros(3, 2))))
    ),
    "mask must be a bool tensor (True = observed)": lambda t: kleros.losses.NLLLoss(_normal())(
        _normal()(torch.zeros(3, 2)), _y, mask=torch.ones(3, 1)
    ),
    "NLLLoss found observed targets outside the support of ...": lambda t: kleros.losses.NLLLoss(
        kleros.layers.IndependentGamma(event_shape=1)
    )(kleros.layers.IndependentGamma(event_shape=1)(torch.zeros(3, 2)), -_y),
    "__init__() got an unexpected keyword argument 'target_loc'": lambda t: (
        kleros.layers.IndependentGamma(target_loc=1.0, target_scale=1.0)
    ),
    "... has no location or scale role, so it has no target stats": lambda t: (
        kleros.layers.IndependentBeta(event_shape=1).estimate_target_stats_(_y / 5)
    ),
    "estimate_target_stats_ needs at least 2 observed values per element": lambda t: (
        _normal().estimate_target_stats_(_y[:1])
    ),
    "estimate_target_stats_ found an element with zero spread": lambda t: (
        _normal().estimate_target_stats_(torch.ones(3, 1))
    ),
    "... is scale-only, so its target_scale is the mean of y, which keeps the standardised scale "
    "at 1; robust=True applies to heads with a location role": lambda t: (
        kleros.layers.IndependentPoisson().estimate_target_stats_(torch.ones(4), robust=True)
    ),
    "... is scale-only (...), so forward takes target_scale but no target_loc": lambda t: (
        kleros.layers.IndependentPoisson()(torch.zeros(3, 1), target_loc=torch.zeros(3))
    ),
    "... has no distribution parameter with a location or scale role, so forward takes no "
    "target_scale": lambda t: kleros.layers.IndependentBernoulli()(
        torch.zeros(3, 1), target_scale=torch.ones(3)
    ),
    "....forward expects target_scale of shape [B..., *event_shape] = [3, 1], one value per "
    "row, got [3]": lambda t: _normal()(torch.zeros(3, 2), target_scale=torch.ones(3)),
    "IndependentNormal.forward takes target_scale as a Tensor of shape [B..., *event_shape], "
    "got float": lambda t: _normal()(torch.zeros(3, 2), target_scale=2.0),
    "ELBOLoss found no Bayesian module in ...; use kleros.losses.NLLLoss": lambda t: (
        kleros.losses.ELBOLoss(_normal(), torch.nn.Linear(2, 2), num_train=10)
    ),
    (
        "SpectralConv2d(input_size=...) bounds the operator norm on inputs of spatial size ...; "
        "build the layer with input_size="
    ): lambda t: kleros.layers.SpectralConv2d(
        in_channels=1, out_channels=1, kernel_size=3, input_size=8, coeff=1.0
    )(torch.zeros(1, 1, 9, 9)),
    "... needs a finite coeff > 0, the bound on its Lipschitz constant": lambda t: (
        kleros.layers.SpectralLinear(in_features=2, out_features=2, coeff=0.0)
    ),
    "... has no bin edges yet; call estimate_bins_(x_train)": lambda t: (
        kleros.layers.PiecewiseLinearEmbeddings(num_features=2, embedding_dim=4)(torch.zeros(3, 2))
    ),
    "PeriodicEmbeddings(num_features=3) expects x of shape [B..., num_features] = [B..., 3]": (
        lambda t: kleros.layers.PeriodicEmbeddings(num_features=3, lite=True)(torch.zeros(4, 2))
    ),
    (
        "PeriodicEmbeddings(lite=True) shares its linear layer between features and needs "
        "activation=True"
    ): lambda t: kleros.layers.PeriodicEmbeddings(num_features=3, lite=True, activation=False),
    "RandomFourierFeatures(...) has no lengthscale yet; call estimate_lengthscale_(features)": (
        lambda t: kleros.layers.RandomFourierFeatures(in_features=3, out_features=8)(
            torch.zeros(4, 3)
        )
    ),
    (
        "RandomFourierFeatures needs an even int out_features >= 2, a cosine and a sine per "
        "frequency"
    ): lambda t: kleros.layers.RandomFourierFeatures(in_features=3, out_features=7),
    (
        "TabMBackbone(...) with per_member_batches=True in training mode expects x of shape "
        "[B..., ensemble_size, in_features]"
    ): lambda t: kleros.layers.TabMBackbone(in_features=3, per_member_batches=True)(
        torch.zeros(4, 3)
    ),
    (
        "MatryoshkaLinear needs nested_sizes as strictly increasing positive ints that end at "
        "in_features="
    ): lambda t: kleros.layers.MatryoshkaLinear(in_features=8, out_features=2, nested_sizes=(4, 2)),
    "MatryoshkaLinear(in_features=..., nested_sizes=...) expects x of shape [B..., ...], got": (
        lambda t: kleros.layers.MatryoshkaLinear(
            in_features=8, out_features=2, nested_sizes=(2, 8)
        )(torch.zeros(5, 4))
    ),
    "MatryoshkaLinear(...) already serves size": lambda t: (
        kleros.layers.MatryoshkaLinear(in_features=8, out_features=2, nested_sizes=(2, 8))
        .select_size_(2)
        .select_size_(8)
    ),
    "LinearEnsemble(ensemble_size=...) expects x of shape [B..., ensemble_size, in_features]": (
        lambda t: kleros.layers.LinearEnsemble(in_features=4, out_features=2, ensemble_size=3)(
            torch.zeros(5, 2, 4)
        )
    ),
    (
        "EnsembleAverageDistribution is for evaluation and serving: train each member on its own "
        "loss"
    ): lambda t: kleros.losses.NLLLoss(_ensemble_average()),
    "EnsembleAverageDistribution supports the members ...; got": lambda t: (
        kleros.layers.EnsembleAverageDistribution(
            member=kleros.layers.IndependentGamma(), ensemble_size=2
        )
    ),
    (
        "EnsembleAverageDistribution(...) expects raw of shape [B..., ensemble_size, input_size]"
    ): lambda t: _ensemble_average()(torch.zeros(4, 2)),
    (
        "EnsembleAverageDistribution(...) takes the member's params with the member dim last in "
        "the batch shape"
    ): lambda t: _ensemble_average().mean(_normal()(torch.zeros(4, 2))),
    "EnsembleAverageDistribution.member_target expects y of shape [B..., *event_shape]": (
        lambda t: _ensemble_average().member_target(torch.zeros(4))
    ),
    "select_members_ needs every ensemble module of the model to have the same ensemble_size": (
        lambda t: kleros.layers.select_members_(
            torch.nn.Sequential(
                kleros.layers.TabMBackbone(in_features=3, ensemble_size=4),
                kleros.layers.LinearEnsemble(in_features=512, out_features=2, ensemble_size=3),
            ),
            [0],
        )
    ),
    (
        '... takes kernel="rbf" (smooth functions), "matern52" (twice differentiable) or '
        '"matern32" (once differentiable, kinks), got'
    ): lambda t: kleros.layers.SparseGPRegressionNormal(in_features=2, kernel="matern"),
    (
        "SparseGPRegressionNormal.init_inducing_ draws num_inducing=... rows without "
        "replacement, got"
    ): lambda t: kleros.layers.SparseGPRegressionNormal(in_features=2).init_inducing_(
        torch.randn(10, 2)
    ),
    (
        "...init_inducing_ sets the lengthscale from distances between rows and needs at "
        "least 2 rows, got 1"
    ): lambda t: kleros.layers.SparseGPRegressionNormal(
        in_features=2, num_inducing=1
    ).init_inducing_(torch.randn(1, 2)),
    (
        "... has no calibration map: fit_calibration_ covers the heads with a location and a "
        "scale role"
    ): lambda t: kleros.layers.IndependentGamma().fit_calibration_(
        torch.zeros(2, 2), torch.ones(2)
    ),
    "....fit_calibration_ takes method in ...": lambda t: kleros.layers.IndependentCategorical(
        num_categories=2
    ).fit_calibration_(torch.zeros(2, 2), torch.tensor([0, 1]), method="platt"),
    (
        "....fit_calibration_(method='temperature') found that the NLL only decreases as the "
        "temperature grows"
    ): lambda t: kleros.layers.IndependentBernoulli().fit_calibration_(
        torch.tensor([[2.0], [-2.0]]), torch.tensor([0.0, 1.0])
    ),
    (
        "... found that the NLL still decreases at temperature ...: the logits separate these "
        "targets perfectly"
    ): lambda t: kleros.layers.IndependentBernoulli().fit_calibration_(
        torch.tensor([[2.0], [-2.0]]), torch.tensor([1.0, 0.0])
    ),
    "... did not converge in 100 Newton steps": lambda t: (
        kleros.layers.IndependentBernoulli().fit_calibration_(
            torch.tensor([[2.0], [1.0], [-1.0], [-2.0]]),
            torch.tensor([1.0, 1.0, 0.0, 0.0]),
            method="platt",
        )
    ),
    (
        "....fit_calibration_(method='platt') found elements whose observed targets are all 0 "
        "or all 1"
    ): lambda t: kleros.layers.IndependentBernoulli().fit_calibration_(
        torch.tensor([[2.0], [-2.0]]), torch.tensor([1.0, 1.0]), method="platt"
    ),
    "....fit_calibration_(method='vector') found classes that no observed target takes": (
        lambda t: kleros.layers.IndependentCategorical(num_categories=3).fit_calibration_(
            torch.randn(4, 3), torch.tensor([0, 1, 0, 1]), method="vector"
        )
    ),
    "... found a scale a <= 0 at ...": lambda t: (
        kleros.layers.IndependentBernoulli().fit_calibration_(
            torch.tensor([[2.0], [1.0], [-1.0], [-2.0], [0.5], [-0.5]]),
            torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 0.0]),
            method="platt",
        )
    ),
    (
        "....fit_calibration_(method='sigma') found the best scale factor at an end of [1e-3, 1e3]"
    ): lambda t: kleros.layers.IndependentNormal().fit_calibration_(
        torch.zeros(4, 2), torch.tensor([1e6, -1e6, 2e6, -2e6])
    ),
    "....fit_calibration_(method='sigma') found an element without an observed target": (
        lambda t: kleros.layers.IndependentNormal(event_shape=2).fit_calibration_(
            torch.zeros(3, 4), torch.zeros(3, 2), torch.tensor([True, False]).expand(3, 2)
        )
    ),
    "... fit_posterior_ takes batches of (features, y) or (features, y, mask)": lambda t: (
        kleros.layers.VariationalRegressionNormal(in_features=2).fit_posterior_(
            (torch.randn(4, 2), torch.randn(4))
        )
    ),
    "... fit_posterior_ found a posterior narrower than the head can store": lambda t: (
        _narrow_posterior()
    ),
    "... fit_posterior_ expects class indices 0, ... in y, got": lambda t: (
        kleros.layers.VariationalDiscriminativeClassificationCategorical(
            in_features=2, num_categories=3
        ).fit_posterior_([(torch.randn(4, 2), torch.tensor([0, 1, 2, 3]))])
    ),
    'SparseGPClassificationCategorical.fit_posterior_ needs expected_nll="jensen"': lambda t: (
        kleros.layers.SparseGPClassificationCategorical(
            in_features=2, num_categories=3, num_inducing=4, expected_nll="delta"
        ).fit_posterior_([(torch.randn(4, 2), torch.tensor([0, 1, 2, 0]))])
    ),
    (
        "SparseGPClassificationCategorical.estimate_ood_reference_ ranks feature_log_density, "
        "which is not fitted yet"
    ): lambda t: kleros.layers.SparseGPClassificationCategorical(
        in_features=2, num_categories=2
    ).estimate_ood_reference_(torch.randn(10, 2)),
    "mc_predict found no Bayesian module in ...": lambda t: kleros.infer.mc_predict(
        torch.nn.Linear(2, 2), torch.zeros(1, 2), num_samples=2
    ),
    (
        "... is a Bayesian module: train it with kleros.losses.ELBOLoss(head, model, num_train=N)"
    ): lambda t: kleros.losses.NLLLoss(_last_layer()),
    "mc_predict found only last-layer heads (...)": lambda t: kleros.infer.mc_predict(
        _last_layer(), torch.zeros(2, 4), num_samples=2
    ),
    "... owns its last layer, so there is no proj to initialise": lambda t: (
        _last_layer().init_bias_(torch.nn.Linear(2, 4), loc=0.0)
    ),
    "... fixes its noise shape from num_train=... and kl_weight=..., but ELBOLoss got": (
        lambda t: kleros.losses.ELBOLoss(
            _student := kleros.layers.VariationalRegressionStudentT(in_features=4, num_train=10),
            _student,
            num_train=11,
        )
    ),
    (
        "... does not support the summary 'feature_log_density'; ...; "
        "call head.estimate_feature_density_"
    ): lambda t: _generative().feature_log_density(_generative()(torch.zeros(2, 4))),
    "... does not support the summary 'stddev'; supported: [...]": lambda t: (
        kleros.layers.IndependentCauchy().stddev({"loc": torch.zeros(2), "scale": torch.ones(2)})
    ),
    "... has no rsample": lambda t: kleros.layers.IndependentMixtureNormal(
        num_components=2
    ).rsample(kleros.layers.IndependentMixtureNormal(num_components=2)(torch.zeros(2, 6))),
    "... is a joint head, so weight must be constant within a vector": lambda t: (
        kleros.losses.NLLLoss(kleros.layers.MultivariateNormalTriL(event_shape=2))(
            kleros.layers.MultivariateNormalTriL(event_shape=2)(torch.zeros(3, 5)),
            torch.zeros(3, 2),
            weight=torch.tensor([[1.0, 2.0]] * 3),
        )
    ),
    "found target buffers of dtype torch.float16": lambda t: (
        _normal().estimate_target_stats_(_y).half()(torch.zeros(3, 2, dtype=torch.float16))
    ),
    "export_onnx needs onnx and onnxscript; install the [export] extra": _no_export_extra,
    "with dynamic_batch=True every example input needs batch size >= 2": lambda t: _export(
        _ending_model()[0], torch.randn(1, 4), t
    ),
    "the model must end in the head and return its distribution parameters": lambda t: _export(
        torch.nn.Linear(4, 2), torch.randn(4, 4), t, head=_normal()
    ),
    "find_head found ... in the model; pass head= explicitly": lambda t: _export(
        torch.nn.Linear(4, 2), torch.randn(4, 4), t
    ),
    "the model takes 2 inputs, so pass input_names=(...)": lambda t: _export(
        _TwoInputs(), (torch.randn(4, 4), torch.randn(4, 4)), t
    ),
    "inductor_configs only applies with aoti=True": lambda t: kleros.serving.export_pt2(
        _ending_model()[0], torch.randn(4, 4), t / "m.pt2", inductor_configs={}
    ),
    "... has no kleros metadata; write it with kleros.serving.export_pt2": _plain_pt2,
    "the program takes the inputs ['x'], got ['y']": _wrong_input_name,
    "... has no closed-form KL divergence": lambda t: kleros.layers.IndependentStudentT(
        df=4.0
    ).kl_divergence(*[{"loc": torch.zeros(2), "scale": torch.ones(2)}] * 2),
    (
        "... has a piecewise-constant density, which maximum likelihood does not train ...; "
        "train it with kleros.losses.CRPSLoss(head)"
    ): lambda t: kleros.losses.NLLLoss(kleros.layers.IndependentSplineQuantile()),
    (
        "CRPSLoss needs a head with a closed-form CRPS (head.has_crps), and ... has none; "
        "train it with kleros.losses.NLLLoss(head)"
    ): lambda t: kleros.losses.CRPSLoss(kleros.layers.IndependentJohnsonSU(event_shape=1)),
    (
        "... has no closed-form CRPS in kleros (head.has_crps is False). Estimate it from samples"
    ): lambda t: kleros.layers.IndependentJohnsonSU(event_shape=1).crps(
        kleros.layers.IndependentJohnsonSU(event_shape=1)(torch.zeros(3, 4)), _y
    ),
    (
        "the CRPS of IndependentStudentT is infinite for df <= 1/2, got df=...; use df > 1/2, "
        "or train with kleros.losses.NLLLoss(head)"
    ): lambda t: kleros.layers.IndependentStudentT(event_shape=1, df=0.5).crps(
        {"loc": torch.zeros(3, 1), "scale": torch.ones(3, 1)}, _y
    ),
    (
        "the CRPS of IndependentSkewStudentT needs df > 1, where the mean exists; got df=.... "
        "Use df > 1, or train with kleros.losses.NLLLoss(head)"
    ): lambda t: kleros.layers.IndependentSkewStudentT(event_shape=1, df=1.0).crps(
        kleros.layers.IndependentSkewStudentT(event_shape=1, df=1.0)(torch.zeros(3, 3)), _y
    ),
    "... has no closed-form ... in kleros (... is False). Estimate it from samples": (
        lambda t: kleros.layers.IndependentTweedie(power=1.5).upper_cvar(
            {"rate": torch.ones(2), "event_rate": torch.ones(2)}, 0.9
        )
    ),
    (
        "IndependentStudentT has no mean for df <= 1, got df=..., so its expected excess and "
        "conditional values at risk are infinite; use df > 1"
    ): lambda t: kleros.layers.IndependentStudentT(df=1.0).upper_cvar(
        {"loc": torch.zeros(2), "scale": torch.ones(2)}, 0.9
    ),
    (
        "EnsembleAverageDistribution of IndependentStudentT members has no mean for df <= 1, "
        "got df=..., so its expected excess and conditional values at risk are infinite; "
        "use df > 1"
    ): lambda t: kleros.layers.EnsembleAverageDistribution(
        member=kleros.layers.IndependentStudentT(df=1.0), ensemble_size=2
    ).upper_cvar({"loc": torch.zeros(3, 2), "scale": torch.ones(3, 2)}, 0.9),
    (
        "IndependentLevy has no mean, so its expected excess and its upper conditional value "
        "at risk are infinite; lower_cvar is finite"
    ): lambda t: kleros.layers.IndependentLevy().upper_cvar({"scale": torch.ones(2)}, 0.9),
    (
        "IndependentOrdinalLogistic has no expected_excess: ordered classes have no distance "
        "between them"
    ): lambda t: (
        lambda head: head.expected_excess(head(torch.zeros(2, head.input_size)), torch.ones(2))
    )(kleros.layers.IndependentOrdinalLogistic(num_categories=3)),
    "... has no ...: class labels have no order, so there is no tail to average": lambda t: (
        lambda head: head.upper_cvar(head(torch.zeros(2, head.input_size)), 0.9)
    )(kleros.layers.IndependentCategorical(num_categories=3)),
    "IndependentVonMises has no ...: angles on the circle have no order": lambda t: (
        lambda head: head.lower_cvar(head(torch.zeros(2, head.input_size)), 0.1)
    )(kleros.layers.IndependentVonMises()),
    "... has no ...: directions on the sphere have no order, so there is no tail to average": (
        lambda t: (lambda head: head.upper_cvar(head(torch.zeros(2, head.input_size)), 0.9))(
            kleros.layers.VonMisesFisher(event_shape=3)
        )
    ),
    (
        "... has no ...: symmetric positive-definite matrices have no order, so there is no "
        "tail to average"
    ): lambda t: (lambda head: head.upper_cvar(head(torch.zeros(2, head.input_size)), 0.9))(
        kleros.layers.Wishart(event_shape=(2, 2), df=4.0)
    ),
    "IndependentTweedie has no quantiles: its cdf is a series of incomplete gamma functions": (
        lambda t: (lambda head: head.quantile(head(torch.zeros(2, head.input_size)), 0.5))(
            kleros.layers.IndependentTweedie(power=1.5)
        )
    ),
    "IndependentTweedie has no base_noise: its cdf is a series of incomplete gamma functions": (
        lambda t: (lambda head: head.base_noise(head(torch.zeros(2, head.input_size)), (3,)))(
            kleros.layers.IndependentTweedie(power=1.5)
        )
    ),
    "IndependentTweedie needs a power in (1, 2), got power=...": lambda t: (
        kleros.layers.IndependentTweedie(power=2.0)
    ),
    (
        "IndependentStable.estimate_alpha_beta_ needs at least 20 observed values per element "
        "for the 5 % and 95 % quantiles"
    ): lambda t: kleros.layers.IndependentStable().estimate_alpha_beta_(torch.randn(10)),
    "IndependentStable.estimate_alpha_beta_ found an element whose interquartile range is 0": (
        lambda t: kleros.layers.IndependentStable().estimate_alpha_beta_(torch.ones(30))
    ),
    "IndependentStable.estimate_alpha_beta_ found infinite observed values": lambda t: (
        kleros.layers.IndependentStable().estimate_alpha_beta_(
            torch.cat([torch.randn(30), torch.tensor([torch.inf])])
        )
    ),
    "upper_cvar takes one level, e.g. 0.95, got ...; call it once per level": lambda t: (
        _normal().upper_cvar({"loc": torch.zeros(2, 1), "scale": torch.ones(2, 1)}, (0.9, 0.95))
    ),
    "upper_cvar takes a sequence of levels, e.g. upper_cvar=(0.95,), got": lambda t: (
        kleros.serving.export_onnx(
            nn.Sequential(nn.Linear(2, 2), _normal()),
            torch.randn(4, 2),
            t / "m.onnx",
            upper_cvar=0.95,
        )
    ),
    (
        "IndependentJohnsonSU(...) does not serve its conditional values at risk: no light "
        "enough graph for them is known yet"
    ): lambda t: kleros.serving.export_onnx(
        nn.Sequential(nn.Linear(2, 4), kleros.layers.IndependentJohnsonSU()),
        torch.randn(4, 2),
        t / "m.onnx",
        upper_cvar=(0.9,),
    ),
    (
        "... has no closed-form conditional value at risk (head.has_cvar is False); drop "
        "upper_cvar= and lower_cvar="
    ): lambda t: kleros.serving.export_onnx(
        nn.Sequential(nn.Linear(2, 2), kleros.layers.IndependentTweedie(power=1.5)),
        torch.randn(4, 2),
        t / "m.onnx",
        upper_cvar=(0.9,),
    ),
    "IndependentSplineQuantile needs an odd int num_knots >= 3, so that the median is a knot": (
        lambda t: kleros.layers.IndependentSplineQuantile(num_knots=4)
    ),
    "IndependentHistogram needs bounds: pass bounds=(low, high)": lambda t: (
        kleros.layers.IndependentHistogram()
    ),
    "IndependentHistogram(bounds='auto') has no bounds yet: call "
    "head.estimate_target_stats_(y_train) first": lambda t: kleros.layers.IndependentHistogram(
        bounds="auto"
    )(torch.zeros(2, 64)),
    "IndependentHistogram(spacing='quantile') takes its edges from the training targets": (
        lambda t: kleros.layers.IndependentHistogram(bounds=(0.0, 1.0), spacing="quantile")
    ),
    "IndependentHistogram.estimate_target_stats_ found coinciding edges at flat element ... "
    "with spacing='quantile'": lambda t: kleros.layers.IndependentHistogram(
        bounds="auto", spacing="quantile"
    ).estimate_target_stats_(torch.cat([torch.zeros(60), torch.arange(1.0, 41.0)])),
}


# One trigger per row of the "Warnings" section of errors.md.
_GEN = torch.Generator().manual_seed(0)


def _last_layer() -> kleros.layers.VariationalRegressionNormal:
    return kleros.layers.VariationalRegressionNormal(in_features=4)


def _generative() -> kleros.layers.VariationalGenerativeClassificationCategorical:
    return kleros.layers.VariationalGenerativeClassificationCategorical(
        in_features=4, num_categories=2
    )


def _first_elbo(head, features: torch.Tensor, y: torch.Tensor) -> None:
    kleros.losses.ELBOLoss(head, head, num_train=100)(head(features), y)


def _export_disc(**kwargs) -> None:
    import tempfile
    from pathlib import Path

    head = kleros.layers.VariationalDiscriminativeClassificationCategorical(
        in_features=8, num_categories=100
    )
    with torch.no_grad():
        head.scale_tril_raw.add_(5.0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), head)
    with tempfile.TemporaryDirectory() as folder:
        kleros.serving.export_onnx(model, torch.randn(4, 4), Path(folder) / "m.onnx", **kwargs)


def _wide_kernel_export() -> None:
    head = kleros.layers.SparseGPRegressionNormal(in_features=2, num_inducing=3)
    head.init_inducing_(torch.randn(10, 2, generator=_GEN))
    with torch.no_grad():
        head.lengthscale_rho.fill_(100.0)
    with tempfile.TemporaryDirectory() as tmp:
        kleros.serving.export_pt2(torch.nn.Sequential(head), torch.randn(4, 2), f"{tmp}/m.pt2")


def _few_inducing_export() -> None:
    head = kleros.layers.SparseGPClassificationCategorical(
        in_features=2, num_categories=3, num_inducing=4
    )
    head.init_inducing_(torch.randn(10, 2, generator=_GEN))
    with tempfile.TemporaryDirectory() as tmp:
        kleros.serving.export_pt2(torch.nn.Sequential(head), torch.randn(4, 2), f"{tmp}/m.pt2")


def _beta_binomial_beyond_table() -> None:
    head = kleros.layers.IndependentBetaBinomial(total_count=20)
    params = head(torch.zeros(4, 2), total_count=torch.full((4,), 100.0))
    kleros.losses.NLLLoss(head)(params, torch.zeros(4))


WARNING_TRIGGERS = {
    (
        "IndependentBetaBinomial sums its cdf and quantiles over a table of up to ... trials, "
        "the total_count of the constructor; params have total_count up to ..., whose cdf and "
        "quantiles are NaN. Pass max_total_count=... to the constructor."
    ): lambda: _beta_binomial_beyond_table(),
    (
        "... fit_posterior_ stopped after max_iter=... steps before the bound changed by less "
        "than tol=..."
    ): lambda: kleros.layers.VariationalDiscriminativeClassificationCategorical(
        in_features=2, num_categories=3
    ).fit_posterior_([(torch.randn(30, 2), torch.arange(30) % 3)], max_iter=1),
    (
        "EnsembleAverageDistribution.log_prob and nll are the density of the average "
        "distribution and are called with gradients enabled in training mode"
    ): lambda: _ensemble_average().nll(
        _ensemble_average()(torch.zeros(4, 3, 2, requires_grad=True)), torch.zeros(4, 1)
    ),
    (
        "AnyOrderCategorical(event_shape=..., num_categories=...) runs its conditioner on "
        "E^2 * (C + 1) = ... one-hot inputs per row"
    ): lambda: kleros.layers.AnyOrderCategorical(event_shape=20, num_categories=1000),
    "...: the inducing points were never initialised": lambda: _first_elbo(
        kleros.layers.SparseGPRegressionNormal(in_features=4, num_inducing=3),
        torch.randn(8, 4, generator=_GEN),
        torch.randn(8, generator=_GEN),
    ),
    "...: num_inducing=... < 2 * num_categories": lambda: _few_inducing_export(),
    "...: the lengthscale ... exceeds the largest distance between inducing points": lambda: (
        _wide_kernel_export()
    ),
    "...: prior_scale=... gives a prior predictive spread of ... Pass prior_scale≈": lambda: (
        _first_elbo(
            kleros.layers.VariationalRegressionNormal(in_features=64),
            0.001 * torch.randn(32, 64, generator=_GEN),
            torch.randn(32, generator=_GEN),
        )
    ),
    "... the shared covariance gives every class the same epistemic width": lambda: _first_elbo(
        kleros.layers.VariationalDiscriminativeClassificationCategorical(
            in_features=8, num_categories=3
        ),
        torch.randn(60, 8, generator=_GEN),
        torch.cat([torch.zeros(57), torch.ones(2), torch.full((1,), 2.0)]).long(),
    ),
    "... the mean-field probs are approximate": lambda: _export_disc(),
    "... the epistemic score can miss out-of-distribution inputs": lambda: _export_disc(
        summaries=("epistemic_stddev",)
    ),
    "... observed targets of this batch lie outside the bounds ... of IndependentHistogram: "
    "train_nll clamps them to the nearest bound": lambda: kleros.losses.NLLLoss(_histogram())(
        _histogram()(torch.zeros(4, 64)), torch.tensor([0.5, 2.0, 0.1, -1.0])
    ),
    "NLLLoss: the targets of ... in standardised units, expected about 0 and 1": lambda: (
        kleros.losses.NLLLoss(_normal())(
            _normal()(torch.zeros(64, 2)), 1e6 * torch.randn(64, 1, generator=_GEN)
        )
    ),
    "NLLLoss: the targets of ... in standardised units, expected about 1": lambda: (
        kleros.losses.NLLLoss(kleros.layers.IndependentGamma(event_shape=1))(
            kleros.layers.IndependentGamma(event_shape=1)(torch.zeros(64, 2)),
            torch.full((64, 1), 1e-9),
        )
    ),
}


def _sections() -> tuple[str, str]:
    text = (SKILL / "references" / "errors.md").read_text()
    errors, _, warns = text.partition("## Warnings")
    return errors, warns


def _error_rows() -> list[str]:
    return re.findall(r"^\| `([^`]+)`", _sections()[0], re.M)


def _warning_rows() -> list[str]:
    return re.findall(r"^\| `([^`]+)`", _sections()[1], re.M)


def test_every_error_row_has_a_trigger() -> None:
    assert sorted(_error_rows()) == sorted(TRIGGERS)


def test_every_warning_row_has_a_trigger() -> None:
    assert sorted(_warning_rows()) == sorted(WARNING_TRIGGERS)


@pytest.mark.parametrize("message", sorted(WARNING_TRIGGERS))
def test_warning_rows_match_the_real_messages(message: str) -> None:
    with pytest.warns(UserWarning) as caught:
        WARNING_TRIGGERS[message]()
    got = " ".join(str(w.message) for w in caught)
    for fragment in (f.strip() for f in message.split("...")):
        assert fragment in got, (fragment, got)


@pytest.mark.parametrize("message", sorted(TRIGGERS))
def test_error_rows_match_the_real_messages(message: str, tmp_path) -> None:
    with pytest.raises(Exception) as info:
        TRIGGERS[message](tmp_path)
    got = str(info.value)
    for fragment in (f.strip() for f in message.split("...")):
        assert fragment in got, (fragment, got)
