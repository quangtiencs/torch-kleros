"""The agent skill in skills/kleros stays runnable and in sync with the public API."""

import importlib
import inspect
import re
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch

import kleros

SKILL = Path(__file__).resolve().parents[1] / "skills" / "kleros"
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
    # Classes for methods; an instance for buffers such as target_loc.
    head_classes: list[object] = [getattr(kleros.layers, n) for n in _heads()]
    head_classes.append(kleros.layers.IndependentNormal())
    for method in sorted(set(re.findall(r"(?<![\w/-])head\.(?!md\b)(\w+)", text))):
        assert any(hasattr(cls, method) for cls in head_classes), f"head.{method} does not exist"
    for name in sorted(
        set(re.findall(r"`((?:Independent|Multivariate|Mixture)\w+|Dirichlet)`", text))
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
}
_SUMMARIES = ("mean", "stddev", "probs", "mode", "circular_stddev")


def _catalog() -> dict[str, list[str]]:
    text = (SKILL / "references" / "choosing-a-head.md").read_text()
    catalog = text[text.index("## Catalog") :]
    rows = re.findall(r"^\| `(\w+)` \|(.*)\|$", catalog, re.M)
    return {name: [c.strip() for c in rest.split("|")] for name, rest in rows}


def _build(name: str) -> kleros.layers.DistributionHead:
    cls = getattr(kleros.layers, name)
    params = inspect.signature(cls.__init__).parameters
    kwargs = {k: v for k, v in _REQUIRED.items() if k in params}
    if params["event_shape"].default is not inspect.Parameter.empty:
        del kwargs["event_shape"]
    if "high" in params:  # truncated and censored heads need low and/or high
        kwargs["low"] = 0.0
    elif "low" in kwargs:
        del kwargs["low"]
    return cls(**kwargs)


@pytest.mark.parametrize("name", sorted(_heads()))
def test_catalog_row_matches_the_head(name: str) -> None:
    required, specs, standardisation, summaries, rsample, kl = _catalog()[name]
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
    if "both default" in summaries:
        assert set(head.default_summaries()) == set(head.supported_summaries())
    elif "(default)" in summaries:
        assert head.default_summaries() == (summaries.split()[0],)
    elif head.supported_summaries():
        assert head.default_summaries() == ("mean",), name
    assert rsample == ("yes" if head.has_rsample else "no"), name
    assert kl == ("yes" if head.has_kl else "no"), name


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
    with mock.patch.dict(sys.modules, {"onnxscript": None}):
        kleros.serving.export_onnx(model, torch.randn(4, 4), tmp_path / "m.onnx")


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
# One trigger per row of errors.md, keyed by the message the row shows.
TRIGGERS = {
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
    "... is scale-only, so its target_scale is the mean of y, which keeps the standardised mean "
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
    "mc_predict found no Bayesian module in ...": lambda t: kleros.infer.mc_predict(
        torch.nn.Linear(2, 2), torch.zeros(1, 2), num_samples=2
    ),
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
}


# One trigger per row of the "Warnings" section of errors.md.
_GEN = torch.Generator().manual_seed(0)
WARNING_TRIGGERS = {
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
