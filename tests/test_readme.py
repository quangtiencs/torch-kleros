"""README.md describes the library as it is (AGENTS.md, "Repository")."""

import os
import re
from pathlib import Path

import pytest

import kleros

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
SPEC = (ROOT / "SPEC.md").read_text()


def _section(title: str) -> str:
    start = README.index(title)
    end = README.find("\n**", start + len(title))
    following = README.find("\n## ", start + len(title))
    ends = [e for e in (end, following) if e != -1]
    return README[start : min(ends)] if ends else README[start:]


def _public_heads() -> set[str]:
    return {
        name
        for name in dir(kleros.layers)
        if name[0].isupper()
        and isinstance(getattr(kleros.layers, name), type)
        and issubclass(getattr(kleros.layers, name), kleros.layers.DistributionHead)
        and name != "DistributionHead"
    }


def test_head_table_lists_every_public_head_once() -> None:
    table = README[README.index("| Target | Heads |") : README.index("**Methods**")]
    names = re.findall(r"`(\w+)`", table)
    assert len(names) == len(set(names)), "a head appears twice in the README table"
    assert set(names) == _public_heads()
    count = int(re.search(r"\*\*Distribution heads \((\d+)\)\.\*\*", README).group(1))
    assert count == len(_public_heads())


def test_kl_count_matches_the_code() -> None:
    count = int(re.search(r"`kl_divergence` in closed form for (\d+) families", README).group(1))
    assert count == sum(getattr(kleros.layers, n).has_kl for n in _public_heads())


def test_entropy_and_cvar_counts_match_the_code() -> None:
    entropy = int(re.search(r"`entropy` in closed form for (\d+) heads", README).group(1))
    assert entropy == sum(getattr(kleros.layers, n).has_entropy for n in _public_heads())
    cvar = int(re.search(r"in closed form for (\d+) heads: the normal, Laplace", README).group(1))
    assert cvar == sum(getattr(kleros.layers, n).has_cvar for n in _public_heads())


def test_every_kleros_path_exists() -> None:
    for path in sorted(set(re.findall(r"\bkleros(?:\.\w+)+", README))):
        obj = kleros
        for part in path.split(".")[1:]:
            assert hasattr(obj, part), f"README names {path}, which does not exist"
            obj = getattr(obj, part)


def test_non_goals_follow_spec() -> None:
    spec = SPEC[SPEC.index("**Non-goals**") :].split("\n\n")[0]
    readme = _section("## Non-goals")
    for phrase in ("probabilistic programming language", "MCMC", "torch.distributions"):
        assert phrase in spec and phrase in readme, phrase
    assert "frameworks other than PyTorch" in spec
    assert "frameworks other than PyTorch" in readme


def test_not_yet_implemented_lists_nothing_that_exists() -> None:
    if "**Not yet implemented:**" not in README:
        return  # nothing is pending
    pending = _section("**Not yet implemented:**")
    if "Bayesian modules" in pending:
        assert not hasattr(kleros.layers, "BayesianModule"), (
            "BayesianModule exists: move Bayesian modules out of 'Not yet implemented'"
        )
    for name in re.findall(r"`(\w+)`", pending):
        assert not hasattr(kleros.layers, name), f"{name} exists but is listed as not yet done"


@pytest.mark.onnx
def test_example_runs(tmp_path) -> None:
    pytest.importorskip("onnx")
    code = re.findall(r"```python\n(.*?)```", README, re.S)[0]
    cwd = os.getcwd()
    os.chdir(tmp_path)  # the example writes model.onnx
    try:
        exec(compile(code, "README.md", "exec"), {"__name__": "__readme__"})
    finally:
        os.chdir(cwd)
    assert (tmp_path / "model.onnx").exists()
