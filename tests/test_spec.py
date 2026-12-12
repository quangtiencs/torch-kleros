"""SPEC.md, CATALOG.md, the glossary and AGENTS.md agree with each other and the code.

Every fact the repository keeps in two places is either generated or checked here
(AGENTS.md, "Repository"): the terms of SPEC §2 against docs/glossary.rst, CATALOG.md
against the public layers, the namespaces of SPEC §4.0 against the packages, the paths
AGENTS.md names against the tree, and every cited rule ID against SPEC.
"""

import re
from pathlib import Path

import pytest

import kleros
from test_skill import _build, _heads

ROOT = Path(__file__).resolve().parents[1]
SPEC = (ROOT / "SPEC.md").read_text()
CATALOG = (ROOT / "CATALOG.md").read_text()
AGENTS = (ROOT / "AGENTS.md").read_text()
GLOSSARY = (ROOT / "docs" / "glossary.rst").read_text()

# Public names that SPEC describes outside the catalog: the base classes (§5, §12).
_BASES = {"DistributionHead", "BayesianModule", "ParamSpec"}


def _section(number: int) -> str:
    start = SPEC.index(f"\n## {number}. ")
    end = SPEC.find("\n## ", start + 1)
    return SPEC[start : end if end != -1 else None]


def _catalog() -> str:
    """The layers of CATALOG.md, without its table of special functions."""
    return CATALOG.split("\n## Layers")[1].split("\n## Special functions")[0]


# ---------------------------------------------------------------- terms


def _spec_terms() -> set[str]:
    terms = _section(2).split("**Statistical reading")[0]
    return {
        re.sub(r"\s*`.*?`", "", t).strip() for t in re.findall(r"^\| \*\*(.+?)\*\*", terms, re.M)
    }


def _glossary_groups() -> list[set[str]]:
    """The terms of each entry of the glossary: an entry may name aliases on its first lines."""
    body = GLOSSARY.split(".. glossary::")[1]
    groups: list[set[str]] = []
    previous_was_term = False
    for line in body.splitlines():
        is_term = line.startswith("   ") and not line.startswith("    ") and line.strip()
        if is_term:
            if not previous_was_term:
                groups.append(set())
            groups[-1].add(line.strip())
        previous_was_term = bool(is_term)
    return groups


def test_glossary_has_every_term_of_spec() -> None:
    glossary = set().union(*_glossary_groups())
    missing = sorted(_spec_terms() - glossary)
    assert not missing, (
        f"SPEC.md §2 defines {missing}, which docs/glossary.rst lacks: add an entry for each, "
        "worded for users (AGENTS.md, 'Documentation')"
    )


def test_every_glossary_entry_is_a_term_of_spec() -> None:
    spec = _spec_terms()
    extra = [sorted(g) for g in _glossary_groups() if not g & spec]
    assert not extra, f"docs/glossary.rst defines {extra}, which SPEC.md §2 lacks"


# ---------------------------------------------------------------- catalog


def _catalog_rows() -> list[tuple[str, list[str], list[str]]]:
    """(header first cell, names in the first cell, all cells) of every catalog table row."""
    rows = []
    header: list[str] = []
    for line in _catalog().splitlines():
        if not line.startswith("|"):
            header = []
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
        if not header:
            header = cells
            continue
        if set(cells[0]) <= set("-: "):
            continue
        names = re.findall(r"`(\w+)", cells[0])
        rows.append((header[0], names, cells))
    return rows


def test_catalog_names_every_public_layer_once() -> None:
    counts: dict[str, int] = {}
    for _, names, _ in _catalog_rows():
        for name in names:
            counts[name] = counts.get(name, 0) + 1
    public = set(kleros.layers.__all__) - _BASES
    missing = sorted(public - set(counts))
    twice = sorted(n for n in public if counts.get(n, 0) > 1)
    assert not missing, f"CATALOG.md has no table row naming {missing} in full in its first cell"
    assert not twice, f"CATALOG.md names {twice} in the first cell of more than one row"


def test_catalog_names_only_public_layers() -> None:
    public = set(kleros.layers.__all__)
    unknown = sorted({n for _, names, _ in _catalog_rows() for n in names} - public)
    assert not unknown, f"CATALOG.md lists {unknown}, which kleros.layers does not export"


def test_base_classes_are_described() -> None:
    for name in _BASES:
        assert f"`{name}`" in SPEC, name


def _head_rows() -> dict[str, list[str]]:
    return {
        name: cells
        for first, names, cells in _catalog_rows()
        if first == "Head"
        for name in names
        if name in _heads()
    }


@pytest.mark.parametrize("name", sorted(_heads()))
def test_catalog_lists_the_distribution_parameters(name: str) -> None:
    rows = _head_rows()
    assert name in rows, f"CATALOG.md has no row for {name} in a table headed 'Head'"
    cell = rows[name][1]
    # A cell may start from the params of another head: "as `X`", "as the Normal head", or
    # those of the head it wraps, which _build makes an IndependentGamma (a copula's
    # marginal) or an IndependentNormal (the member of an ensemble average).
    for _ in range(3):
        if match := re.match(r"as `(\w+)`", cell):
            cell = rows[match.group(1)][1] + " " + cell[match.end() :]
        elif cell.startswith("as the Normal head"):
            cell = rows["VariationalRegressionNormal"][1] + " " + cell
        elif cell.startswith("the marginal's"):
            cell = rows["IndependentGamma"][1] + " " + cell
        elif cell.startswith("the member's"):
            cell = rows["IndependentNormal"][1] + " " + cell
        else:
            break
    spans = set(re.findall(r"`(\w+)`", cell))
    missing = [p for p in _build(name).param_specs() if p not in spans]
    assert not missing, f"the params cell of {name} in CATALOG.md lacks {missing}: {rows[name][1]}"


# ---------------------------------------------------------------- namespaces


def test_namespace_table_names_only_real_names() -> None:
    table = _section(4).split("| Namespace | Contents |")[1].split("\n\n")[0]
    for namespace, contents in re.findall(r"^\s*\| `kleros\.(\w+)` \| (.*) \|$", table, re.M):
        module = getattr(kleros, namespace)
        for name in re.findall(r"`(\w+)`", contents):
            assert name in module.__all__, f"SPEC.md §4.0 lists {name} in kleros.{namespace}"
        if namespace in ("losses", "infer", "serving"):
            listed = set(re.findall(r"`(\w+)`", contents))
            missing = sorted(set(module.__all__) - listed)
            assert not missing, f"SPEC.md §4.0 does not list {missing} of kleros.{namespace}"


def test_namespace_table_has_every_namespace() -> None:
    table = _section(4).split("| Namespace | Contents |")[1].split("\n\n")[0]
    listed = set(re.findall(r"`kleros\.(\w+)`", table))
    exported = {n for n in kleros.__all__ if n != "__version__"}
    assert listed == exported, (listed, exported)


# ---------------------------------------------------------------- AGENTS.md paths


def _tree() -> list[str]:
    """The files and folders of the repository tree in AGENTS.md, as paths from the root."""
    block = AGENTS.split("```\nsrc/kleros/")[1].split("```")[0]
    paths = []
    stack: list[tuple[int, str]] = []
    root = "src/kleros/"
    for line in ("src/kleros/\n" + block).splitlines():
        entry = line.split("#")[0].rstrip()
        if not entry.strip():
            continue
        indent = len(entry) - len(entry.lstrip())
        for token in entry.split("·"):
            token = token.strip()
            if not token:
                continue
            if indent == 0:
                stack = [(0, token)]
                paths.append(token)
                continue
            while stack and stack[-1][0] >= indent:
                stack.pop()
            parent = stack[-1][1] if stack else root
            path = parent + token
            paths.append(path)
            if token.endswith("/"):
                stack.append((indent, path))
    return paths


def test_every_path_of_the_tree_exists() -> None:
    missing = [p for p in _tree() if "<" not in p and not (ROOT / p).exists()]
    assert not missing, f"AGENTS.md, 'Repository', names paths that do not exist: {missing}"


def test_the_tree_has_every_layer_package() -> None:
    tree = set(_tree())
    packages = sorted(
        f"src/kleros/layers/{p.name}/"
        for p in (ROOT / "src" / "kleros" / "layers").iterdir()
        if p.is_dir() and (p / "__init__.py").exists()
    )
    missing = [p for p in packages if p not in tree]
    assert not missing, f"AGENTS.md, 'Repository', lacks the packages {missing}"


# ---------------------------------------------------------------- rule IDs

_RULE_ID = re.compile(r"^(?:- )?\*\*(\d+\.\d+)[ *]", re.M)
# Inside SPEC.md and CATALOG.md a rule is cited as §8.6; elsewhere as SPEC §8.6 (or SPEC.md
# §8.6, or SPEC §4.2, §4.3), which tells it from the sections of a book.
_CITED_INSIDE = re.compile(r"§(\d+\.\d+)")
_CITED = re.compile(r"SPEC(?:\.md)?`? §\d+\.\d+(?:,? (?:and )?§\d+\.\d+)*")


def _cited(path: Path) -> list[str]:
    text = path.read_text()
    if path.name in ("SPEC.md", "CATALOG.md"):
        return _CITED_INSIDE.findall(text)
    return [r for m in _CITED.finditer(text) for r in _CITED_INSIDE.findall(m.group(0))]


def _cited_files() -> list[Path]:
    files = [ROOT / n for n in ("SPEC.md", "CATALOG.md", "AGENTS.md", "README.md", "TECHNIQUES.md")]
    for folder, pattern in (
        ("src", "*.py"),
        ("tests", "*.py"),
        ("skills", "*.md"),
        ("docs/user_guide", "*.rst"),
        ("examples", "*.py"),
    ):
        files += sorted((ROOT / folder).rglob(pattern))
    return files + [ROOT / "docs" / "glossary.rst"]


def test_rule_ids_are_unique() -> None:
    ids = _RULE_ID.findall(SPEC)
    twice = sorted({i for i in ids if ids.count(i) > 1})
    assert not twice, f"SPEC.md gives the rule IDs {twice} to more than one rule"
    for rule in ids:
        section = int(rule.split(".")[0])
        assert f"\n## {section}. " in SPEC, rule


def test_every_cited_rule_exists() -> None:
    ids = set(_RULE_ID.findall(SPEC))
    wrong = [
        f"{path.relative_to(ROOT)}: §{rule}"
        for path in _cited_files()
        for rule in _cited(path)
        if rule not in ids
    ]
    assert not wrong, f"these cite rule IDs that SPEC.md does not have: {wrong}"
