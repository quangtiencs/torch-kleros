"""The head evaluation of docs/user_guide/evaluation.rst covers every head and is up to date."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "evaluate_heads.py"
RESULTS = ROOT / "benchmarks" / "results" / "head_evaluation.json"
TABLE = ROOT / "docs" / "user_guide" / "evaluation_table.inc"


def _script():
    spec = importlib.util.spec_from_file_location("evaluate_heads", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _results() -> dict:
    data = json.loads(RESULTS.read_text())
    data.pop("_meta")
    return data


def test_every_head_is_evaluated() -> None:
    assert sorted(_results()) == _script().public_heads(), (
        "run python benchmarks/evaluate_heads.py --only <the missing heads>"
    )


def test_evaluation_settings_are_current() -> None:
    script = _script()
    for name, result in _results().items():
        assert result["settings"] == {"event_shape": 1, **script.SETTINGS.get(name, {})}, name
        assert {"stability", "convergence", "inference"} <= set(result), name


def test_table_matches_the_results(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = _script()
    monkeypatch.setattr(script, "TABLE", tmp_path / "table.inc")
    script.write_table(_results())
    assert (tmp_path / "table.inc").read_text() == TABLE.read_text(), (
        "run python benchmarks/evaluate_heads.py --table-only"
    )
