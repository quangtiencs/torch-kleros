"""Run pytest on the files of one Bazel test target (design 0044).

Bazel runs a test in its runfiles, a tree that holds only the files the target declares,
with the working directory at its root. This runs pytest there with the settings of
pytest in ``pyproject.toml``, which ``//bazel:pytest_config`` cuts out of it so that a
change to the rest of the file runs no test again, writes the JUnit report Bazel asks for
and takes the target's shard of the tests when it has several.

A file of the runfiles is a link to the file of the repository, so a test that resolves
links (``Path(__file__).resolve()``) could read files of the repository that the target
does not declare, and its cached result would not follow them. An audit hook (PEP 578)
records every file opened or folder listed in the repository that is not in the runfiles,
and the run fails if there is one.

Before pytest imports kleros, the runner puts a module of a fixed version in place of
``kleros/_version.py``, so that a release runs few tests again (design 0044, D6).
"""

import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest


class _Shard:
    """Keep every ``total``-th test, from ``index`` on, of the collection order."""

    def __init__(self, index: int, total: int) -> None:
        self.index, self.total = index, total

    def pytest_collection_modifyitems(
        self, config: pytest.Config, items: list[pytest.Item]
    ) -> None:
        keep = [item for i, item in enumerate(items) if i % self.total == self.index]
        drop = [item for i, item in enumerate(items) if i % self.total != self.index]
        if drop:
            config.hook.pytest_deselected(items=drop)
        items[:] = keep


class _CollectionSkips:
    """Record whether a file was skipped as a whole (``pytest.importorskip`` at the top)."""

    def __init__(self) -> None:
        self.skipped = False

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        self.skipped |= report.skipped


class _Undeclared:
    """Record the paths of the repository that a test reads without declaring them."""

    def __init__(self, runfiles: Path) -> None:
        self.runfiles = runfiles
        # A declared file links to its file in the repository, as this one does.
        self.repository = Path(__file__).resolve().parents[1]
        self.found: set[str] = set()

    def __call__(self, event: str, args: tuple[Any, ...]) -> None:
        if event not in ("open", "os.listdir", "os.scandir") or not args:
            return
        path = args[0]
        if not isinstance(path, str | Path) or self.repository == self.runfiles:
            return
        full = Path(os.path.abspath(path))
        if not full.is_relative_to(self.repository):
            return
        rel = full.relative_to(self.repository)
        if event == "open" and (self.runfiles / rel).is_file():
            return  # the same file as a declared one
        self.found.add(f"{event} {rel}")


# The version the tests see; kleros.serving writes it into the metadata of an export.
VERSION = "0.0.0+bazel"


def main() -> int:
    """Run pytest on the paths given as arguments and return its exit code."""
    stamp = types.ModuleType("kleros._version")
    stamp.__version__ = VERSION  # type: ignore[attr-defined]
    sys.modules["kleros._version"] = stamp
    # With -c, pytest loads only the conftest.py files below the folder of the settings,
    # bazel/, unless --confcutdir says otherwise.
    args = ["-p", "no:cacheprovider", "-q", "-c", "bazel/pytest_config.toml"]
    args += ["--rootdir", ".", "--confcutdir", "."]
    if "XML_OUTPUT_FILE" in os.environ:
        args.append(f"--junitxml={os.environ['XML_OUTPUT_FILE']}")
    skips = _CollectionSkips()
    plugins: list[object] = [skips]
    if "TEST_TOTAL_SHARDS" in os.environ:
        Path(os.environ["TEST_SHARD_STATUS_FILE"]).touch()
        plugins.append(
            _Shard(int(os.environ["TEST_SHARD_INDEX"]), int(os.environ["TEST_TOTAL_SHARDS"]))
        )
    root = Path.cwd()
    undeclared = _Undeclared(root)
    sys.addaudithook(undeclared)
    code = pytest.main([*args, *sys.argv[1:]], plugins=plugins)
    if undeclared.found:
        print(f"read from the repository, not declared in the target: {sorted(undeclared.found)}")
        return 1
    outside = sorted(
        str(m.__file__)
        for name, m in sys.modules.items()
        if name.split(".")[0] == "kleros"
        and getattr(m, "__file__", None)
        and not Path(str(m.__file__)).absolute().is_relative_to(root)
    )
    if outside:
        print(f"kleros was imported from outside the runfiles at {root}: {outside}")
        return 1
    if code == pytest.ExitCode.NO_TESTS_COLLECTED and (
        "TEST_TOTAL_SHARDS" in os.environ or skips.skipped
    ):
        return 0  # a shard may hold no test of a small file; a file may skip itself
    return int(code)


if __name__ == "__main__":
    sys.exit(main())
