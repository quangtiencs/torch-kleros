"""Write ``bazel/test_durations.json`` from the JUnit reports of the last ``bazel test``.

``tools/gen_build.py`` reads the file to give each test target its shards and its timeout
(design 0044). A target that is not in it, such as a new test file or a new family of
cases, gets the longest timeout until it is measured. After its first run::

    bazel test //tests/layers/heads:test_contract_<family>   # or //... for every target
    python tools/test_durations.py      # its times, from bazel-testlogs
    python tools/gen_build.py           # its shards and timeout

Each key is a test file, with ``[family]`` for the target of one family of cases, or a
module of ``src/kleros`` with doctests; its value the time of all its tests and of the
slowest one, in seconds. Targets without a report keep their times; a target that timed
out keeps them too, since its report misses the tests that did not run. Keys of files
that no longer exist are dropped.

Usage::

    python tools/test_durations.py            # update bazel/test_durations.json
    python tools/test_durations.py --check    # print the changes, write nothing
"""

import argparse
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DURATIONS = ROOT / "bazel" / "test_durations.json"


def _testlogs() -> Path:
    link = ROOT / "bazel-testlogs"
    if link.exists():
        return link
    out = subprocess.run(
        ["bazel", "info", "bazel-testlogs"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return Path(out.stdout.strip())


def _key(package: str, name: str) -> str | None:
    """Return the key of the target ``//package:name``, or None if it is not a test file."""
    if name.endswith("_doctest"):
        module = f"{package}/{name.removesuffix('_doctest')}.py"
        return module if (ROOT / module).exists() else None
    if (ROOT / package / f"{name}.py").exists():
        return f"{package}/{name}.py"
    # One family of a test file that gen_build splits: test_contract_beta.
    for stem in sorted((p.stem for p in (ROOT / package).glob("test_*.py")), key=len)[::-1]:
        if name.startswith(stem + "_"):
            return f"{package}/{stem}.py[{name.removeprefix(stem + '_')}]"
    return None


def _measure(testlogs: Path) -> tuple[dict[str, list[float]], list[str]]:
    """Return the times of every target with a report, and the targets that timed out."""
    totals: dict[str, list[float]] = {}
    timed_out = []
    for report in sorted(testlogs.rglob("test.xml")):
        folder = report.parent
        target = folder.parent if folder.name.startswith("shard_") else folder
        rel = target.relative_to(testlogs)
        key = _key(str(rel.parent), rel.name)
        if key is None:
            continue
        log = folder / "test.log"
        if log.exists() and "-- Test timed out at" in log.read_text(errors="replace"):
            timed_out.append(key)
            continue
        times = [float(c.get("time", 0)) for c in ET.parse(report).getroot().iter("testcase")]
        total, slowest = totals.setdefault(key, [0.0, 0.0])
        totals[key] = [total + sum(times), max([slowest, *times])]
    for key in timed_out:
        totals.pop(key, None)
    return totals, sorted(set(timed_out))


def _exists(key: str) -> bool:
    return (ROOT / key.split("[")[0]).exists()


def _dump(durations: dict[str, list[float]]) -> str:
    rows = [f'  "{k}": [{v[0]:.1f}, {v[1]:.1f}]' for k, v in sorted(durations.items())]
    return "{\n" + ",\n".join(rows) + "\n}\n"


def main() -> int:
    """Update ``bazel/test_durations.json``, or with ``--check`` print what would change."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="print the changes only")
    check = parser.parse_args().check
    old = json.loads(DURATIONS.read_text()) if DURATIONS.exists() else {}
    measured, timed_out = _measure(_testlogs())
    new = {k: v for k, v in old.items() if _exists(k)}
    new.update({k: [round(v[0], 1), round(v[1], 1)] for k, v in measured.items()})
    for key in sorted(set(old) | set(new)):
        before, after = old.get(key), new.get(key)
        if before != after:
            print(f"{key}: {before} -> {after}")
    for key in timed_out:
        print(f"{key}: timed out, times kept; run it with --test_timeout=3600 to measure it")
    if not check:
        DURATIONS.write_text(_dump(new))
    return 0


if __name__ == "__main__":
    sys.exit(main())
