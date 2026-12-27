# 0044 — Bazel runs the tests, one cached target per file

- **Status**: implemented 2026-12-27; no change to what any test checks
- **Date**: 2026-12-27
- **Follows**: release 0.24.1, whose full suite took close to two hours on a laptop
- **Amends**: `kleros/__init__.py` and every namespace import their files lazily;
  `_math.py` becomes the package `_math/`; `tests/layers/heads/cases.py` becomes the
  package `cases/`; `kleros.serving` finds `_export_constants` by name; `__version__`
  moves to `kleros/_version.py`

## Context

`pytest -q -n auto` ran the 12560 tests of 0.24.1 in 6830 s (Apple M2, 4 performance and
4 efficiency cores, 24 GB; torch 2.15.0, Python 3.14.11): 11749 passed and 811 skipped,
35891 s of CPU in all. Every change ran all of them, though most changes touch one head.
The time is not spread evenly:

| tests | CPU | share |
|---|---|---|
| `tests/layers/heads/test_contract.py` | 33286 s | 92.7% |
| of which ONNX round-trips (`test_onnx_round_trip`) | 25111 s | 70.0% |
| the 232 other files and the doctests | 2605 s | 7.3% |

Per family, the contract tests take 4922 s (Dirichlet), 4877 s (beta), 3792 s (truncated
normal), 3083 s (gamma), 2352 s (zero-one-inflated beta), 1922 s (Kumaraswamy), 1648 s
(Gaussian copula) and less for the others. One ONNX round-trip of the Dirichlet head
takes up to 1614 s by itself.

A build tool that caches test results by the content of their inputs runs again only
the tests whose inputs a change touched. Three facts of the repository kept that from
helping:

1. `import kleros` imported every namespace, and `kleros.layers` every layer, so every
   test read every file.
2. `_math.py` held every special function in one file of 3134 lines that every head imports.
3. `test_contract.py` ran every head of `cases.py`, so it read every head: one change to
   any head ran 92.7% of the suite again.

## D1. Bazel, with one test target per test file

Bazel 9.4.0 (`.bazelversion`), with rules_python 2.5.2, a hermetic Python 3.14 and the
packages of `bazel/requirements_lock.txt` (hashed, universal, from
`bazel/requirements.in`). Every test file is a `py_test`, and so is every module of
`src/kleros` with doctests (`<module>_doctest`). `bazel/pytest_main.py` runs pytest on
the target's files with the settings of pytest in `pyproject.toml`, writes the JUnit
report and takes the target's shard of the tests. No test reads the rest of
`pyproject.toml`, so the genrule `//bazel:pytest_config` cuts out its
`[tool.pytest.ini_options]`, without comment lines and blank lines, and every test
declares that file instead: a change to the dependencies, to the settings of ruff, mypy
or hatch, or to a comment writes the same file again, and Bazel, which keys a test on the
content of its inputs, runs no test again. With `-c`, pytest loads only the
`conftest.py` files below the folder of the settings unless `--confcutdir` says
otherwise; the runner passes the root. `.bazelrc` keeps a disk cache in
`~/.cache/torch-kleros-bazel`, which outlives `bazel clean` and is shared by worktrees.

`tools/gen_build.py` writes every `BUILD.bazel` from the imports of each file: a
`py_library` per module of `src/kleros` and of the test helpers, a `py_test` per test
file, the pip packages each one imports (`torch.onnx` brings `onnx` and `onnxscript`,
which the exporter imports itself), and the files of `EXTRA` for the tests that read the
repository as text (`test_spec`, `test_skill`, `test_readme`, `test_evaluation`). The
doctests depend on what the examples of their docstrings import. A pre-commit hook runs
`gen_build.py --check`.

A target sees only the files it declares, through links in its runfiles. A test that
resolves a link (`Path(__file__).resolve()`) reaches the repository and could read a file
that it does not declare, whose changes its cached result would then miss. The runner
installs an audit hook (PEP 578) that records every file opened and every folder listed
in the repository outside the runfiles, and fails the run if there is one. Four tests
lost their `.resolve()` for this.

**Sharding and time-outs.** `bazel/test_durations.json` keeps, for each target, the total
time of its tests and the time of its slowest test, from the JUnit report of a full run.
A target of more than 90 s gets `min(16, ceil(total / 60))` shards. Its time-out is three
times the time of one shard plus its slowest test, plus 30 s, rounded up to Bazel's
`short` (60 s), `moderate` (300 s), `long` (900 s) or `eternal`: one slow ONNX test
cannot be split across shards. This gives 154 short, 46 moderate, 19 long and 14 eternal
targets. A target that is not in the file, a new test file or a new family of cases, gets
`eternal` and, for a family, four shards (the median family takes 89 s, the costliest
4922 s), until `tools/test_durations.py` writes its times from the JUnit reports of
`bazel-testlogs`; `gen_build.py` turns them into its shards and time-out.

**Collection skips.** A file that skips itself (`pytest.importorskip` at the top, when an
optional package is missing) collects no test, and pytest exits with 5. The runner treats
that as a pass, as plain pytest does for a file among others; so does an empty shard.

## D2. Namespaces import their files lazily (PEP 562)

`kleros`, `kleros.layers`, each package below it and `_math` define `__getattr__` and
`__dir__` from a map `_WHERE` of each public name to the module that defines it
(`kleros/_lazy.py`). A module is imported when one of its names is first read, so a test
that uses `kleros.layers.IndependentBeta` imports `heads/beta.py` and what it imports, not
the other 60 heads. Under `TYPE_CHECKING`, each `__init__` imports every name as before,
for mypy and for editors. `kleros.layers.IndependentBeta` and `from kleros.layers import
IndependentBeta` work as before, and so does `dir()`. `import kleros` no longer imports
every layer; this is in `CHANGELOG.md`. PEP 562 is in Python 3.7 and later; the project needs 3.11.

The map is written out rather than read from the source at import time, which would fail
where only `.pyc` files are installed. `gen_build.py` resolves a name read through a
namespace to its own module with the same map, so the target of a test depends on the
modules it uses.

## D3. `_math.py` becomes `_math/`, one module per family

`basic` (constants, `log1p`, clamps, series sums, `levels_last`), `normal`, `gamma`,
`beta`, `student_t`, `bessel`, `vonmises`, `counts`, `roots`, `rps`, `weibull` and
`expint`. Every function moved as it was; `_math.<name>` keeps working through the map
of D2, and `tests/test_math.py` patches the constants where they now live
(`beta_math.BETAINC_SWITCH`).

## D4. `cases.py` becomes `cases/`, and `test_contract` a target per family

`tests/layers/heads/cases/` has `_case.py` (`Params`, `Case`, the shared references) and
one module per family, named as its head module (`beta.py` for
`kleros.layers.heads.beta`), whose `CASES` are its entries of the old file, in their
order. `FAMILIES` in `cases/__init__.py` lists the modules in the order in which each
family first appears in the old file, and `CASES` and `IDS` join them in that order: the
same 197 test IDs as `cases.py`, grouped by family. The order differs, since the old file
looped over event shapes outside the heads (`IndependentNormal()`, `IndependentLaplace()`,
..., then `IndependentNormal(event_shape=(2,))`); a test that draws from the global random
generator can see other numbers in one process, as `test_crps` does below. With `KLEROS_CASES=beta,gamma` they join only those families; unset, every
family, and a module missing from `FAMILIES` is an error.

`gen_build.py` turns a test file parametrized by `case` at module level
(`pytestmark = pytest.mark.parametrize("case", CASES, ...)`) into one target per family
with `KLEROS_CASES` set, `test_contract_<family>`, which depends on that family's module
only, and a `test_suite` `test_contract` of all of them. A test file that reads `CASES`
otherwise (`test_calibration`, `test_golden_layout`) depends on every family.
`test_contract` compares two heads by class name, not by identity, so that one family's
target does not import the other heads.

## D5. `kleros.serving` finds `_export_constants` by name

The exporters enter `_export_constants` of the sparse GP heads, of
`IndependentStudentTLearnedDf` and of `IndependentStable` (designs 0006, 0013, 0028).
`serving.py` imported the three classes for an `isinstance` test, so every export
depended on `heads/stable.py`, `heads/student_t_learned_df.py` and through them on
`_math/beta.py`, `gamma.py` and `student_t.py`: every contract target ran again after a
change to `betainc`. It now enters `_export_constants` of every module that has one; the
three classes are the only ones that do, so exports are unchanged. Likewise
`levels_last`, a reshape every quantile sampler uses, moved from `_math/counts.py` to
`_math/basic.py`, which every head already imports.

## D6. The tests see a fixed version

`__version__` lived in `kleros/__init__.py`, which every test imports, so the commit of a
release ran all 233 targets again for one changed line (5175 s to 5481 s in the runs
below). A module of its own alone would not help: `kleros.serving` writes the version
into the metadata of every export, so the targets that export (98.7% of the CPU of the
suite) would still read it. So `__version__` moves to `kleros/_version.py`, which hatch
reads for the package, and the tests do not declare that file: `bazel/pytest_main.py` puts a
module of a fixed version, `0.0.0+bazel`, in `sys.modules` before pytest imports kleros,
and `tools/gen_build.py` leaves the file out of every dependency. The two tests that read
the version (`test_serving`, `test_serving_pt2`) compare the metadata of an export with
`kleros.__version__`, not with a number, so they hold with either; pytest outside Bazel,
the docs and the package see the real one. Two tests still declare it: `test_spec`, which
reads the files of `src/kleros` as text, and `test_stable`, whose
`test_kleros_needs_no_numpy` imports kleros in a new Python process, where the runner's
module is not; `gen_build.py` gives the file to every test that starts Python
(`sys.executable`). With the version changed, `test_spec` alone ran again among the
targets tried (8.5 s), and `bazel query 'rdeps(//..., //src/kleros:_version.py)'` names
these two tests only; `test_stable` takes 139 s of CPU in three shards.

## Measurements

Same machine, torch and Python as above; `bazel test //... --keep_going`, at most 8
tests at once (one per core).

**The tests are the same.** The JUnit reports of the pytest run and of the Bazel run hold
the same 12560 test cases, with the same IDs and the same outcomes, except two (below).

| run | wall time | targets run |
|---|---|---|
| pytest `-n auto` | 6830 s | — |
| Bazel, empty cache | 5175 s (critical path 2844 s) | 233 of 233 |
| Bazel, after a change to `_math/basic.py` and `serving.py` | 5481 s | 228 of 233 |
| Bazel, nothing changed | 0.5 s | 0 of 232 |
| Bazel, a comment added to `heads/laplace.py` | 425 s | 32 of 232 |
| Bazel, the same comment taken out | 1.2 s | 0 of 232 |
| Bazel, a line added to `docs/user_guide/heads.rst` | 4.1 s | 1 of 232 |
| Bazel, the same line taken out | 0.4 s | 0 of 232 |
| Bazel, a comment added to `heads/beta.py` | 2682 s (critical path 2248 s) | 43 of 232 |
| Bazel, the same comment taken out | 2.0 s | 0 of 232 |
| Bazel, after the tests read `//bazel:pytest_config` | 5369 s (critical path 3131 s) | 230 of 233 |
| Bazel, a comment added at the end of `pyproject.toml`, comments kept | 5008 s | 232 of 232 |
| Bazel, the same comment taken out | 7.0 s | 0 of 232 |

The runs of 232 targets leave out `test_crps`, which fails (below) and so is never cached.
Taking a change out costs a second or two: the results of the old content are still in
the cache. `heads/laplace.py` is near the median of the heads (6.0% of the CPU, below);
`heads/beta.py` is among the costliest: the Dirichlet, beta-binomial, power spherical and
zero-one-inflated beta heads build on it, and the contract tests of the beta, Dirichlet
and zero-one-inflated beta families hold single ONNX round-trips of 1423 s, 1614 s and
1169 s, which no shard can split.

The settings of pytest are the last section of `pyproject.toml`, so a comment added at
the end of the file falls into them: while the genrule kept comment lines, that ran every
target (above). It drops them now. With three targets cached, a comment added at the end
of the file and a comment added to a setting of ruff ran none of them (0.15 s), and the
genrule wrote the same bytes.

**What a change runs again**, as a share of the 35891 s of CPU of the suite (from
`bazel query 'rdeps(//..., <file>)'` and the times of the pytest run), before and after
D5:

| file changed | targets | share before D5 | share |
|---|---|---|---|
| the median file of `layers/heads/` (71 files) | — | — | 6.0% |
| three files of `layers/heads/` in four, at most | — | — | 10.5% |
| nine files of `layers/heads/` in ten, at most | — | — | 19.0% |
| `heads/beta.py` | 44 | 40.5% | 40.5% |
| `_math/student_t.py` | 61 | 99.4% | 12.4% |
| `_math/counts.py` | 44 | 84.6% | 17.0% |
| `_math/beta.py` | 87 | 99.5% | 54.0% |
| `_math/gamma.py` | 116 | 99.5% | 81.0% |
| `_math/normal.py` | 186 | 100% | 97.7% |
| `_math/basic.py`, `heads/_base.py`, `constraints.py` | 217–228 | 100% | 99.9–100% |

Before the split, every change to `_math.py`, to any head or to `cases.py` was 100%.

**Saved models load across the change.** No class moved: a pickled head records the
same 66 paths of classes (`kleros.layers.heads.beta.IndependentBeta`, ...) before and
after, and none in `kleros._math`. Each of the 197 heads of `cases/`, saved with
`torch.save` by 0.24.1, loads with this change and gives the same outputs bit for bit,
and the other way round; so do the `.pt2` programs of `export_pt2` of the normal, beta
and learned-df Student's t heads, with and without `aoti=True`. A `.pt2` holds no Python
class: `torch.export.load` and `torch._inductor.aoti_load_package` read it without
kleros installed.

**Two outcomes differ.** `test_crps_at_large_raw_values` of the negative binomial and the
zero-inflated negative binomial heads pass under xdist and fail in one process, on `main`
as well: the test draws its target from the global random generator, so its value
depends on the tests that ran before it in the same process. Bisected to a32bf39 (the
continued fraction of `betainc`); it is a fault of 0.24.1, not of this change, fixed
since on its own (design 0043, addendum). In the run after the tests read `//bazel:pytest_config`, which holds
the same 12560 IDs, only the zero-inflated one failed.

## Limits

- A failed test is not cached: `bazel test //...` runs it again every time.
- Under Bazel the tests see the version `0.0.0+bazel` (D6): a test that compares the
  version with a fixed number, or with the changelog, holds only outside Bazel.
- A change to the settings of pytest in `pyproject.toml`, other than to a comment or a
  blank line, runs every target.
- `heads/_base.py`, `constraints.py` and `_math/basic.py` are read by every head, and
  `heads/_base.py` imports `LinearEnsemble` and `MatryoshkaLinear` for `init_bias_`; a
  change to any of them runs every target. So do `cases/_case.py` and
  `test_contract.py` for the contract targets.
- `test_calibration` reads every family, so a change to any head runs it again.
- One ONNX round-trip of the Dirichlet head takes up to 27 minutes; its target cannot
  finish sooner, whatever the shards.
- `bazel/test_durations.json` is measured on one machine. A slower one may need longer
  time-outs: `--test_timeout` overrides them.
- The cache keys on the content of the declared files and of the lock file, with a fixed
  environment (`--incompatible_strict_action_env`); it does not see the machine, so a
  result cached on one CPU is reused on another of the same platform.
- `pytest` runs the same tests as before, without Bazel.
