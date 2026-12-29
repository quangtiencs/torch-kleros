# AGENTS.md — torch-kleros

Probabilistic layers for PyTorch: distribution heads and Bayesian modules, trained with NLL or
the ELBO and served as deterministic ONNX graphs.

**`SPEC.md` holds the standards, `CATALOG.md` what each layer is; both are the
specification. This file says how to work in the repository.**
If code and the specification disagree, the specification wins. If it looks wrong or
unclear, stop and propose the change in the PR description; never change behaviour silently.

## Before a change: what to read

Read the sections of `SPEC.md` that your change touches, whole, not only the rule you came
for. Each rule starts with its ID (`§8.6`); cite rules by ID in commits and reviews.

| Change | `SPEC.md` | Also |
|---|---|---|
| A new head, or a change to one | §4 to §9 (§9.15 to §9.17: entropy and tail risk), §11, §14 | its row in `CATALOG.md`; "Adding a layer" |
| A layer that is not a head (spectral, embeddings, random features, ensemble, nested) | §4, §6, §8, §11, §15 | its entry in `CATALOG.md`; "Adding a layer" |
| A Bayesian module or a last-layer head | §8 to §12 | `CATALOG.md`, "Last-layer heads" and "Bayesian modules" |
| A loss, or `kleros.infer` | §6, §8, §10, §12 | |
| A metric (`kleros.metrics`), or `cdf_below` | §2, §6, §9, §17 | `docs/user_guide/metrics.rst` |
| Export or serving | §8, §14 | |
| `_math/` | §8 | `CATALOG.md`, "Special functions"; rerun the heads it affects ("Adding a layer", step 7) |
| A constraint or the raw layout | §5, §15 | `tests/layers/heads/test_golden_layout.py` first |
| Docs, examples, the skill | §2 | "Documentation" below |

## Scope

- Implement only what the task asks for. Do not add layers, options or helpers on your own.
- Until the first release on PyPI, renames need no aliases or deprecation period, even
  after a git tag such as `v0.1.0`. There is no compatibility code for `torch < 2.14`.

## Repository

Public namespaces follow `SPEC.md` §4.0. Like `torch.nn`, each namespace re-exports names that live
in private files below it, so files can be split without changing import paths. The tree
shows every package and the files that define its structure, not every file.

```
src/kleros/
  __init__.py              # re-exports the namespaces and __version__ only
  py.typed
  _typing.py               # Params, Noise
  _lazy.py                 # lazy namespaces (PEP 562): a file is imported when a name is read
  _version.py              # __version__; under Bazel the tests see a fixed one
  _math/                   # shared ONNX-safe helpers, one module per family; __init__.py
                           # re-exports them lazily
    basic.py · roots.py    # constants, expm1, log1p, ...; bisection, Newton and Halley
    normal.py · gamma.py · beta.py · weibull.py · vonmises.py · rps.py · bessel.py
    student_t.py · expint.py · counts.py
  constraints.py           # kleros.constraints
  layers/                  # kleros.layers
    __init__.py            # re-exports every public layer, lazily (_lazy.py)
    heads/
      _base.py             # DistributionHead, ParamSpec: sizes, layout, standardisation,
                           # bind, sampling, init_bias_
      normal.py            # one file per family
      laplace.py
      lognormal.py
      student_t.py
      mixture_normal.py
    bayesian/
      _base.py             # BayesianModule
    last_layer/            # last-layer heads: a head and a Bayesian module (design 0002)
      _base.py             # whitened Gaussian posterior, its KL, _LastLayerHead
      regression.py        # VariationalRegressionNormal, VariationalRegressionStudentT
      classification.py    # the discriminative and generative classification heads
    spectral/              # drop-in layers with a bounded Lipschitz constant (designs 0006, 0030)
      _base.py             # argument checks, soft normalisation max(1, sigma / coeff)
      linear.py · conv.py · batchnorm.py
      aol.py               # almost-orthogonal layers: a closed-form bound (design 0030)
    embeddings/            # numerical feature embeddings (design 0007, rtdl_num_embeddings)
      _base.py             # argument checks, per-feature linear layer
      linear.py · periodic.py · piecewise_linear.py
    random_features/       # fixed random maps whose inner products estimate a kernel (design 0012)
      fourier.py           # RandomFourierFeatures
    ensemble/              # TabM ensemble backbone (design 0008, tabm)
      _base.py             # argument checks, scalings, BatchEnsemble layer
      tabm.py · linear.py · select.py
    matryoshka/            # nested features: each prefix feeds the next layer (design 0019)
      linear.py            # MatryoshkaLinear
  losses.py                # kleros.losses
  infer.py                 # kleros.infer
  serving.py               # kleros.serving
  metrics.py               # kleros.metrics: calibration diagnostics and proper scores

tests/                     # mirrors src/kleros
  layers/heads/
    cases/                 # one entry per head: constructor kwargs + torch.distributions reference
      __init__.py          # FAMILIES; CASES of every family, or of those KLEROS_CASES names
      _case.py             # the Case record and the references several families share
      normal.py            # one module per family of heads, as in src/kleros/layers
    test_contract.py       # runs every SPEC rule against every head in cases/
    test_golden_layout.py
    test_<family>.py       # only formulas specific to one head
  layers/bayesian/
  layers/last_layer/       # bound, KL, posterior optimum, density, warnings
  layers/spectral/         # test_spectral_*.py, test_aol.py: norm vs the explicit matrix, bound, export
  layers/embeddings/       # formulas vs explicit references, export, rtdl_num_embeddings parity
  layers/random_features/  # the map vs explicit references, kernel error, lengthscale, export
  layers/ensemble/         # members vs explicit MLPs, select_members_, export, tabm parity
  layers/matryoshka/       # every size vs an explicit linear layer, select_size_, export
  test_constraints.py · test_losses.py · test_infer.py · test_serving.py · test_metrics.py
docs/
  conf.py
  index.rst
  glossary.rst             # the terms of SPEC.md §2, for :term: links
  user_guide/              # one page per topic or family (heads, standardisation, Bayesian, serving)
  api/                     # autosummary pages, one per namespace
examples/                  # sphinx-gallery scripts, plot_<topic>.py (each must always run)
skills/kleros/             # Agent Skill for users of the library: SKILL.md + references/
README.md                  # goal, what is implemented, principles, non-goals
TECHNIQUES.md              # the methods from papers and books that the code implements
SPEC.md                    # the rules, each with an ID such as §8.6
CATALOG.md                 # every layer; part of the specification (SPEC §13)
benchmarks/
  evaluate_heads.py        # stability, convergence and inference of every head
  results/head_evaluation.json
MODULE.bazel               # Bazel: each test file a cached target (design 0044)
bazel/
  pytest_main.py           # runs pytest on the files of one target, in its runfiles
  requirements_lock.txt    # the third-party packages of the targets, pinned
tools/
  gen_build.py             # writes the BUILD.bazel files from the imports of each file
  test_durations.py        # the time of each test target, for its shards and timeout
```

- A module becomes a package (`losses.py` → `losses/`) only when it grows; the import path stays.
- `skills/kleros` documents the public API for agents that use the library. A change to a
  public name, argument, behaviour or error message updates it in the same commit.
  `tests/test_skill.py` keeps it honest: it runs every code block, compares each column of
  the head catalog with the code, and raises every error that `errors.md` lists.
- `README.md` summarises the library: its goal, what is implemented and what is not yet,
  its principles and its non-goals. A major change rewrites the parts of it that it affects,
  in the same commit: a head or public name added or removed, a feature implemented
  (strike it from "Not yet implemented"), a new namespace or format, or a change to the
  goal, a principle or a non-goal (`SPEC.md` §1). Rewrite the section so that it reads as
  one text, rather than appending a line. `tests/test_readme.py` keeps it honest: it runs
  the example, compares the head table and the counts with the code, checks
  every `kleros.*` path and the non-goals of `SPEC.md` §1, and fails while "Not yet
  implemented" lists something that exists.
- `SPEC.md` §2 defines the terms for contributors, `docs/glossary.rst` for users, each
  worded for its readers. A term added to or removed from §2, or a definition changed
  there, changes the glossary in the same commit. `tests/test_spec.py` keeps the two
  term lists equal, `CATALOG.md` naming every public layer with its distribution
  parameters, the namespaces (§4.0) equal to the packages, and the tree above pointing
  at files that exist.
- `TECHNIQUES.md` lists the methods from papers and books that the code implements: the
  problem each solves, its source, where it lives and its design record. A change that
  implements such a method adds its row in the same commit, next to the reference in the
  docstring; a method that is removed loses its row. Work that was only compared against
  goes in its last section.
- Mark slow ONNX round-trips with `@pytest.mark.onnx`, `.pt2` round-trips with `@pytest.mark.pt2`
  and AOTInductor compilations with `@pytest.mark.aoti`.
  `tests/conftest.py` runs every test without these marks first, then `.pt2`, ONNX and
  AOTInductor tests, so that `-x` stops on a logic error before the export round-trips,
  which take most of the time. Use `-n auto` for a large selection; for a few tests the
  start of the workers costs more than it saves.
- Bazel runs the same tests with a cache (design 0044): every test file, and every module
  with doctests, is a target that runs again only when a file it reads changes, so after
  a change `bazel test //...` runs the tests that the change can affect, and none twice.
  The `BUILD.bazel` files are written by `python tools/gen_build.py` from the imports of
  each file; run it after adding an import, a file or a test (a pre-commit hook checks
  it). A target sees only the files it declares: a test that reads a file of the
  repository as text, or runs code from text, names it in `EXTRA` of `tools/gen_build.py`,
  and the run fails if it reads one it does not declare. Namespaces import their files
  lazily (`_lazy.py`), so that a name read through `kleros.layers` or `_math` depends on
  its own file only. `test_contract.py` is a target per family of `cases/`
  (`test_contract_beta`), and `test_contract` runs them all. A new test file or family
  runs with the longest timeout until `python tools/test_durations.py`, after its first
  run, records its time in `bazel/test_durations.json`; rerun `gen_build.py` then.

```bash
pip install -e ".[dev]"                 # all extras + scipy, pytest, ruff, mypy, sphinx tools
pre-commit install                      # once per clone: ruff and commit-msg hooks ("Commits")
pytest -q                               # unit tests + doctests, the cheap ones first
pytest -q -n auto -x                    # in parallel, one core per worker; stop at a failure
pytest -q --lf                          # only the tests that failed in the last run
pytest -q -m "not onnx and not pt2 and not aoti"   # skip the export round-trips
ruff check . && ruff format --check .
mypy src/kleros                         # strict = true in pyproject.toml
sphinx-build -W --keep-going -b html docs docs/_build/html   # warnings are errors
python docs/check_gallery_numbers.py    # after sphinx-build: numbers of the prose vs the output
python examples/plot_<topic>.py
python tools/gen_build.py               # after a new import, file or test: rewrite BUILD.bazel
python tools/test_durations.py          # after a new test has run: its shards and timeout
bazel test //...                        # every test, each file cached until its inputs change
bazel test //tests/layers/heads:test_beta   # one test file
bazel test //tests/layers/heads:test_contract_beta   # the contract tests of one family
```

## Rules

The rules most often at stake, in one line each; the text in `SPEC.md` wins.

1. Heads return a plain dict of tensors and keep no hidden state except mode flags
   (SPEC §4.2, §4.3).
2. Constructors are keyword-only (SPEC §4.1). A head declares only `param_specs()`
   (SPEC §5.1, §5.2).
3. Shapes are exact; no implicit right-aligned broadcasting. `mask` is bool, `True` =
   observed (SPEC §6.5, §6.8).
4. Head methods take and return original units. Callers never standardise or transform
   (SPEC §4.5, §7.6).
5. Serving-path methods use ONNX-safe ops only (SPEC §8.8). Training-path code has no
   `.item()` and no Python `if` on tensor values (SPEC §8.6).
6. Use centred formulas, and compute in at least float32 (SPEC §8.1, §8.3).
7. Import optional dependencies lazily, inside functions (SPEC §16.3).
8. Every error says what was expected, what was received, and the exact fix (SPEC §4.7).
9. Docs and examples write `import kleros` (no alias) and full paths such as
   `kleros.layers.IndependentNormal`. They use named variables (`head`, `proj`), never
   `model[-1]`. Use the terms in `SPEC.md` §2 with exactly that meaning; write "distribution
   parameters" for `params`, never a bare "parameters", which means network weights in PyTorch.
10. Every public name has a docstring that follows "Documentation" below.
11. Type hints: mypy passes on `src/kleros` with `strict = true`. Public signatures are fully annotated,
    without `Any`; use the `Params` and `Noise` aliases from `_typing.py`.
12. Ruff settings live in `pyproject.toml`: `line-length = 100`, rules `E, F, I, B, UP, D`. Every
    `# noqa` names the rule and says why.

## Adding a layer

One change contains all of:

1. The code in its own file: `layers/heads/<family>.py`, `layers/bayesian/<name>.py`,
   `layers/last_layer/<task>.py`, `layers/spectral/<name>.py`,
   `layers/embeddings/<name>.py`, `layers/random_features/<name>.py`,
   `layers/ensemble/<name>.py` or `layers/matryoshka/<name>.py`, re-exported from `kleros/layers/__init__.py`.
2. Its entry in `CATALOG.md` (and a new constraint in `SPEC.md` §5, if any).
3. For heads: an entry in `tests/layers/heads/cases/<family>.py`, a new module of which is
   also in `FAMILIES` of `cases/__init__.py` (so the contract and golden layout tests cover
   it), plus `test_<family>.py` for formulas specific to it and its restrictions.
   The contract tests also cover `entropy`, `expected_excess`, `upper_cvar` and `lower_cvar`.
4. A full docstring, its entry in `docs/api/`, and a section in `docs/user_guide/`
   ("Documentation" below). If it implements a method from a paper or a book, a row in
   `TECHNIQUES.md`.
5. For heads: a row in the catalog and in the target table of
   `skills/kleros/references/choosing-a-head.md` (`tests/test_skill.py` checks both), and
   in the head table of `README.md`, with its count (`tests/test_readme.py`).
6. For heads: `entropy` (`has_entropy`, `_entropy`) and the tail risk of `SPEC.md` §9.16
   (`has_cvar`: `_expected_excess`, and `_tail_means` or `_expected_deficit`) wherever a closed
   form exists, each formula in the head's Notes and in the tables of §9.15 and §9.16. Every
   gap goes in §9.17 under one of its four headings (no closed form, not defined, not
   implemented by a recorded decision, no meaning) with its reason; a closed form that exists
   is written, or decided against there, never left for later. Both are columns of the
   skill's catalog (`tests/test_skill.py`).
7. For heads: its evaluation, from `python benchmarks/evaluate_heads.py --only <Head>`, which
   updates `benchmarks/results/head_evaluation.json` and the table of
   `docs/user_guide/evaluation.rst` (`tests/test_evaluation.py` checks both). A verdict other
   than "stable" is explained in the head's Notes. Rerun the heads that a change to shared code
   (`_math/`, a base class, a constraint) affects.

## Documentation

Docs follow scikit-learn and SciPy: every docstring is informative enough to use the object
without reading its code.

**Descriptions follow the code.** A change to a function, a class, a constant, a branch or a
switch point searches for its name in the docstrings of `src/`, `docs/user_guide/`,
`CATALOG.md`, `SPEC.md`, `README.md`, `TECHNIQUES.md` and `skills/kleros`, and fixes in the
same commit every sentence that describes the old code: its formula, method, switch points,
number of terms or steps, and accuracy. A sentence copied from a similar function is checked
against the code it now describes.

**Mathematical claims are checked when written.** A claim that something has or lacks a
closed form, is exact, needs a missing function, or returns NaN or inf cites the design
record, test or measurement (mpmath, a derivation) that shows it, in the same commit. Check
it against `_math` and the head's code before writing it; a claim that cannot be shown is
weakened to what is shown.

**Tooling**

- Sphinx with `numpydoc`, `autodoc`, `autosummary`, `intersphinx` (Python, PyTorch, NumPy),
  `sphinx.ext.mathjax`, `sphinx_gallery` and `sphinx.ext.extlinks` (`:doi:`, `:arxiv:` roles).
- `numpydoc_validation_checks = {"all", "GL01"}` (every check except GL01, because the template
  below puts the summary on the opening line), and ruff's `D` rules with `convention = "numpy"`.
- Doctests run under `pytest`, not `sphinx.ext.doctest`.
- The gallery shows the examples of `FEATURED` in `docs/_gallery_order.py` first, in that
  order, then the others by file name. A new example joins the others unless it is
  added to `FEATURED`.

**Three kinds of pages**, as in scikit-learn

| Kind | Where | Content |
|---|---|---|
| API reference | docstrings → `docs/api/` | What an object does, its arguments, returns, errors and formulas |
| User guide | `docs/user_guide/` | Intuition first, then when to use it, then the math, then references. One or two short code snippets and a figure from the gallery. States costs and limits (for example bisection graph size, the float32 precision floor) |
| Gallery | `examples/plot_*.py` | A complete task that shows why the feature is useful and, where possible, compares it with alternatives (for example Normal vs Student-t on heavy-tailed data) |

**Numbers from runs.** A number that a run produces (a test NLL, an AUROC, a width, a
share, a time) changes with the code, torch and the machine; the prose that quotes it
does not. So:

- In the prose of a gallery example, a result of its own run is a number the example
  prints, with the digits printed or fewer, rounded. Print it if it is not printed. A
  comparison in words ("lower", "the best") holds in the printed output; when the
  difference is within the noise between seeds, say so instead of naming a winner.
- The user guide, `README.md`, `CATALOG.md` and the skill copy no result of a gallery
  example: they say in words what it shows ("far below", "tens of times", "almost every
  test point") and link the example.
- A result of another run (a design record, a paper, other seeds) names its source in
  the same sentence, apart from what the example prints.
- Times are not quoted in prose. Print them, or keep them in a design record, which
  keeps its measurements as they are, with the machine and the torch version.
- Parameters and fixed facts of the data (sizes, noise levels, probability levels,
  shares of the data) are written as they are.

`docs/check_gallery_numbers.py`, run after `sphinx-build`, reports every number with a
decimal point or a percent sign that breaks the first two rules. Parameters, facts and
named sources are listed, each with its reason, in `docs/gallery_numbers_allowed.txt`.
It cannot check integers, comparisons in words, or a number that matches another
printed number by chance: read those.

**Docstring sections**, in numpydoc order, omitting the empty ones: short summary (one line) ·
extended summary · `Read more in the :ref:`User Guide <...>`.` · Parameters · Attributes
(classes) · Returns · Raises · Warns · See Also · Notes · References · Examples.

**Types and shapes**

- Tensors: `Tensor of shape (*batch_shape, *event_shape)`; add `, dtype=bool` when it matters.
- Defaults at the end: `int, default=30`. Explain what `None` means: `default=None`.
- Choices in braces, default first: `{"mean", "sum", "none"}, default="mean"`.
- Containers with `of`: `tuple of float`, `dict of str to Tensor`.
- Arguments sharing type and meaning go on one line: `target_loc, target_scale : ...`.
- Use the terms of `SPEC.md` §2 and link them with `:term:`.

**Section content**

- **Raises**: every error a user can trigger (shape mismatch, invalid level, missing extra), with
  the condition.
- **See Also**: one name per line, `Name : one-line reason to prefer it.`
- **Notes** for a head: the density or mass function as a `.. math::` block, the meaning of each
  distribution parameter, when `mean` / `stddev` exist, how quantiles are computed and how
  accurate they are, whether `rsample` exists, and any extra that is needed.
- **References**: numbered `.. [1]`, cited as `[1]_`, with `:doi:` or `:arxiv:`. No web pages.
- **Examples**: runnable as-is, with all imports. Show shapes or rounded values, never raw random
  output. Use a seed when randomness is involved. Mark `# doctest: +SKIP` only for file output.
- Docstring and `.rst` lines stay under 88 characters, except links and tables.
- Version directives (`.. versionadded::`, `.. versionchanged::`) start with the first release
  on PyPI.

**Template for a head**

```python
class IndependentStudentT(DistributionHead):
    r"""Student's t distribution head with fixed degrees of freedom.

    Maps the network output to the location and scale of an independent
    Student's t distribution for every element of the target. Its heavy
    tails make the fit robust to outliers.

    Read more in the :ref:`User Guide <heads-student-t>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    df : float
        Degrees of freedom :math:`\nu > 0`. Fixed, not learned.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of ``scale``, relative to ``target_scale``.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects.

    Raises
    ------
    ValueError
        If ``df <= 0``.

    See Also
    --------
    IndependentNormal : Lighter tails; the limit as ``df`` goes to infinity.
    IndependentLaplace : Exponential tails, a sharp peak at the median.

    Notes
    -----
    The density of one element is

    .. math::

        p(y) = \frac{\Gamma(\frac{\nu + 1}{2})}
                    {\Gamma(\frac{\nu}{2}) \sqrt{\nu \pi} \, \sigma}
               \left(1 + \frac{1}{\nu}
               \left(\frac{y - \mu}{\sigma}\right)^2\right)^{-\frac{\nu + 1}{2}}

    with :math:`\mu` = ``loc`` and :math:`\sigma` = ``scale``. The mean
    exists for :math:`\nu > 1` and the standard deviation for
    :math:`\nu > 2`. Quantiles are closed form; no extra is needed.
    ``rsample`` is available. ``df`` is fixed, which allows ``df <= 2``
    and keeps a closed-form CRPS; :class:`IndependentStudentTLearnedDf`
    learns it.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentStudentT(event_shape=1, df=4.0)
    >>> head.input_size
    2
    >>> params = head(torch.zeros(8, head.input_size))
    >>> head.log_prob(params, torch.zeros(8, 1)).shape
    torch.Size([8, 1])
    """
```

## Tests

- Every change lands with its tests. The suite and the examples stay green.
- Every number of the error column of the "Special functions" table of `CATALOG.md` has its
  measurement in `tests/test_accuracy_claims.py`, which reads the number from the table. A
  change to `_math/` that moves an error, or a new number in that column, updates both.
- Reference comparisons (`torch.distributions`, scipy): float64, fixed seeds, `rtol=1e-6`.
- float32, ONNX and `init_bias_` round-trips: `rtol=1e-4` plus `atol=1e-5 * max(1, |target_scale|)`.
- Bisection quantiles: test only `q ∈ [1e-4, 1 − 1e-4]`.
- Sampling and Bayesian modules: fix the seed and test sample statistics with a tolerance derived
  from the sample size, never exact values.
- ONNX round-trips use a batch size different from the export example, and include large
  positive and negative raw inputs.
- Layout changes: update `tests/layers/heads/test_golden_layout.py` first, then the code.

## Commits

Messages follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/), in
English:

```
<type>(<scope>)!: <subject>

<body>

<footers>
```

**Type**, one of

| Type | Use for |
|---|---|
| `feat` | A new public name, argument or behaviour |
| `fix` | A bug fix: wrong result, wrong error, crash |
| `perf` | Faster or smaller (including ONNX graph size), same results |
| `refactor` | Code change with no change in behaviour |
| `test` | Tests only |
| `docs` | Docstrings, `docs/`, `examples/`, `SPEC.md`, `CATALOG.md`, `AGENTS.md`, `README` |
| `build` | `pyproject.toml`, dependencies, extras, packaging |
| `ci` | CI configuration |
| `chore` | Anything else that ships no code (tooling, `.gitignore`) |
| `revert` | Reverts a commit; the body names its hash |

**Scope** names the area the change touches. Omit it when the change spans several areas.

| Scope | Covers |
|---|---|
| `heads` | `layers/heads/` |
| `bayesian` | `layers/bayesian/` |
| `last-layer` | `layers/last_layer/` |
| `spectral` | `layers/spectral/` |
| `embeddings` | `layers/embeddings/` |
| `random-features` | `layers/random_features/` |
| `ensemble` | `layers/ensemble/` |
| `matryoshka` | `layers/matryoshka/` |
| `constraints`, `losses`, `infer`, `serving`, `metrics` | The namespace of that name |
| `core` | `__init__.py`, `_lazy.py`, `_math/`, `_typing.py` |
| `spec` | `SPEC.md`, `CATALOG.md` |
| `agents` | `AGENTS.md` |
| `user-guide`, `api`, `gallery` | `docs/user_guide/`, `docs/api/`, `examples/` |
| `skills` | `skills/` |

**Subject**: imperative mood, lower case, no final period, at most 72 characters with the
prefix. Name the object with its public path or family: `feat(heads): add IndependentStudentT`,
`fix(serving): keep the quantile levels exact in metadata`.

**Body** (optional for trivial changes): wrapped at 72 characters, says *why* and what a user
notices, not how. Cite the rules it follows or changes by their IDs, as `SPEC §8.6`.

**Breaking changes**: add `!` after the scope and a `BREAKING CHANGE: <what breaks and how to
migrate>` footer. This applies to every change of the raw layout (SPEC §15, which also needs a
`CHANGELOG.md` entry) and to renamed or removed public names, even before the first release on PyPI.

**Footers**: `Refs: #<issue>` or `Fixes: #<issue>`; `Co-Authored-By:` for co-authors.

**Check**: the `pre-commit` hooks in `.pre-commit-config.yaml` run `ruff check` and
`ruff format --check` on the staged Python files; on a failure, run `ruff format` (or fix
the lint) and stage again. Their `rev` follows the ruff of the dev environment. The
`commit-msg` hook rejects an unknown type or scope and a malformed header. Keep its lists in
sync with the tables above. It does not check the subject's mood, case, length or final
period; review those by hand.

**One commit, one logical change**

- A commit contains its tests and docs, and the suite, ruff, mypy and the docs build pass on
  it. A new layer ("Adding a layer") is one `feat` commit.
- A change to a `SPEC.md` rule lands in the same commit as the code that implements it, typed
  by the code change (`feat`, `fix`, ...). `docs(spec)` is only for wording that changes no
  behaviour.
- Do not mix formatting or unrelated refactors into a `feat` or `fix` commit.

Examples:

```
feat(heads): add IndependentStudentT

Heavy tails make the fit robust to outliers (CATALOG.md). df is fixed,
which allows df <= 2 and keeps a closed-form CRPS.
```

```
feat(heads)!: put loc before scale in the raw layout

BREAKING CHANGE: weights of proj saved before this change load into the
wrong distribution parameters. Retrain, or swap the two output blocks
of proj's weight and bias.
```

## Releases

A release is the commit `build: release X.Y.Z` (`__version__` in `src/kleros/_version.py`
and a `## [X.Y.Z] - <date>` heading under `## [Unreleased]` in `CHANGELOG.md`, nothing
else), an annotated tag `vX.Y.Z` with the message `torch-kleros X.Y.Z`, and the push of
`main`, then of the tag. The tag push runs `.github/workflows/release.yml`, which publishes
to PyPI and cannot be undone. A GitHub release follows, its notes condensed from the
`CHANGELOG.md` section.

**Review before the release commit.** The tests check structure and the bounds of
`tests/test_accuracy_claims.py`; they do not read prose. Read `git log vPREV..HEAD` and
`git diff vPREV..HEAD`, and for each change check that:

1. Every description of a changed name still matches the code ("Descriptions follow the
   code" in "Documentation").
2. Every new or changed number (an error bound, a domain, a count of terms) was measured, and
   the measurement is a test. A bound of `_math/` is in the "Special functions" table of
   `CATALOG.md`.
3. Every new mathematical statement (an inequality, "exact", "unbiased", "at most",
   "equivalent") has a test or a derivation in its design record; otherwise it is weakened
   to what is shown.
4. Every change a user notices has its line under `[Unreleased]` in `CHANGELOG.md`.
5. The tests of everything the diff touches pass, their `onnx`, `pt2` and `aoti` tests
   included, with ruff, mypy and the docs build.
6. After the docs build, `python docs/check_gallery_numbers.py` reports nothing, and every
   comparison in words in the prose of a changed example holds in its printed output
   ("Numbers from runs" in "Documentation").

What the review finds is fixed in commits of its own, before the release commit.
