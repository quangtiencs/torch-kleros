# 0025 Evaluation of predictive distributions: `kleros.metrics`

Status: accepted and implemented (2026-12-16). Prototypes in `0025/`.

## 1. Problem

A head is trained by a proper score (NLL or CRPS), but a low score does not say *how* a
predictive distribution is wrong: too narrow, too wide, biased, wrong tails, wrong
dependence between targets. The accepted practice is to check **calibration** (the
predicted probabilities match the frequencies observed) and, among calibrated forecasts,
prefer the **sharpest** ("maximise sharpness subject to calibration", Gneiting,
Balabdaoui and Raftery 2007), and to compare models with **proper scoring rules**
(Gneiting and Raftery 2007). kleros has no tool for either; every gallery script that
checks coverage or reliability writes it by hand (`plot_heavy_tails.py`,
`plot_binary_calibration.py`, `plot_multiclass.py`). SPEC §9.1 already requires `cdf`
"for calibration".

## 2. Scope

In: diagnostics computed from a head, its distribution parameters and held-out targets.
Out: recalibration and conformal prediction (decided 2026-12-16: only metrics now),
stateful accumulators across batches, plotting (no matplotlib in `src/`), serving.

## 3. Proposed API

A new namespace `kleros.metrics` (SPEC §4.0 table grows by one row). Plain functions,
keyword-only after `(head, p, y)`, eager only.

| Function | Returns | Applies to | Source |
|---|---|---|---|
| `pit(head, p, y, *, generator=None)` | `(*batch, *event)` in [0, 1] | every head with `cdf` | Dawid (1984); randomised for atoms: Czado, Gneiting and Held (2009) |
| `coverage(head, p, y, levels)` | `(*batch, *event, len(levels))`, bool | every head with quantiles | central intervals |
| `interval_score(head, p, y, level)` | `(*batch, *event)`, units of `y` | every head with quantiles | Gneiting and Raftery (2007), eq. 43 |
| `quantile_score(head, p, y, qs)` | `(*batch, *event, len(qs))`, units of `y` | every head with quantiles | pinball loss; `2 * mean over a dense grid of qs ≈ crps` |
| `energy_score(head, p, y, *, num_samples=100, generator=None)` | `batch_shape` | every head with `sample` | Gneiting et al. (2008); unbiased (fair) estimator |
| `variogram_score(head, p, y, *, order=0.5, num_samples=100, generator=None)` | `batch_shape` | heads with a vector event | Scheuerer and Hamill (2015) |
| `reliability(head, p, y, *, n_bins=15, binning="uniform", num_resamples=100, generator=None)` | dict of str to Tensor | `IndependentBernoulli`, `IndependentCategorical` (top label), last-layer and ensemble classifiers | Guo et al. (2017); consistency resampling: Bröcker and Smith (2007) |

`reliability` returns `edges`, then `confidence`, `frequency` and `count` per bin, `ece`, and
`ece_reference`: the mean ECE when the targets are drawn from the predicted
distribution itself, i.e. the value a perfectly calibrated model would get on this many
rows (see M3).

The log score and the CRPS stay where they are (`head.nll`, `head.crps`); the user guide
page lists them next to the new functions.

## 4. Decisions proposed

- **D1 Randomised PIT for heads with atoms.** `F(y)` alone is not uniform for counts even
  when the model is correct (M1). `pit` draws `V ~ U(F(y⁻), F(y))`. It needs
  `P(Y < y)`, which the heads did not expose. Decided by the user: a **public** method
  `DistributionHead.cdf_below(p, y)` declared on the base class, so that an author of a
  head (or an agent) sees it next to `cdf`, with the private hook `_cdf_below` that heads
  implement, as for every other method (SPEC §9.14). The default returns `_cdf`, right
  only without atoms. Overridden by the integer heads (`cdf(ceil(y) − 1)`: Bernoulli,
  Poisson, negative binomial, binomial, beta-binomial, discrete Laplace, ordinal), the
  zero heads (hurdle and zero-inflated: the atom at 0 counts only above 0, the base
  family's own atoms through its hook), the censored normal (atoms at both bounds), the
  zero-one-inflated beta (atoms at 0 and 1), the copulas (their marginal) and the
  ensemble average (the mean of its members). The contract test compares it with the
  reference cdf minus the reference mass at the atoms, and with the reference cdf
  elsewhere. The docstring of `DistributionHead` and the user guide say that a custom
  head with atoms must implement the hook.
- **D2 Fair energy score.** With `m` samples, `mean ||X_i − y|| − Σ_{i≠j} ||X_i − X_j|| /
  (2m(m − 1))` is unbiased; dividing by `2m²` is biased upwards by `+6 %` at `m = 10`
  and `+1.5 %` at `m = 50` (M2). Pair sums cost `O(m² · E)` per row; computed in chunks
  of rows.
- **D3 ECE with a reference.** A binned ECE of a perfectly calibrated predictor is far
  from 0 on realistic sizes: 0.017–0.024 at 2,000 rows (M3), about what papers report as
  miscalibration. A bare ECE would mislead, so `reliability` always returns
  `ece_reference` next to it. Rejected: smooth ECE (Błasiok and Nakkiran 2023), which
  needs a bandwidth search; the debiased estimator of Kumar, Liang and Ma (2019), which
  can go negative and is harder to explain than a reference value.
- **D4 Original units, no reduction.** Functions return per-element or per-row values in
  the units of `y`, like `head.crps`; the caller averages, so masks and weights are a
  `mean` over the selected entries, as with any tensor. `y` is checked by the head's own
  shape and support checks (SPEC §6.5).
- **D5 float64 inside.** Metrics are not on the training or serving path; they compute
  in float64 where cancellation matters (pair sums, PIT near 0 and 1) and return the
  dtype of `p`.
- **D6 Right-censored heads.** The PIT of a censored observation is not defined by
  `F(y)`; `pit` raises `ValueError` when an `uncensored` indicator is 0, with the fix
  (index the uncensored rows). A PIT for censored targets is left for later.

## 5. Measurements (prototypes `0025/p*.py`, float64, seed 0)

- **M1 PIT of a correct Poisson model**, 20,000 rows, KS distance to uniform (critical
  value 0.0096): plain `F(y)` 0.741 / 0.228 / 0.074 at rates 0.3 / 3 / 30; randomised
  0.0051 / 0.0058 / 0.0054.
- **M2 Energy score vs closed-form CRPS** (1-D, where they coincide), 4,000 rows, normal
  forecast, targets of sd 1.3. Mean relative bias, fair / biased: `m = 10`: −0.013 /
  +0.063; `m = 50`: −0.0004 / +0.015; `m = 200`: +0.0003 / +0.004. Per-row relative sd
  of the fair estimate: 0.31, 0.14, 0.07, 0.03 at `m` = 10, 50, 200, 1000.
- **M3 Binned ECE of a calibrated predictor** (confidences ~ Beta(1, 4), 50 repeats):

  | rows | uniform, 10 bins | uniform, 15 | equal mass, 10 | equal mass, 15 |
  |---|---|---|---|---|
  | 500 | 0.037 | 0.041 | 0.038 | 0.050 |
  | 2,000 | 0.017 | 0.021 | 0.019 | 0.024 |
  | 10,000 | 0.008 | 0.010 | 0.009 | 0.011 |
  | 100,000 | 0.002 | 0.003 | 0.003 | 0.003 |

## 6. What else changes

SPEC §4.0 row; SPEC §2 and `docs/glossary.rst`: *calibration*, *sharpness*, *proper
scoring rule*, *PIT*; `docs/api/metrics.rst`; a user-guide page "Evaluating predictive
distributions"; a gallery example on real data (see the gallery plan); the hand-written
coverage and reliability code in the gallery replaced by these functions; the skill
(`skills/kleros`) and README ("Training" and "Serving" are followed by "Evaluation");
TECHNIQUES.md rows for randomised PIT, the interval score, the fair energy score, the
variogram score and consistency resampling.

## 7. Decisions of the user (2026-12-16)

- Scope: only these metrics; recalibration, conformal prediction, mutual information
  for ensemble classifiers and a post-hoc Laplace last layer are not part of this record.
- A public namespace `kleros.metrics`.
- D1 as a public `cdf_below` on the base class, documented; D2 to D6 as proposed.
