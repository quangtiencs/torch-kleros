# 0034 — Calibration after training: one method, four maps

- **Status**: accepted, implemented
- **Date**: proposed and accepted 2026-12-22; D9 added the same day
- **Source**: temperature, Platt and vector scaling as in Guo, Pleiss, Sun and Weinberger
  [1] (Platt scaling from Platt [2]); σ-scaling as in Laves, Ihler, Fast, Kahrs and
  Ortmaier [3]. No code is taken from another library
- **Amends**: `SPEC.md` §11.11; design 0029, whose "Not in this design" listed Platt and
  vector scaling, and whose public `fit_temperature_` this design removes

Design 0029 recalibrates the Bernoulli and categorical heads by one temperature. Two gaps
remained: on rare events a temperature cannot move the base rate (0029, D6, measured
there), and the regression heads had no recalibration at all, although a network that
overfits is as overconfident about a scale as about a probability.

The user asked (2026-12-22) to reopen 0029 with σ-scaling for regression heads and Platt and
vector scaling for the classifiers, behind one public method instead of one method per map.

## Decisions

- **D1 — One public method, `head.fit_calibration_(raw, y, mask=None, *, method=None,
  target_loc=None, target_scale=None, **known)`.** `method=None` picks the head's default,
  the first of `head.calibration_methods`. `fit_temperature_` is removed without an alias
  (a breaking change). Each head fits its maps in the private `_fit_calibration`: the base
  class σ-scaling, the label heads the other three. The keywords after `method` are those of
  `forward`, so a
  head that needs a known value (the censoring indicator of a right-censored head) or
  per-row statistics fits on the same rows it serves.
- **D2 — No method to set the values by hand.** Choosing the map is `method=`; the values
  come from a fit, and `load_state_dict` moves them to another head. `temperature=` stays a
  constructor argument, as in 0029. A setter for every buffer would add as many public
  arguments as there are maps, which is the surface this design removes.
- **D3 — The maps.**

  | `method` | Heads | Map | Buffers |
  |---|---|---|---|
  | `"temperature"` (default) | Bernoulli, categorical | `ℓ / T` | `temperature`, shape `()` |
  | `"platt"` | Bernoulli | `a ℓ + b` per element | `logit_scale`, `logit_bias`, shape `event_shape` |
  | `"vector"` | categorical | `a_k ℓ_k + b_k` per element and class | `logit_scale`, `logit_bias`, shape `(*event_shape, K)` |
  | `"sigma"` (default) | every head with a location and a scale role | each distribution parameter of role scale times `s` | `calibration_scale`, shape `event_shape` |

  `ℓ` are the logits at temperature 1 (after the link of the Bernoulli head). The served
  logits are `(a / T) ℓ + b` in every case; a fit sets the buffers of its own map and resets
  the others to the identity (`T = 1`, `a = 1`, `b = 0`), so the head holds one map at a
  time and two fits in a row give the same values.
- **D4 — σ-scaling multiplies the standardisation.** The role scale already multiplies by
  `target_scale` (§7); σ-scaling multiplies by `target_scale * calibration_scale`, and
  `init_bias_` divides by the same product, as it inverts the temperature (0029). The
  location is unchanged, every scale-role distribution parameter grows by the same factor,
  and the head's own other distribution parameters (a shape, a mixture weight, a gate) do
  not change. For a location-scale family this is the scale of the predictive
  distribution; for a mixture it widens each component around its own location, not the
  spread between them; for the spline quantile head it scales every knot's distance to
  `loc`; for the log-normal heads it acts on log `y`. Scale-only heads (gamma, Poisson,
  Weibull, ...) have none: there, multiplying the scale moves the mean.
- **D5 — One `s` per element; one per vector for joint heads.** Each element of
  `event_shape` gets its own `s`, fitted alone, as each output of a multi-output network is
  calibrated alone. A joint head (multivariate normal and Student's t, the copulas, the
  diagonal mixture of multivariate normals) gets one `s` per vector, since its NLL does not
  split by element; the buffer still has shape `event_shape`, constant along the vector.
- **D6 — The fits, in float64, never on the current calibration.**
  - Temperature: unchanged from 0029 (Newton on `1 / T`, safeguarded by bisection).
  - Platt and vector: the NLL is convex in `(a, b)` (a logistic or multinomial regression
    on the fixed features `ℓ`). Newton's method from `a = 1, b = 0`, every problem at once,
    with a backtracking line search, until each step moves every parameter by less than
    `1e-12 (1 + |θ|)`; at most 100 steps. For the categorical head the last `b_k` is held at
    0 during the fit (the softmax ignores a common shift) and `b` is centred afterwards.
  - σ: the NLL of a scale family is not convex in `log s` in general (a mixture). A grid of
    `log s` over `[log 10⁻³, log 10³]` in 111 equal steps of about 1/8 finds the best grid
    point for every problem at once; golden-section search then refines within one grid
    step on each side until the interval is below `10⁻¹⁰`. Every evaluation is one
    `log_prob` over the held-out rows, about 160 in all (112 grid points, two to start the
    search and about 45 steps of it). On a flat minimum the rounding of the NLL limits the
    factor to about `10⁻⁸` relative (1.1e-8 against the closed form of the normal head in
    `test_calibration.py`, which allows 5e-8).

  The fits take the raw output, so they do not depend on the current buffers (0029, D4).
- **D7 — Errors.** As in 0029, plus: a Platt element whose observed targets are all 0 or
  all 1, or a vector-scaling class never observed for an element (its bias would go to
  `-inf`); a fitted `a ≤ 0` (the logits of that element or class predict the opposite of
  the targets, so the fit would reverse their order); Newton not converged in 100 steps,
  which on a convex problem means the logits separate the targets; for σ, the best `s` at
  an end of the grid (the predicted scale is off by more than a factor of 1000), or an
  element without an observed target. A head without a map raises `NotImplementedError`.
- **D8 — Saved models.** The new buffers are in the `state_dict`. A `state_dict` saved
  before them still loads: a pre-hook fills the missing buffers with the identity. The
  exported graphs freeze them as constants (the products `target_scale * calibration_scale`
  and `logit_scale / T` are of constants); the metadata records `temperature` only, as it
  records no tensor buffer (§14.10).
- **D9 — The fit runs on the CPU, whatever the device of the head.** MPS has no float64,
  so a fit on the device of the head failed there. A head with a parameter or a buffer off
  the CPU fits a deep copy of itself moved to the CPU, with `raw`, `y`, `mask` and the
  keywords of `forward` moved too, and copies the fitted calibration buffers back into its
  own, which keep their device and dtype. One code path for every device, with the same
  result on each, rather than a test of which devices have float64, which would become
  dead code once MPS gains it; the regression last-layer heads accumulate their
  statistics on the CPU in the same way (§11.7). There is no `device=` argument (see "Not
  in this design"). The fit is small: the CPU takes a fraction of a second for ten thousand
  held-out rows (measured below). The time on a CUDA device was not measured.

## Measurements

`examples/plot_binary_calibration.py` (the network and data of design 0029), seed 0:

| Task | Map | Fitted | Test NLL | ECE (`ece_reference`) |
|---|---|---|---|---|
| balanced classes | none | | 0.3890 | 0.0435 (0.0041) |
| | temperature | `T` = 1.60 | 0.3631 | 0.0167 (0.0055) |
| | Platt | `a` = 0.62, `b` = +0.03 | 0.3633 | 0.0182 (0.0055) |
| rare events, base rate 0.08 | none | | 0.2742 | 0.0270 (0.0024) |
| | temperature | `T` = 2.35 | 0.2357 | 0.0538 (0.0038) |
| | Platt | `a` = 0.22, `b` = −1.10 | 0.2148 | 0.0303 (0.0037) |

On rare events the intercept recovers most of what the temperature loses (D6 of 0029), but
not all: the ECE stays above that of the network before the fit.

`examples/plot_regression_calibration.py` (an `IndependentNormal` head trained 6,000
full-batch steps on 150 rows, σ fitted on 2,000 held-out rows, 20,000 test rows), seed 0:

| Model | Test NLL | Coverage at 50 / 80 / 90 / 95 % |
|---|---|---|
| overfitted | 1.881 | 0.395 / 0.643 / 0.744 / 0.807 |
| overfitted + σ-scaling (`s` = 2.12) | 0.883 | 0.688 / 0.896 / 0.935 / 0.953 |
| early stopping (step 1273) | 0.470 | 0.495 / 0.793 / 0.889 / 0.938 |

σ-scaling halves the NLL and repairs the wide intervals, but over-covers the narrow ones:
the standardised errors of the overfitted network are heavier-tailed than a normal, which
one factor cannot fix.

Time of one `fit_calibration_` on the CPU (Apple M2, 4 threads, torch 2.15.0, 2026-12-22),
after one warm-up fit:

| Head | Map | 10,000 rows | 100,000 rows | 1,000,000 rows |
|---|---|---|---|---|
| `IndependentNormal(event_shape=1)` | sigma | 0.017 s | 0.078 s | 0.62 s |
| `IndependentNormal(event_shape=10)` | sigma | 0.083 s | 0.68 s | |
| `IndependentMixtureNormal(event_shape=1, num_components=5)` | sigma | 0.097 s | 0.59 s | |
| `IndependentStudentT(event_shape=1, df=4)` | sigma | 0.023 s | 0.10 s | |
| `IndependentBernoulli(event_shape=1)` | Platt | 0.004 s | 0.014 s | 0.12 s |
| `IndependentCategorical(num_categories=10)` | vector | 0.022 s | 0.12 s | |
| `IndependentCategorical(num_categories=100)` | vector | 0.16 s | 1.5 s | |

The time grows about linearly with the number of entries. `IndependentStable`, whose
density is a numerical integral, is the exception: about 90 s for one fit of 2,000 rows
of `event_shape=(2, 3)` (the device test of `test_calibration.py`, same machine).

## Not in this design

A `device=` argument for the fit: its only working value today is the CPU, it would
expose an internal detail of the fit, and adding a keyword with a default later is not a
breaking change, while removing one is.

Isotonic regression and matrix scaling; quantile recalibration of the regression heads
(Kuleshov et al.), which needs a map of the PIT and breaks the closed forms of the heads;
the scale-only heads, `EnsembleAverageDistribution`, the ordinal head and the last-layer
classification heads.

## References

1. Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration of modern
   neural networks. ICML 2017, 1321–1330. arXiv:1706.04599.
2. Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to
   regularized likelihood methods. In Advances in Large Margin Classifiers, 61–74.
3. Laves, M.-H., Ihler, S., Fast, J. F., Kahrs, L. A. and Ortmaier, T. (2020). Well-calibrated
   regression uncertainty in medical imaging with deep learning. MIDL 2020, PMLR 121,
   393–412.
