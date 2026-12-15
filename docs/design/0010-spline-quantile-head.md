# 0010 — A spline quantile function head, trained with the CRPS

- **Status**: accepted
- **Prototypes**: measured (appendices A, B and C, code in `0010/`); the library in
  "As implemented"
- **Date**: proposed and accepted 2026-12-07
- **Source**: Gasthaus et al. [1] and Park et al. [2]. Their implementations in GluonTS
  (`gluonts.torch.distributions.PiecewiseLinear` and `ISQF`, Apache License 2.0) were read,
  not run; no code is taken from them
- **Amends**: `SPEC.md` §4.0 (namespaces), §9 (head methods), §10 (training), §13
  (catalog)

Every head of kleros fixes a family, and a family fixes the shapes a conditional
distribution can take. When the true shape is outside the family, the quantiles are biased
however long the network trains: on skewed noise `IndependentNormal` misses the central
quantiles by 0.14 of the interquartile range, and on a bimodal target
`IndependentJohnsonSU` misses them by 0.15 (appendix B). A mixture removes the restriction
and loses the closed-form quantile: `IndependentMixtureNormal(num_components=3)` serves
three quantiles from a graph of 454 nodes, with 30 bisection steps (appendix C).

A spline quantile function [1] models the quantile function itself, as an increasing
piecewise-linear function of the level. It assumes no family, its quantiles are closed
form and cannot cross, and so are its cdf, mean, standard deviation and samples. Its
density is piecewise constant, so it is not trained by maximum likelihood but with the
continuous ranked probability score (CRPS) [3], a proper scoring rule that has a closed
form for this function.

Goal: one head, `IndependentSplineQuantile`, that follows the contract of `SPEC.md` §9, and
the loss that trains it, `kleros.losses.CRPSLoss`.

## The distribution

With levels `0 < a_1 < … < a_K < 1`, knots `k_1 < … < k_K` and tail scales `s_l, s_r > 0`:

```
Q(a) = k_1 + s_l · log(a / a_1)                                a < a_1
Q(a) = k_i + (k_{i+1} − k_i) · (a − a_i) / (a_{i+1} − a_i)     a_i ≤ a ≤ a_{i+1}
Q(a) = k_K − s_r · log((1 − a) / (1 − a_K))                    a > a_K
```

Between the outer levels the density is constant on each piece,
`(a_{i+1} − a_i) / (k_{i+1} − k_i)`; beyond them it is exponential, with its own scale on
each side. The support is the real line and the log density is finite everywhere.

## Decisions

- **D1 — Fixed levels, predicted knots, exponential tails.** The levels are constants of
  the head. The network predicts the knot at the level nearest to 0.5, the positive gaps
  between consecutive knots, and the two tail scales: `K + 2` raw values per element. This
  is the incremental quantile function of [2] with one linear piece per interval. Against
  learned levels (the parameterisation of [1] and of GluonTS's `PiecewiseLinear`: softmax
  spacings and a slope per piece, no tails), 19 knots against 9 pieces, 21 and 19 raw
  values, on the five tasks of appendix B:

  | | normal | skewed | heavy tails | bimodal 0.3 | bimodal 0.36 |
  |---|---|---|---|---|---|
  | central quantiles, fixed levels | 0.045 | 0.053 | 0.058 | 0.017 | 0.013 |
  | central quantiles, learned levels | 0.055 | 0.064 | 0.074 | 0.023 | 0.017 |
  | 1 % and 99 % quantiles, fixed | 0.074 | 0.081 | 0.210 | 0.019 | 0.017 |
  | 1 % and 99 % quantiles, learned | 0.229 | 0.218 | 0.563 | 0.067 | 0.066 |
  | central after 250 steps, fixed | 0.063 | 0.059 | 0.075 | 0.025 | 0.021 |
  | central after 250 steps, learned | 0.074 | 0.081 | 0.078 | 0.080 | 0.047 |

  - Without tails the support is bounded: the log density of some test target is `−inf`
    on every task.
  - The piece of a served level is known when the graph is built, so a quantile costs one
    multiplication and two additions (D7). With learned levels it is a comparison with
    every knot in the graph.
  - With few knots, learned levels have one advantage: they move to a jump of the quantile
    function, where a fixed piece smears it. On the 0.3 / 0.7 bimodal task 5 learned
    pieces reach 0.029 and 9 fixed knots 0.059 or 0.027, depending on where the knots
    fall. With 19 knots the difference is gone, which is one reason for the default of D3.
- **D2 — Parameters are the anchor and the gaps, never the knots.** Distribution
  parameters: `loc` (`event_shape`, `real`, role `location`), `gaps`
  (`(*event_shape, K − 1)`, `positive`, role `scale`), `left_scale` and `right_scale`
  (`event_shape`, `positive`, role `scale`). Every formula works with `y − loc` and the
  offsets of the knots from `loc`, which are cumulative sums of the gaps. The first
  prototype passed the knots and took their differences: in float32 two knots a gap of
  `min_positive` apart round to the same number, and the CRPS was `0/0` for 0.35 % of
  random rows at raw values of scale 10 and 3.4 % at scale 30 (A3); with
  `target_loc = 250000` its relative error was 4e-2 against 3e-7 (A4). The knots are
  `head.quantiles(params, head.levels)`.
- **D3 — Levels.** `num_knots=19` by default, odd so that the median is a knot and `loc`
  is the median, at the levels `a_i = i / (K + 1)`: 0.05, 0.10, …, 0.95, the same
  probability in every piece and in each tail. `levels=` takes any increasing tuple in
  (0, 1) instead. Measured (B):
  - 19 knots against 9, both at levels even in the normal score between 0.01 and 0.99:
    equal within the spread of the seeds on the three unimodal tasks (0.046 and 0.047,
    0.048 and 0.046, 0.058 and 0.055), lower on the bimodal ones (0.029 against 0.059,
    0.014 against 0.020). 5 knots lose the extreme quantiles (0.23 to 0.85 against 0.09 to
    0.32 on the unimodal tasks).
  - Levels `i / 20` against levels even in the normal score, 19 knots: the 1 % and 99 %
    quantiles are better on every task (0.076, 0.087, 0.247, 0.019, 0.017 against 0.086,
    0.113, 0.283, 0.020, 0.019); the central ones are within the spread of the seeds on
    the unimodal tasks (0.049, 0.049, 0.064 against 0.046, 0.048, 0.058) and lower on the
    0.3 / 0.7 bimodal one (0.017 against 0.029). A piece that is linear in the level fits
    badly far out, where the quantile function bends; the exponential tail, linear in the
    log of the level, fits better from 0.05 than pieces do from 0.01.
- **D4 — CRPS in closed form, as a sum of non-negative terms.** With `F` the cdf,
  `CRPS(F, y) = ∫ (F(x) − 1{x ≥ y})² dx`. Each piece is split at `y` clamped into it,
  `t = clamp((y − k_i) / g_i, 0, 1)` and `f = a_i + (a_{i+1} − a_i) t`, and contributes

  ```
  g_i · t · (a_i² + a_i f + f²) / 3
  + g_i · (1 − t) · ((1 − f)² + (1 − f)(1 − a_{i+1}) + (1 − a_{i+1})²) / 3
  ```

  A tail contributes `a_1² s_l / 2 + d − 2 a_1 s_l (1 − exp(−d / s_l))`, with `d ≥ 0` the
  distance of `y` beyond the outer knot (and the mirror on the right). No branch and no
  division by a slope other than the floored gap. Against quadrature in float64: 1.6e-14
  relative (A1); against the formula of GluonTS, which is written in the level and needs
  the cdf of `y` first: 1.6e-14 on learned levels (A6); float32 against float64: 5e-6
  (A3). Its gradient in raw is bounded by 1 at any raw value, where the gradient of the
  NLL of the same head reaches 6e10 (A5).
- **D5 — Trained with `CRPSLoss`, not with `NLLLoss`.** Maximum likelihood fails for this
  head: with the NLL, the 90 % interval covers 0.2 % to 4 % of the test targets on the
  four tasks where it was tried, and the central quantiles are off by 0.66 to 0.90 (B).
  The density is piecewise constant, so the gradient of one term only narrows the piece
  that holds `y`; the effect of moving a knot past a target has no gradient.
  `kleros.losses.NLLLoss` therefore raises `TypeError` for the head and names `CRPSLoss`,
  as it does for last-layer heads and `ELBOLoss` (§10). `log_prob` and `nll` stay, for
  evaluation.
- **D6 — `kleros.losses.CRPSLoss(head, reduction="mean", validate=True)`.** The same
  masks, weights, reductions and checks as `NLLLoss`, on the per-element
  `head.crps(params, y)`, a new head method (§9) with the flag `has_crps`, as
  `kl_divergence` and `has_kl`. Only this head has it in this change; for another head the
  loss raises `NotImplementedError`. `head.crps` is in original units. The loss divides
  each element by the head's `target_scale`: the CRPS has the units of `y`, so a sum over
  elements in original units is dominated by the element with the largest unit, which the
  NLL avoids by construction (Q2).
- **D7 — Head methods**, all closed form and ONNX-safe:

  | Method | Form |
  |---|---|
  | `quantile(s)` | the piece of each served level is found in Python: `loc + offset_i + gaps_i · share`, or a tail with the logarithm of a constant. Accuracy tier "exact" |
  | `cdf` | the left tail, the clamped share of every piece, the right tail, summed; no branch |
  | `log_prob` | a table of `K + 1` values (two tails, `K − 1` pieces), indexed by the number of knots below `y` (`gather`) |
  | `mean` | `loc` plus a weighted sum of offsets |
  | `stddev` | a sum of non-negative terms around the mean: per piece `(a_{i+1} − a_i)(u² + uv + v²) / 3` with `u, v` the ends minus the mean; per tail `a_1 ((k_1 − s_l − mean)² + s_l²)` |
  | `transform_noise` | `u ~ U(0, 1)`; `Q(u)` with clamped shares, no branch. `rsample` exists |
  | `safe_value` | `loc` |
  | `to_torch`, `kl_divergence` | `NotImplementedError`: torch has no such distribution, and there is no closed form |

  Round trip `Q(F(Q(u)))` in float32: 2e-6 of the standard deviation at raw values of
  scale 1, 1e-4 at scale 10 (A2). In float64 the mean matches quadrature to 6e-15 of the
  standard deviation and the variance to 2e-13 (A1). With `target_loc = 250000` in
  float32 the standard deviation keeps 1.5e-7; the uncentred `E[y²] − mean²` is wrong by
  a factor of hundreds (A4).
- **D8 — Cost** (C, one thread). The graph has 80 nodes whatever the number of knots
  (`IndependentJohnsonSU` 72, `IndependentMixtureNormal(3)` 454). One row takes 18 µs in
  onnxruntime (16 µs and 93 µs). The mean and the standard deviation sum over the pieces,
  so a large batch costs in proportion to `K`: 4096 rows take 1.14 ms with 19 knots
  (0.23 ms and 24 ms). The raw size is 21 per element, against 4 and 9.
- **D9 — Limits**, stated in the docstring and the user guide:
  - On data that a family fits, the family is at least as good: on normal noise the
    central quantiles are off by 0.045 against 0.042 for `IndependentNormal` and the
    extreme ones by 0.074 against 0.062, with the same CRPS to four digits.
  - A jump of the quantile function (a gap between two modes) is spread over one piece.
    With 19 knots this costs little: 0.017 and 0.013 on the bimodal tasks, against 0.016
    and 0.012 for `IndependentMixtureNormal(3)`, which contains the true distribution.
  - The tails beyond the outer levels are exponential. On Student-t noise with 3 degrees
    of freedom the 1 % and 99 % quantiles are off by 0.21 of the interquartile range, as
    for `IndependentJohnsonSU` (0.23); levels further out were not measured, and a power
    law is underestimated far enough out.
  - The density is a step function: `log_prob` is for comparing models on held-out data,
    not for a smooth density plot. Its held-out NLL is behind the best family on every
    task (0.355 against 0.339, 0.519 against 0.499, 0.718 against 0.688, 0.739 against
    0.644, 0.780 against 0.685).

## Not adopted (measured)

- **Learned levels** (D1).
- **A normal reference for the positive values**: multiplying each gap and tail scale by
  the standard normal's, so that raw = 0 is a normal distribution whatever `K`. Without
  it the head starts wider the more knots it has (`softplus(0) · (K − 1)` between the
  outer knots). Measured with 9 and 19 knots at levels even in the normal score: the same
  error after 2000 steps on every task, within the spread of the seeds; after 500 steps
  the reference is ahead on the unimodal tasks (0.046 against 0.051 and 0.053 on normal
  noise, 0.048 against 0.065 on skewed noise) and equal on the bimodal ones. It needs its
  own constraint step and its own inverse in `init_bias_`. The plain `positive` constraint
  stays (Q5).
- **Maximum likelihood** as the training objective (D5).

## Verification

- **References**, always run, in float64 at `rtol=1e-6`: the quantile function rebuilt
  piece by piece with explicit branches in numpy; CRPS, mean and variance by
  `scipy.integrate.quad` with the levels as break points; the density against the
  derivative of the cdf. `tests/layers/heads/cases.py` gets this reference in place of a
  `torch.distributions` one.
- **Contract suite**: every rule of `test_contract.py` applies; the head has no
  `to_torch`, as `IndependentAsymmetricLaplace`.
- **The accuracy claims of appendix A** as tests at their measured bounds: float32
  against float64, the large location, gaps at their floor (finite CRPS and gradients at
  raw values of scale 30).
- **`CRPSLoss`**: equals `head.crps` under each reduction, mask and weight; `NaN` in
  masked targets; the `TypeError` of `NLLLoss`; `NotImplementedError` for a head without
  `crps`.
- **Export**: ONNX and `.pt2` round trips with quantiles in a piece and in both tails,
  and samples from a noise input.
- **Evaluation**: `benchmarks/evaluate_heads.py` trains this head with `CRPSLoss`.

## Milestone

One `feat` commit, without a scope because it spans `heads` and `losses` ("Adding a
layer"): `layers/heads/spline_quantile.py`, `CRPSLoss`, `DistributionHead.crps` and
`has_crps`; `SPEC.md` §4.0, §9, §10, §13; the case and `test_spline_quantile.py`,
`test_losses.py`; docstrings, `docs/api/`, a section in `docs/user_guide/heads.rst` and
`training.rst`; `examples/plot_spline_quantile.py` (the comparison of appendix B on one
task); the skill, `README.md`, the evaluation, and two rows in `TECHNIQUES.md`.

## Out of scope (later designs)

- `crps` for the other heads. Closed forms exist for the location-scale families and for
  mixtures of normals; each needs its own centred form and measurements.
- Several spline pieces inside one interval, with learned positions, as the full ISQF of
  [2].
- Other tails (a generalised Pareto tail for power laws).
- Summaries of the tail beyond a level.

## Questions

All six were decided as proposed.

| # | Question | Decision |
|---|---|---|
| Q1 | Names | Head `IndependentSplineQuantile`; distribution parameters `loc`, `gaps`, `left_scale`, `right_scale`; arguments `num_knots`, `levels`; loss `CRPSLoss`; head method `crps`, flag `has_crps`. |
| Q2 | Units of `CRPSLoss` | Each element divided by the head's `target_scale` (D6); `head.crps` in original units. With per-row statistics the loss sees only the buffers, as `NLLLoss`'s check does: pass `weight = 1 / target_scale` of the row. |
| Q3 | `NLLLoss` on this head | `TypeError` that names `CRPSLoss` (D5), not a silent switch of objective. `ELBOLoss`, whose likelihood term is an NLL, raises it too. |
| Q4 | Default knots and levels | 19 knots at `i / 20` (D3): 21 raw values per element. |
| Q5 | The normal reference for gaps and tail scales | No: the same error after 2000 steps; faster in the first 500 on unimodal data, at the price of a constraint step of its own. |
| Q6 | `crps` for the other heads | A later design; this change adds the method and the loss for one head. |

## As implemented

What the library code adds to the proposal, and its own measurements.

- **`num_knots` is odd and at least 3**, so that 0.5 is a level; `levels=` takes any other
  set, at least 2. `head.loc_level` is the level whose quantile is `loc`.
- **A quantile inside a piece is clamped to the piece.** It starts from the knot nearer
  to `loc`, `offset_i + gaps_i · share`, and is clamped to the other knot. `torch.cumsum`
  accumulates in float64 and rounds each partial sum to float32, so `offset_i + gaps_i`
  is not always `offset_{i+1}`: without the clamp, a level just below a knot and the next
  one above it crossed by one or two units in the last place, in 98 of 153 600 pairs of
  neighbouring levels (201 levels, float32, raw values of scale 30). One `Min` or `Max`
  per served level inside a piece.
- **`CRPSLoss` checks the head when it is built**: `NotImplementedError` for a head
  without `has_crps`, naming `NLLLoss`, or `ELBOLoss` for a last-layer head.
- **Evaluation** (`benchmarks/evaluate_heads.py`, the teacher of the same family): stable,
  finite losses and gradients at raw values of scale 10 and 30; float32 `log_prob` within
  3e-6 and quantiles within 5e-7 in level at typical raw values. 90 % of the excess test
  CRPS is gone after 25 steps for the three seeds, partly because the head starts wide.
  Serving the mean and two quantiles of 1024 rows: 0.26 ms in onnxruntime, a graph of 70
  nodes.
- **Gallery** (`examples/plot_spline_quantile.py`, the 0.3 / 0.7 bimodal task with 4000
  training rows, one seed): quantile error 0.016 of the interquartile range, against
  0.017 for `IndependentMixtureNormal(num_components=3)`, 0.137 for
  `IndependentJohnsonSU` and 0.197 for `IndependentNormal`; the closed-form CRPS equals
  twice the mean pinball loss over 100 levels to four digits.

## References

1. J. Gasthaus, K. Benidis, Y. Wang, S. S. Rangapuram, D. Salinas, V. Flunkert and T.
   Januschowski. Probabilistic forecasting with spline quantile function RNNs. AISTATS
   2019, PMLR 89, 1901–1910.
2. Y. Park, D. Maddix, F.-X. Aubet, K. Kan, J. Gasthaus and Y. Wang. Learning quantile
   functions without quantile crossing for distribution-free time series forecasting.
   AISTATS 2022. arXiv:2111.06581
3. T. Gneiting and A. E. Raftery. Strictly proper scoring rules, prediction, and
   estimation. *Journal of the American Statistical Association* 102(477), 359–378, 2007.
   doi:10.1198/016214506000001437

## Appendix A — Accuracy

Prototype in eager torch on CPU (`0010/proto.py`, `0010/accuracy.py`, results in
`0010/results/accuracy.json`). Random distributions come from raw values `N(0, s²)` with
`s` the "raw scale"; targets fall inside the knots, on a knot (10 %) or up to four tail
scales beyond.

- **A1 — closed forms against quadrature**, float64, 3, 9 and 19 knots, 720 distributions.
  Relative error of the CRPS: 7e-16 (raw scale 1), 1.6e-14 (scale 3). Mean, in standard
  deviations: 2e-15, 6e-15. Variance, relative: 6e-14, 2e-13.
- **A2 — round trips** for levels in `[1e-4, 1 − 1e-4]`, 9 knots, 50 000 distributions.
  `|F(Q(u)) − u|`: 1e-14 in float64 and 5e-6 in float32 at raw scale 1. At raw scales 10
  and 30 some gaps are at their floor, the cdf jumps there, and every level of a jump has
  the same quantile: the level cannot come back (up to 0.79 in float32), the value does.
  `|Q(F(Q(u))) − Q(u)|`, in standard deviations or units in the last place, whichever is
  larger: 2e-6, 1e-4 and 7e-6 in float32 at scales 1, 10 and 30; below 1e-13 in float64.
  Density against the central difference of the cdf: 1.6e-6 relative.
- **A3 — float32 against float64**, 9 knots, 50 000 distributions per raw scale:

  | Raw scale | CRPS, relative | `log_prob`, same piece | mean, in stddev or ulp | stddev, relative | first version: CRPS not finite |
  |---|---|---|---|---|---|
  | 1 | 3e-7 | 3e-6 | 3e-7 | 2e-7 | 0 |
  | 10 | 5e-6 | 2.5 (p99 8e-7) | 1.4e-4 (p99 5e-7) | 2e-7 | 0.35 % |
  | 30 | 5e-6 | 6.4 (p99 9e-7) | 0.14 (p99 5e-7) | 2e-7 | 3.4 % |

  The largest `log_prob` errors are in a tail whose scale is at its floor, where
  `(y − k_1) / s_l` divides a rounding of `y` by 3e-7. In 0.6 to 1.2 % of the rows float32
  and float64 place `y` in different pieces, on a knot. `log_prob` is finite everywhere.
- **A4 — a large location**, `target_loc = 250000`, `target_scale = 0.5`, float32:
  standard deviation 1.5e-7 relative; mean within 0.52 of `250000 · 2⁻²⁴`, the precision
  floor of §8; CRPS 3e-7 relative. First version (gaps from the knots): CRPS 4e-2 relative,
  not finite for 0.008 % of the rows. Uncentred `E[y²] − mean²`: relative error up to 741,
  median 1.
- **A5 — gradients** at raw scales 10 and 30, targets up to 1e5, float32 and float64: the
  CRPS and the NLL and their gradients are finite. Largest absolute gradient in raw: 1.0
  for the CRPS in every case; 4e10 to 6e10 for the NLL.
- **A6 — against the formula of GluonTS** (`PiecewiseLinear.crps`, restated in
  `proto.crps_gluonts`), learned levels with 2, 5 and 10 pieces, 20 000 distributions,
  float64: 1.6e-14 relative.

## Appendix B — Fits

`0010/fit.py`, results in `0010/results/fit.json`. 4000 training rows, `x ~ U(−2, 2)`; a
backbone of two hidden layers of 64 units; Adam at 3e-3, 2000 full-batch steps; three
seeds. The true conditional quantiles are known for every task.

- **central**, **extreme**: mean absolute error of the predicted quantiles at levels
  0.05 to 0.95, and at 0.01 and 0.99, over a grid of `x`, in units of the true
  interquartile range (mean ± standard deviation over seeds for the first).
- **CRPS**: twice the mean pinball loss over 200 levels on 20 000 test rows, the same
  estimate for every model. **NLL**: on the same rows.
- "spline" is the candidate with fixed levels, trained with the CRPS. Unless a row says
  otherwise its levels are even in the normal score between 0.01 and 0.99 and its positive
  values are multiplied by the standard normal's ("Not adopted"); "levels i/20" are 0.05
  to 0.95 in steps of 0.05, "plain softplus" is the `positive` constraint alone. "learned
  levels" is the parameterisation of GluonTS (`2P + 1` raw values for `P` pieces, against
  `K + 2`). The library heads are trained with `NLLLoss`.

**normal**

| Model | central | extreme | CRPS | NLL | coverage of 90 % | central at 250, 500, 1000 steps |
|---|---|---|---|---|---|---|
| **spline, 19 knots, levels i/20, plain softplus (proposed)** | 0.045 ± 0.004 | 0.074 | 0.1978 | 0.355 | 0.892 | 0.063, 0.055, 0.080 |
| spline, 5 knots | 0.047 ± 0.003 | 0.228 | 0.1979 | 0.392 | 0.905 | 0.057, 0.049, 0.047 |
| spline, 9 knots | 0.047 ± 0.002 | 0.085 | 0.1978 | 0.358 | 0.889 | 0.058, 0.046, 0.046 |
| spline, 19 knots | 0.046 ± 0.002 | 0.086 | 0.1978 | 0.357 | 0.893 | 0.057, 0.046, 0.046 |
| spline, 9 knots, plain softplus | 0.049 ± 0.004 | 0.085 | 0.1979 | 0.358 | 0.889 | 0.059, 0.051, 0.045 |
| spline, 19 knots, plain softplus | 0.047 ± 0.003 | 0.083 | 0.1979 | 0.358 | 0.894 | 0.059, 0.053, 0.048 |
| spline, 9 knots, levels 0.05 to 0.95 | 0.050 ± 0.003 | 0.078 | 0.1978 | 0.355 | 0.880 | 0.061, 0.058, 0.057 |
| spline, 19 knots, levels i/20 | 0.049 ± 0.001 | 0.076 | 0.1978 | 0.361 | 0.891 | 0.061, 0.052, 0.048 |
| spline, 9 knots, trained with the NLL | 0.780 ± 0.050 | 1.071 | 0.2890 | 2.944 | 0.043 | 0.762, 0.768, 0.770 |
| learned levels, 5 pieces | 0.053 ± 0.009 | 0.213 | 0.1981 | inf | 0.902 | 0.064, 0.061, 0.081 |
| learned levels, 9 pieces | 0.055 ± 0.009 | 0.229 | 0.1981 | inf | 0.896 | 0.074, 0.053, 0.057 |
| `IndependentNormal` | 0.042 ± 0.002 | 0.062 | 0.1978 | 0.339 | 0.895 | 0.047, 0.043, 0.042 |
| `IndependentJohnsonSU` | 0.043 ± 0.001 | 0.064 | 0.1977 | 0.339 | 0.896 | 0.051, 0.048, 0.042 |
| `IndependentMixtureNormal(3)` | 0.055 ± 0.002 | 0.079 | 0.1980 | 0.343 | 0.892 | 0.047, 0.047, 0.047 |

**skewed (Gumbel noise)**

| Model | central | extreme | CRPS | NLL | coverage of 90 % | central at 250, 500, 1000 steps |
|---|---|---|---|---|---|---|
| **spline, 19 knots, levels i/20, plain softplus (proposed)** | 0.053 ± 0.009 | 0.081 | 0.2430 | 0.519 | 0.899 | 0.059, 0.060, 0.050 |
| spline, 5 knots | 0.055 ± 0.007 | 0.253 | 0.2431 | 0.558 | 0.913 | 0.067, 0.056, 0.055 |
| spline, 9 knots | 0.046 ± 0.006 | 0.106 | 0.2429 | 0.519 | 0.899 | 0.057, 0.048, 0.050 |
| spline, 19 knots | 0.048 ± 0.004 | 0.113 | 0.2429 | 0.523 | 0.903 | 0.056, 0.047, 0.047 |
| spline, 9 knots, plain softplus | 0.046 ± 0.006 | 0.114 | 0.2429 | 0.518 | 0.900 | 0.059, 0.065, 0.046 |
| spline, 19 knots, plain softplus | 0.047 ± 0.004 | 0.109 | 0.2429 | 0.518 | 0.903 | 0.058, 0.054, 0.052 |
| spline, 9 knots, levels 0.05 to 0.95 | 0.056 ± 0.007 | 0.110 | 0.2430 | 0.515 | 0.896 | 0.060, 0.053, 0.055 |
| spline, 19 knots, levels i/20 | 0.049 ± 0.007 | 0.087 | 0.2429 | 0.541 | 0.901 | 0.054, 0.048, 0.048 |
| spline, 9 knots, trained with the NLL | 0.819 ± 0.002 | 1.495 | 0.3419 | 3.360 | 0.005 | 0.817, 0.818, 0.817 |
| learned levels, 5 pieces | 0.064 ± 0.004 | 0.308 | 0.2432 | inf | 0.905 | 0.067, 0.069, 0.064 |
| learned levels, 9 pieces | 0.064 ± 0.005 | 0.218 | 0.2431 | inf | 0.903 | 0.081, 0.063, 0.062 |
| `IndependentNormal` | 0.140 ± 0.004 | 0.605 | 0.2462 | 0.586 | 0.927 | 0.139, 0.138, 0.142 |
| `IndependentJohnsonSU` | 0.040 ± 0.006 | 0.085 | 0.2428 | 0.499 | 0.900 | 0.071, 0.049, 0.041 |
| `IndependentMixtureNormal(3)` | 0.061 ± 0.007 | 0.140 | 0.2432 | 0.510 | 0.901 | 0.055, 0.052, 0.054 |

**heavy tails (Student t, 3 df)**

| Model | central | extreme | CRPS | NLL | coverage of 90 % | central at 250, 500, 1000 steps |
|---|---|---|---|---|---|---|
| **spline, 19 knots, levels i/20, plain softplus (proposed)** | 0.058 ± 0.003 | 0.210 | 0.2863 | 0.718 | 0.896 | 0.075, 0.071, 0.057 |
| spline, 5 knots | 0.065 ± 0.006 | 0.849 | 0.2866 | 0.789 | 0.913 | 0.074, 0.067, 0.063 |
| spline, 9 knots | 0.055 ± 0.005 | 0.318 | 0.2863 | 0.723 | 0.898 | 0.068, 0.054, 0.052 |
| spline, 19 knots | 0.058 ± 0.007 | 0.283 | 0.2864 | 0.727 | 0.902 | 0.062, 0.056, 0.055 |
| spline, 9 knots, plain softplus | 0.058 ± 0.007 | 0.313 | 0.2863 | 0.726 | 0.897 | 0.067, 0.055, 0.053 |
| spline, 19 knots, plain softplus | 0.054 ± 0.004 | 0.258 | 0.2863 | 0.717 | 0.903 | 0.070, 0.063, 0.054 |
| spline, 9 knots, levels 0.05 to 0.95 | 0.071 ± 0.008 | 0.243 | 0.2864 | 0.718 | 0.884 | 0.077, 0.067, 0.066 |
| spline, 19 knots, levels i/20 | 0.064 ± 0.005 | 0.247 | 0.2864 | 0.719 | 0.896 | 0.065, 0.059, 0.058 |
| spline, 9 knots, trained with the NLL | 0.902 ± 0.012 | 2.804 | 0.3842 | 4.118 | 0.013 | 0.898, 0.900, 0.902 |
| learned levels, 5 pieces | 0.077 ± 0.004 | 0.753 | 0.2867 | inf | 0.915 | 0.124, 0.095, 0.083 |
| learned levels, 9 pieces | 0.074 ± 0.006 | 0.563 | 0.2867 | inf | 0.903 | 0.078, 0.070, 0.068 |
| `IndependentNormal` | 0.195 ± 0.011 | 0.564 | 0.2916 | 0.857 | 0.920 | 0.202, 0.201, 0.200 |
| `IndependentJohnsonSU` | 0.049 ± 0.007 | 0.229 | 0.2862 | 0.688 | 0.903 | 0.049, 0.045, 0.046 |
| `IndependentMixtureNormal(3)` | 0.075 ± 0.003 | 0.324 | 0.2865 | 0.705 | 0.900 | 0.061, 0.054, 0.054 |

**bimodal (0.3 / 0.7 mixture)**

| Model | central | extreme | CRPS | NLL | coverage of 90 % | central at 250, 500, 1000 steps |
|---|---|---|---|---|---|---|
| **spline, 19 knots, levels i/20, plain softplus (proposed)** | 0.017 ± 0.004 | 0.019 | 0.5031 | 0.739 | 0.897 | 0.025, 0.020, 0.022 |
| spline, 5 knots | 0.041 ± 0.002 | 0.059 | 0.5108 | 1.052 | 0.907 | 0.043, 0.041, 0.044 |
| spline, 9 knots | 0.059 ± 0.012 | 0.027 | 0.5110 | 1.050 | 0.885 | 0.059, 0.058, 0.059 |
| spline, 19 knots | 0.029 ± 0.009 | 0.020 | 0.5044 | 0.846 | 0.896 | 0.027, 0.027, 0.028 |
| spline, 9 knots, plain softplus | 0.061 ± 0.010 | 0.025 | 0.5111 | 1.055 | 0.886 | 0.060, 0.057, 0.058 |
| spline, 19 knots, plain softplus | 0.030 ± 0.007 | 0.023 | 0.5044 | 0.835 | 0.897 | 0.032, 0.028, 0.028 |
| spline, 9 knots, levels 0.05 to 0.95 | 0.027 ± 0.014 | 0.019 | 0.5048 | 0.840 | 0.883 | 0.024, 0.022, 0.025 |
| spline, 19 knots, levels i/20 | 0.017 ± 0.004 | 0.019 | 0.5032 | 0.750 | 0.897 | 0.021, 0.020, 0.017 |
| spline, 9 knots, trained with the NLL | 0.659 ± 0.013 | 0.114 | 0.9336 | 4.319 | 0.002 | 0.650, 0.655, 0.659 |
| learned levels, 5 pieces | 0.029 ± 0.006 | 0.066 | 0.5043 | inf | 0.896 | 0.103, 0.083, 0.045 |
| learned levels, 9 pieces | 0.023 ± 0.005 | 0.067 | 0.5039 | inf | 0.901 | 0.080, 0.048, 0.025 |
| `IndependentNormal` | 0.175 ± 0.003 | 0.369 | 0.5550 | 1.324 | 0.920 | 0.174, 0.174, 0.174 |
| `IndependentJohnsonSU` | 0.151 ± 0.002 | 1.142 | 0.5292 | 1.081 | 0.941 | 0.152, 0.151, 0.150 |
| `IndependentMixtureNormal(3)` | 0.016 ± 0.003 | 0.016 | 0.5030 | 0.644 | 0.897 | 0.013, 0.013, 0.013 |

**bimodal (0.36 / 0.64 mixture)**

| Model | central | extreme | CRPS | NLL | coverage of 90 % | central at 250, 500, 1000 steps |
|---|---|---|---|---|---|---|
| **spline, 19 knots, levels i/20, plain softplus (proposed)** | 0.013 ± 0.003 | 0.017 | 0.5383 | 0.780 | 0.897 | 0.021, 0.014, 0.016 |
| spline, 5 knots | 0.043 ± 0.001 | 0.067 | 0.5456 | 1.097 | 0.915 | 0.042, 0.041, 0.043 |
| spline, 9 knots | 0.020 ± 0.005 | 0.023 | 0.5413 | 0.957 | 0.892 | 0.020, 0.019, 0.019 |
| spline, 19 knots | 0.014 ± 0.003 | 0.019 | 0.5384 | 0.823 | 0.899 | 0.014, 0.014, 0.013 |
| spline, 9 knots, plain softplus | 0.020 ± 0.005 | 0.023 | 0.5413 | 0.959 | 0.893 | 0.020, 0.018, 0.019 |
| spline, 19 knots, plain softplus | 0.014 ± 0.003 | 0.018 | 0.5384 | 0.818 | 0.899 | 0.016, 0.013, 0.014 |
| spline, 9 knots, levels 0.05 to 0.95 | 0.016 ± 0.002 | 0.018 | 0.5394 | 0.854 | 0.894 | 0.016, 0.016, 0.016 |
| spline, 19 knots, levels i/20 | 0.013 ± 0.003 | 0.017 | 0.5384 | 0.789 | 0.898 | 0.015, 0.013, 0.013 |
| learned levels, 5 pieces | 0.019 ± 0.005 | 0.062 | 0.5400 | inf | 0.895 | 0.089, 0.060, 0.018 |
| learned levels, 9 pieces | 0.017 ± 0.001 | 0.066 | 0.5393 | inf | 0.898 | 0.047, 0.033, 0.017 |
| `IndependentJohnsonSU` | 0.165 ± 0.005 | 1.211 | 0.5744 | 1.198 | 0.949 | 0.166, 0.165, 0.165 |
| `IndependentMixtureNormal(3)` | 0.012 ± 0.002 | 0.013 | 0.5382 | 0.685 | 0.896 | 0.016, 0.011, 0.012 |

## Appendix C — Cost of serving

`0010/cost.py`, results in `0010/results/cost.json`. One linear layer of 16 features and a
head; the graph serves the mean, the standard deviation and the quantiles 0.05, 0.5 and
0.95. Median latency of one call, one thread. The spline rows were measured with the normal
reference, two multiplications by constants more than the proposal.

| Model | raw size | ONNX nodes | onnxruntime, N = 1 | N = 4096 | eager, N = 1 | N = 4096 |
|---|---|---|---|---|---|---|
| spline, knots: 5 | 7 | 79 | 18 µs | 0.56 ms | 69 µs | 0.39 ms |
| spline, knots: 9 | 11 | 80 | 18 µs | 0.74 ms | 69 µs | 0.36 ms |
| spline, knots: 19 | 21 | 80 | 18 µs | 1.14 ms | 71 µs | 0.63 ms |
| `IndependentNormal` | 2 | 16 | 7 µs | 0.10 ms | 27 µs | 0.08 ms |
| `IndependentJohnsonSU` | 4 | 72 | 16 µs | 0.23 ms | 67 µs | 0.18 ms |
| `IndependentAsymmetricLaplace` | 3 | 50 | 13 µs | 0.36 ms | 48 µs | 0.17 ms |
| `IndependentMixtureNormal(3)` | 9 | 454 | 93 µs | 23.99 ms | 350 µs | 9.19 ms |
