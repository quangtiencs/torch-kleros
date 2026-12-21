# 0032 — A histogram with quantile edges and unbounded tails

- **Status**: accepted; implemented
- **Prototypes**: measured (appendix A, code in `0032/bar.py`, results in
  `0032/results/bar.csv` and `bar_report.md`; the closed forms checked against
  quadrature in `0032/results/check.txt`; the GPD estimator in `0032/gpd_fit.py`, results
  in `0032/results/gpd_fit.txt`)
- **Date**: proposed and accepted 2026-12-21
- **Source**: the research note `research_notes/Kỹ thuật mới cho kleros/distribution_heads.md`
  (2026-12-17, fit 5: "full-support bar/histogram head"); TabPFN's
  `FullSupportBarDistribution` [1] for the idea of turning the outer bins into tails; the
  generalised Pareto distribution of peaks over thresholds [2]; Zhang and Stephens [3]
  for its fit. No code is taken from another library
- **Amends**: design 0017 (D1, D4 and "As implemented": the head's arguments, buffers and
  support); `SPEC.md` §9.15 and §9.16 (the rows of `IndependentHistogram`), §13 (catalog)

The user asked on 2026-12-21 to extend `IndependentHistogram` first, among the proposals
of the research note. Design 0017 lists two limits of the head: its support is a fixed
range `[low, high]`, outside which `log_prob` is `-inf` and training clamps the targets,
and its bins have equal widths, so with heavy tails most bins hold values that are almost
never seen (0017, follow-up, finding 3). TabPFN, which predicts a histogram in
production, answers both: its bin edges are quantiles, dense where the targets are dense,
and its outer two bins are half-normal tails, so the support is the whole real line [1].

## What the measurements say

The nine tasks of appendix A: the six of design 0017 and three with heavier tails (`t2`,
a Student's t with 2 degrees of freedom; `lognormal`; `pareto`, a Lomax tail of shape 0.4
whose scale grows with the input). 64 bins, the setting of 0017, 5 seeds, medians.

1. **Quantile edges are what fixes heavy tails.** On `t2` and `pareto` the CRPS falls
   from 0.377 to 0.340 and from 0.412 to 0.378 with quantile edges and GPD tails, against
   uniform bins over the range: on `t2` from the level of `IndependentNormal` (0.374) to
   that of `IndependentSplineQuantile` (0.339). The NLL falls from 1.09 to 0.82 and from
   1.00 to 0.37 (uniform bins with tails, so that both are finite). Robust uniform bounds (the 0.5 % and
   99.5 % quantiles, design 0017) recover the same CRPS, but their `log_prob` is `-inf` on
   the test rows outside the bounds in 8 tasks of 9.
2. **Tails make the NLL finite everywhere and keep the mean right.** Without tails, the
   quantile edges put the outer edges at the extreme training targets: the outer bins
   are wide, their centres far away, and the error of the mean on `t2` is 0.28 against
   0.06 with GPD tails. Every configuration with tails has a finite NLL on every test
   row.
3. **On light tails and several modes, uniform bins are a little better.** On `hetero`,
   `bimodal` and `skewed` uniform bins beat quantile edges by 0.01 to 0.02 nats at an
   equal CRPS (±0.002): quantile bins are wide where the targets are sparse, for example
   between two modes. With tails added to uniform bins (TabPFN's rule) the bulk is
   unchanged and the NLL becomes finite.
4. **The tail shape matters only for heavy tails.** The GPD fit returns `ξ = 0` on the
   light-tailed tasks, where it equals the exponential tail. On `t2` (true `ξ = 0.5`) it
   fits 0.49 and 0.57, and its NLL (0.816) beats the exponential (0.824) and the
   half-normal (0.857) tails in 5 seeds of 5; on `pareto` and `heavy` it beats both in 5 of
   5, by 0.002 against the exponential and 0.01 against the half-normal. The half-normal
   tail is better by at most 0.001 nats, in 4 seeds of 5 on `skewed` and `sharp`.
5. **The Gaussian target still helps.** It lowers the NLL against the exact target on 8
   tasks of 9 (all but `sharp`), as in 0017 (finding 3).
6. **The bulk of the histogram is unchanged.** Against `IndependentSplineQuantile` and
   `IndependentMixtureNormal` the head still brings no better CRPS on ordinary regression
   (0017, finding 1). What changes is that it no longer loses on heavy tails.
7. **The 1 % tails are close, not exact.** On the four heavy-tailed tasks, 1.2 to 1.35 %
   of the test targets lie above the 99 % quantile with GPD tails, 0.85 to 1.1 % with
   half-normal tails and 0.95 to 1.15 % with the spline. Where the targets given the input
   have a lower bound (`lognormal`, `pareto`), 0.01 to 0.3 % lie below the 1 % quantile,
   as with the mixture: a tail shape fitted to all training targets is too wide where
   each input has a bound (D2).

## Proposal

- **D1. Two arguments of `IndependentHistogram`, not a new head.**
  `IndependentHistogram(*, bounds=None, num_bins=64, event_shape=(), spacing="uniform",
  tails=None, target_smoothing="gaussian", smoothing_width=0.75)`.
  - `spacing={"uniform", "quantile"}`: equal bins between the bounds, or edges at the
    `j / K` quantiles of the training targets, set by `estimate_target_stats_`. `"quantile"`
    needs `bounds="auto"`; with fixed bounds it raises `ValueError` and names the fix.
  - `tails={None, "gpd"}`: `None` is the bounded head of 0017. `"gpd"` turns the first
    and the last bin into tails, as in [1]: the mass `π₀` lies below the edge `b₁` and
    `π_{K−1}` above `b_{K−1}`, each spread as a generalised Pareto distribution of the
    distance to that edge, with shape `ξ ≥ 0` (`ξ = 0` is the exponential).
  - The raw layout is unchanged: `num_bins` logits per element; only the meaning of the
    outer two bins changes with `tails`. The defaults keep today's head.
- **D2. Fixed tail shapes; only the tail mass depends on the input.** `ξ` and the scale
  `σ` of each tail are buffers of shape `(*event_shape, 2)`, fitted once by
  `estimate_target_stats_`. The loss stays a cross-entropy of the logits: its gradient is
  bounded, the property design 0017 adopted the head for. The shape describes the tail
  of all training targets, not the tail given the input; the measured `pareto` task, whose
  tail scale grows with the input, shows what that costs (appendix A).
- **D3. Closed forms.** With `D` the distance beyond an inner edge, `S` its survival
  function and `m(x) = E[min(D, x)]`:
  - `log_prob`: `log π₀ + log g(b₁ − y)` below `b₁`, `log π_j − log w_j` inside,
    `log π_{K−1} + log g(y − b_{K−1})` above `b_{K−1}`, with
    `log g(d) = −log σ − (1 + 1/ξ) log(1 + ξd/σ)`, written as `log1p(ξd/σ)/ξ` with its
    limit `d/σ` near `ξ = 0`.
  - cdf `π₀ S(b₁ − y)` below `b₁`, `1 − π_{K−1} S(y − b_{K−1})` above, linear inside.
    Quantiles invert it in closed form: `b₁ − σ (r^{−ξ} − 1)/ξ`, `r = q/π₀`, in the left
    tail, the mirror in the right one; no root finding.
  - CRPS: the bins inside as today (0017), plus for each tail
    `π² σ/(2 − ξ) + d − 2π m(d)`, `d` the distance of `y` beyond the edge (0 on the other
    side), with `m(d) = σ/(1 − ξ) · (1 − S(d)^{1−ξ})`. Checked against quadrature of the
    exact cdf to 7e-5 relative, the error of the quadrature (appendix B).
  - `mean` adds `π₀ (b₁ − E D)` and `π_{K−1} (b_{K−1} + E D)`, `E D = σ/(1 − ξ)`; `stddev`
    uses `E D² = 2σ²/((1 − ξ)(1 − 2ξ))` and is `inf` for `ξ ≥ 1/2`.
  - Entropy: the bins inside as today, plus `−π log π + π (log σ + ξ + 1)` for each tail.
  - Expected excess `E[(Y − k)⁺]`: the bins inside as today, the right tail
    `π_{K−1} ((b_{K−1} − k)⁺ + E D − m((k − b_{K−1})⁺))`, the left tail
    `π₀ ((b₁ − k)⁺ − m((b₁ − k)⁺))`: non-negative terms; the deficit is the mirror.
    `upper_cvar` and `lower_cvar` stay Rockafellar–Uryasev at the quantile.
  - `kl_divergence`: two parameter sets of one head share edges and tails, so it stays
    the KL of the bin probabilities.
  - `sample` and `transform_noise`: the quantile of a uniform, as today; no `rsample`.
  All of it is comparisons, sums, `log1p`, `expm1` and `gather`: ONNX-safe (SPEC §8.8).
  The bin of `y` is a comparison count over the `K − 1` inner edges, as the quantile
  already is.
- **D4. `ξ` lies in `[0, 0.75]`.** A fitted `ξ < 0` (a bounded tail) becomes 0 with the
  exponential fit `σ = mean(d)`, so that the support stays unbounded. Above 0.75 `ξ` is
  clamped and `σ` refitted at the bound: the mean, the CRPS and the CVaR need `ξ < 1`,
  and the estimate is noisy (D5). This is the bound of the measurements.
- **D5. The fit.** `estimate_target_stats_` fits each tail to the distances of the
  training targets beyond its inner edge, by the estimator of Zhang and Stephens [3]: a
  weighted average of the profile likelihood over a fixed grid, without iteration, in
  torch, as in Pareto-smoothed importance sampling. On 62 points (64 bins, 4000 targets)
  its error in `ξ` is 0.14 to 0.19 RMSE, below that of the maximum likelihood fit of
  scipy, with a bias within ±0.02 (`0032/results/gpd_fit.txt`). With fewer than 10 points
  beyond an edge, or with fixed bounds, the tail is exponential with `σ = w / log 2`,
  `w` the width of its outer bin: half of the tail mass lies within one bin width of the
  edge, TabPFN's rule [1] applied to the exponential.
- **D6. Training.** `train_nll` with tails clamps nothing: `"none"` puts a target beyond
  an inner edge in its tail bin; `"gaussian"` spreads the target in bin units (the
  position is linear in each bin and extended linearly outside), so the smoothing follows
  the local width of the quantile bins, and the mass beyond the inner edges goes to the
  tails, which needs no renormalisation; `"two_hot"` as today, between the centres of
  the bins in bin units. The warning about targets outside the bounds stays only for `tails=None`.
- **D7. Buffers.** `edges`, of shape `(*event_shape, K + 1)`, replaces `low` and `high`,
  which become read-only properties (`edges[..., 0]` and `edges[..., -1]`). The
  `state_dict` keys of the head change; a pre-hook of `load_state_dict` turns the `low`
  and `high` of an older checkpoint into uniform edges (Q4). With `tails="gpd"` the
  buffers `tail_scale` and `tail_shape` are added; all are saved and exported.
- **D8. Ties.** Quantile edges of targets with repeated values (counts, censoring at 0)
  coincide. `estimate_target_stats_` then raises `ValueError` naming the element and the
  fix (`spacing="uniform"`, or fewer bins), rather than a bin of zero width, whose density
  would be infinite.
- **D9. Docs.** The user guide section of the head gains the two arguments, findings 1 to
  7 and the limits: the tail shape is fitted to all training targets, not per input; `ξ`
  is noisy with few targets per bin; quantile edges cost a little on light tails and
  between modes. The skill, the catalog, `TECHNIQUES.md` ([1], [3]) and the head
  evaluation follow.

## Questions

| # | Question | Proposed answer |
|---|---|---|
| Q1 | Two arguments of `IndependentHistogram`, or a new head (for example `IndependentBarDistribution`)? | two arguments (D1): one family, the same raw layout, defaults unchanged |
| Q2 | Which tails? | `"gpd"` only (D1, finding 4); it contains the exponential; the half-normal of TabPFN is never better here |
| Q3 | Range of `ξ`? | `[0, 0.75]` (D4): a finite mean, CRPS and CVaR; `stddev` is `inf` for `ξ ≥ 0.5`, as for a Student's t with `df ≤ 2`. The alternative `[0, 0.5)` keeps `stddev` finite but caps the fit below the `t2` task's true 0.5 |
| Q4 | Old checkpoints with `low` and `high`? | convert them in a `load_state_dict` pre-hook (D7); the alternative is a breaking change without conversion |
| Q5 | Defaults? | unchanged: `spacing="uniform"`, `tails=None`; the docs recommend `spacing="quantile", tails="gpd"` for heavy tails or an unknown range |
| Q6 | Ties in the quantile edges? | raise, naming the fix (D8) |

## Decision

Accepted on 2026-12-21, Q1 to Q6 as proposed: "Mình đồng ý các đề xuất của bạn."

## As implemented

- `src/kleros/layers/heads/histogram.py`. One code path for all edges: the bin of `y` is
  the number of inner edges at or below it, the position within it `(y − b_j)/w_j`, and
  every summary gathers the start and the width of that bin. Equal bins are float32
  edges computed in float64 from the bounds, so the uniform head of design 0017 gives
  the same results up to the rounding of the edges.
- `tails="gpd"` replaces the outer two bins in every formula of D3; with tails, a bin
  that is a tail is dropped from the sums of the inner bins by a constant mask, and the
  tail terms are added. The log of the tail, `L = log1p(ξd/σ)/ξ`, uses `_math.log1p`
  and its limit `d/σ` at `ξ = 0`, and is `inf` at an infinite distance; the quantile uses
  `_math.expm1` (SPEC §8.11). The mean and the variance sum each piece's centre and
  variance relative to the middle edge, so that they keep their accuracy far from 0.
- `estimate_target_stats_` computes the range as before (or the robust quantiles), then
  the inner edges at the `j/K` quantiles for `spacing="quantile"`, and raises
  `ValueError` when two edges coincide in float32, naming the flat element. With tails it
  fits each side of each element in a Python loop (eager, once): Zhang–Stephens with
  `m = 30 + ⌊√n⌋` grid points and the prior constant 3, the weights a softmax of the
  profile likelihood; `ξ < 0` gives the exponential fit, `ξ > 0.75` is clamped and `σ`
  found by 200 bisection steps on the score in `log σ`; fewer than 10 distances give the
  exponential rule of D5.
- `edges` replaces `low` and `high` (now properties); a `load_state_dict` pre-hook turns
  the `low` and `high` of an older checkpoint into equal bins (Q4). The repr names
  `spacing` and `tails` only when they differ from the defaults; the export metadata
  always does, and reports `bounds="auto"` for quantile edges, which are statistics.
- Tests. `tests/layers/heads/cases.py` adds a float64 reference whose tails are
  `scipy.stats.genpareto` and whose bins are written one by one, for quantile edges with
  tails fitted to Student's t and normal targets (`ξ` from 0 to 0.35) at three event
  shapes, and for fixed bounds with exponential tails; the contract runs every SPEC rule
  on them, the ONNX, `.pt2` and AOTInductor round-trips included. The expected excess
  reference integrates between the edges, where the survival function has kinks that one
  quadrature over `[k, ∞)` missed by 3e-6 relative. `test_histogram.py` checks the
  quantile edges, the error on repeated targets, the exponential rule, the recovery of a
  known GPD (`ξ = 0.3`, 2000 points: within 0.1), the clamp and the refitted scale, the
  checkpoint conversion, the training targets in bin units, and a trained model whose 1 %
  tails hold about 1 % of heavy-tailed test targets.
- Head evaluation (the uniform head of design 0017, the configuration it always had):
  stable; float32 errors of the quantiles 2e-7 (6e-7 wide), against 7e-7 and 2e-6
  before; ONNX graph 64 nodes, against 58. Its convergence is unchanged: the code of the
  previous commit, run on the same machine, gives the same curves to every digit.
- The same evaluation with `tails="gpd"` added to those settings (fixed bounds, so
  exponential tails; run by patching `SETTINGS`, not stored in the results, on
  2026-12-22, Darwin arm64, torch 2.15.0, 4 threads): stable, with the same float32
  errors; convergence slow, the excess at 2000 steps 0.074 as without tails, one seed
  of three within 250 steps. Serving 1024 rows costs more: ONNX 218 nodes and 1.02 ms,
  `.pt2` 0.99 ms, AOTInductor 0.94 ms, eager 0.77 ms, against 64 nodes and 0.25 ms
  without tails, for the gathers and the tail formulas of every summary.
- Gallery: `examples/plot_histogram_tails.py` compares equal bins (full range and
  robust), quantile edges with GPD tails and the spline quantile head on noise with
  infinite variance (Student's t, 2 degrees of freedom). Over three seeds the GPD tails
  and the spline quantile head score within the noise between seeds in NLL and CRPS;
  the spline's far quantiles are the more accurate, as in finding 7.

## References

1. N. Hollmann et al. Accurate predictions on small data with a tabular foundation model.
   Nature 637, 2025. doi:10.1038/s41586-024-08328-6 (the bar distribution; the half-normal
   tails are in its source, `FullSupportBarDistribution`)
2. J. Pickands. Statistical inference using extreme order statistics. Annals of Statistics
   3(1), 1975. doi:10.1214/aos/1176343003
3. J. Zhang, M. A. Stephens. A new and efficient estimation method for the generalized
   Pareto distribution. Technometrics 51(3), 2009. doi:10.1198/tech.2009.08017

## Appendix A — Measurements (`0032/bar.py`)

The script's docstring defines the tasks and configurations: 1-d input, 4000 training,
2000 validation and 10 000 test rows, a 3 × 128 SiLU MLP, Adam at 1e-3, 10 000 steps of
256 rows, early stopping on the validation NLL of the rows inside the range of the
training targets (the CRPS for the spline). 64 bins, the Gaussian target at 0.75 bin
widths unless named. Medians over 5 seeds. `uniform`: equal bins over the range widened by
5 %; `robust`: over the 0.5 % and 99.5 % quantiles; `quantile`: quantile edges;
`tabpfn`: half-normal tails with half their mass within the outer bin. Full tables with
coverage and step counts: `0032/results/bar_report.md`.

NLL on all test rows (`inf` when a test target lies outside a bounded support):

| config | hetero | heavy | bimodal | skewed | outliers | sharp | t2 | lognormal | pareto |
|---|---|---|---|---|---|---|---|---|---|
| normal | 0.132 | 0.741 | 1.367 | 0.395 | 0.622 | −3.123 | 1.661 | 0.875 | 1.511 |
| mixture (5) | 0.139 | 0.591 | 0.229 | 0.232 | −0.824 | −3.113 | 0.796 | 0.484 | 0.410 |
| spline (CRPS) | 0.180 | 0.610 | 0.385 | 0.235 | −0.583 | −3.069 | 0.813 | 0.479 | 0.342 |
| uniform, no tails (today) | inf | inf | 0.254 | inf | −0.502 | −2.413 | inf | inf | inf |
| robust, no tails | inf | inf | inf | inf | −0.642 | inf | inf | inf | inf |
| uniform, tabpfn tails | 0.164 | 0.628 | 0.254 | 0.260 | −0.502 | −2.413 | 1.090 | 0.547 | 0.999 |
| quantile, no tails | inf | inf | 0.305 | inf | −0.731 | −2.449 | inf | inf | inf |
| quantile, half-normal | 0.186 | 0.642 | 0.268 | 0.271 | −0.731 | −2.511 | 0.857 | 0.515 | 0.386 |
| quantile, exponential | 0.185 | 0.627 | 0.269 | 0.272 | −0.731 | −2.510 | 0.824 | 0.510 | 0.377 |
| quantile, GPD | 0.185 | 0.624 | 0.269 | 0.272 | −0.731 | −2.510 | 0.816 | 0.510 | 0.374 |
| quantile, GPD, exact target | 0.234 | 0.681 | 0.317 | 0.346 | −0.671 | −2.598 | 0.877 | 0.593 | 0.491 |

CRPS on all test rows:

| config | hetero | heavy | bimodal | skewed | outliers | sharp | t2 | lognormal | pareto |
|---|---|---|---|---|---|---|---|---|---|
| normal | .1697 | .2566 | .6089 | .1933 | .1822 | .0060 | .3739 | .2848 | .4544 |
| mixture (5) | .1705 | .2501 | .5443 | .1896 | .0590 | .0060 | .3395 | .2693 | .3773 |
| spline (CRPS) | .1697 | .2503 | .5443 | .1901 | .0612 | .0059 | .3392 | .2686 | .3764 |
| uniform, no tails (today) | .1706 | .2507 | .5457 | .1901 | .0704 | .0094 | .3766 | .2694 | .4121 |
| robust, no tails | .1710 | .2504 | .5462 | .1900 | .0656 | .0090 | .3408 | .2698 | .3788 |
| uniform, tabpfn tails | .1706 | .2507 | .5457 | .1901 | .0704 | .0094 | .3766 | .2694 | .4121 |
| quantile, no tails | .1709 | .2513 | .5478 | .1910 | .0616 | .0095 | .3425 | .2705 | .3817 |
| quantile, half-normal | .1706 | .2509 | .5477 | .1909 | .0616 | .0094 | .3400 | .2702 | .3783 |
| quantile, GPD | .1706 | .2508 | .5477 | .1909 | .0616 | .0094 | .3398 | .2702 | .3783 |
| quantile, GPD, exact target | .1710 | .2505 | .5465 | .1905 | .0621 | .0086 | .3412 | .2709 | .3789 |

RMSE of the mean against the true conditional mean:

| config | hetero | heavy | bimodal | skewed | outliers | sharp | t2 | lognormal | pareto |
|---|---|---|---|---|---|---|---|---|---|
| spline (CRPS) | .027 | .029 | .038 | .021 | .056 | .0029 | .036 | .032 | .066 |
| uniform, no tails (today) | .034 | .040 | .077 | .033 | .059 | .0059 | .061 | .053 | .102 |
| quantile, no tails | .045 | .063 | .091 | .044 | .057 | .0075 | .280 | .075 | .196 |
| quantile, GPD | .045 | .045 | .091 | .042 | .063 | .0067 | .059 | .057 | .097 |

Fitted `ξ` of the GPD tails (median and range over seeds, left and right): `t2` 0.49
[0.20, 0.75] and 0.57 [0.40, 0.75] (true 0.5); `heavy` 0.28 [0.11, 0.37] and 0.49 [0.26,
0.61] (true 1/3); `pareto` right 0.54 [0.13, 0.72] (0.4 for every input); `lognormal`
right 0.13; 0 on the light-tailed tasks.

## Appendix B — Checks of the closed forms (`0032/bar.py check`)

float64, three random logit vectors per tail kind, edges from 4200 skewed targets, a GPD
with `ξ = 0.25` and `0.6` forced. The mass integrates to 1 within the error of the
quadrature (5e-5); the CRPS matches a trapezoid quadrature of `(F − 1{t ≥ y})²` with the
exact cdf over `[−200, 200]` to 7e-5 relative, at targets from −30 to 40, an error that
falls with the step (`O(dt)` from the step at `y`); `F(Q(q)) = q` to 2e-16 at levels from
0.001 to 0.999; both training targets sum to 1. The constant `∫ S² = 2(2 − √2)/√(2π)` of
the half-normal tail is checked against quadrature.
