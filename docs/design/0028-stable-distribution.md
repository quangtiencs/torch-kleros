# 0028 — An α-stable head with learned tail index and skewness

- **Status**: accepted, implemented
- **Prototypes**: measured (appendices A to C, code and references in `0028/`); the
  library in "As implemented"
- **Date**: proposed and accepted 2026-12-16
- **Source**: the S0 parameterisation and the integral representation of Nolan [1] [2];
  the sampler of Chambers, Mallows and Stuck [3] in the form of Weron [4]; the quantile
  estimator of McCulloch [5]. No code is taken from another library ("Not adopted");
  `scipy.stats.levy_stable` served only as a second opinion (appendix B). The reference
  is mpmath
- **Amends**: `SPEC.md` §5.10 (sources), §7.1, §7.2 and §10.8 (the statistics of the head),
  §9.5 and §9.17 (no CRPS, entropy or CVaR), §13 (catalog); `kleros.serving` (the exporters
  enter the head's `_export_constants`, and solve the served quantiles before tracing)

Stable distributions are the limits of normalised sums of independent terms. Besides the
normal distribution, they have power tails, `P(|Y| > y) ~ y^−α` with `0 < α < 2`, and may
be skewed. Neither the variance (`α < 2`) nor the mean (`α ≤ 1`) need exist. kleros has
the special cases with closed forms: `IndependentNormal` (`α = 2`), `IndependentCauchy`
(`α = 1`, `β = 0`) and `IndependentLevy` (`α = ½`, `β = 1`). This design adds the general
head, `kleros.layers.IndependentStable`, whose `α` and `β` are learned.

Goal: `log_prob`, `cdf`, quantiles and `rsample` for `¼ < α < 2`, `|β| < 1`, accurate in
float64 to about 1e-10 against mpmath, usable in float32, with gradients in all four
distribution parameters, and exported to ONNX and `.pt2`.

## The model

For one element, with `μ` = `loc` and `σ` = `scale` from raw and `α`, `β` from the head,
the characteristic function in Nolan's S0 parameterisation [1] is

```
log E e^{itY} = iμt − |σt|^α (1 + iβ tan(πα/2) sign(t) (|σt|^{1−α} − 1))     α ≠ 1
              = iμt − |σt| (1 + iβ (2/π) sign(t) log|σt|)                     α = 1
```

`α` and `β` come from weights `θ_α`, `θ_β` of shape `event_shape`:

```
α = ¼ + 7/4 · sigmoid(θ_α)        β = tanh(θ_β)
```

starting at `α = 1.5`, `β = 0`.

## Decisions

- **D1 — S0, not S1.** S1, the default of `scipy.stats.levy_stable` and of most texts, is
  `S0` shifted by `ζ = −βσ tan(πα/2)`, which diverges at `α = 1`: its mode runs away as
  `α` crosses 1 and the density is discontinuous in `α` there. In S0 `μ` and `σ` are a
  location and a scale for every `α` and `β`, so standardisation is affine, roles apply,
  and gradients in `α` exist through 1. The Notes and the user guide give the shift to
  S1.
- **D2 — `α` and `β` are distribution parameters with `source="head"`**, as `df` of
  `IndependentStudentTLearnedDf` (design 0013): one value per element, shared by every
  row. The user asked for both to be learned. Predicting them per row would make the
  quantile constants and the noise of `base_noise` depend on the row, and the served
  graph would have to solve for quantiles. `alpha` is `"positive"` and `beta` `"real"`,
  without roles: standardisation leaves them unchanged.
- **D3 — `α > ¼`.** The tails grow as `q^{−1/α}`. At `α = ¼` the 1e-4 quantile of the
  standard distribution is −3.8e14 (`β = 0`), and a million float32 draws reach 7e21,
  which leaves a margin of 1e16 below the float32 maximum for `loc`, `scale` and the
  target statistics. At `α = 0.15` float32 draws reach 7e36 and at `α = 0.1` they
  overflow (1.4e-4 of them), as does the 1e-4 quantile with a scale of 60. The floor keeps
  that margin; data with such tails are rare. It is a constant, not an argument.
- **D4 — The density by Nolan's integral, rewritten.** For `x > ζ` (the other side by
  reflection, `β → −β`, `x → −x`),
  `f(x) = α/(π|α − 1|(x − ζ)) ∫ e^{u(θ) − e^{u(θ)}} dθ` over `(−θ₀, π/2)`, with `u` the
  log of Nolan's `V(θ)` times a power of `x − ζ` [2]. Its integrand has one sign and one
  peak, at `u = 0`. Written as is, it fails in three places, which the library avoids:
  - near `α = 1`, `ζ`, `θ₀` and `1/(α − 1)` diverge: with `ε = α − 1`,
    `k = ε tan(πα/2) = −(2/π)·(πε/2)cot(πε/2)` (bounded), `P = βk` and `pre = εz + P`, the
    prefactor is `α/(π|pre|)`, and `u = (α/ε) log R + …` takes `log R` from
    `log1p(r)` with `r = εN/D` written without `1/ε`, where `R` is near 1;
  - near `α = 2`, `cos(αθ₀ + εθ)` cancels: the angles come from `atan2` constants and the
    remainder `v = π/2 − …` keeps its digits;
  - near the ends of the interval the integrand varies over many decades: the variable is
    `s = log(φ/ψ)`, with `φ`, `ψ` the distances of `θ` to the two ends, whose pieces at the
    ends are linear in `φ` or `ψ`.
- **D5 — Quadrature with breakpoints from the integrand.** Gauss–Legendre, 8 nodes in
  float32 and 16 in float64, on the 20 pieces between the ends `s = ±87` (float32) or
  `±700` (float64), the 10 points where `u` crosses the levels −36, −20, −10, −4, −1.5, 0, 1,
  2, 2.9, 3.7, found by 40 steps of bisection without gradient (`u` is monotone in `s`),
  and 9 fixed points `s = 0, ±2, ±4, ±8, ±16`. The levels hug the peak at `u = 0` and the
  decay `e^{−e^u}` above it; the fixed points split the pieces that are wide in `s`. 12
  nodes in float64 left 1.2e-9 at `α = 1.99999` (a wide piece near the peak), 16 leave
  1.2e-12. The gradient flows through the nodes, not the breakpoints, whose positions
  move the result only by the quadrature error.
- **D6 — Each tail of the cdf directly.** The cdf integrates `e^{−e^u}` and the survival
  function `1 − e^{−e^u}` on the same nodes, one for each side of `ζ`, so the smaller tail
  keeps its relative accuracy. `cdf` returns the lower one, quantiles compare the smaller.
- **D7 — An expansion near the Cauchy distribution.** In float32 the integral loses about
  `6e-8 (1 + |z|)/ρ` near `α = 1, β = 0`, with `ρ = |α − 1 + 2iβ/π|`: the integrand
  becomes a spike. There the log density and the cdf come from a second-order expansion
  of the characteristic function in `κ = ε + iγ`, `γ = 2β/π`, around the Cauchy
  distribution, whose integrals are in closed form through `ψ` and `ψ′` of `1 + ix`: for
  the log density below `ρ = 1e-2` in float32 and `3e-4` in float64, for the cdf below
  `1e-4`. The thresholds are where the expansion error, of order `ρ³ log²`, meets the
  error of the integral (appendix A).
- **D8 — Quantiles from a float64 bisection in Python, cached.** `z_q` solves
  `F(z) = q` by 64 steps of bisection in `t = asinh z` on `[−700, 700]`, comparing the
  smaller tail, for the head's current `α`, `β`, all pairs and levels in one batch. The
  result is cached by value `(α, β, levels)` (at most 4096 entries, cleared when full), so
  a repeated call costs nothing and the cache is never stale. Quantiles have no gradient in
  `α` or `β`. The exporters enter `_export_constants`, which freezes `α` and `β` as Python
  floats; `kleros.serving` solves the served levels before tracing, so the graph holds
  `loc + scale · z_q` with a constant `z_q`.
- **D9 — Chambers–Mallows–Stuck without division by `ε`.** With `U` uniform on
  `(−π/2, π/2)` and `W` standard exponential, the S0 draw is written as
  `X = [e^{εL} sin αU + P(L·exprel(εL) cos αU − sin((1 + α)U/2) U sinc(εU/2))] / cos U`,
  `L = (log W + log cos U − log(cos εU − PU sinc εU))/α`, which is the formula of [3] [4]
  with the cancellation of S0 near `α = 1` removed. It is exact at `α = 2`
  (`2√W sin U`) and `α = 1, β = 0` (`tan U`). It is smooth in `α` and `β`, so `rsample` has
  their gradients.
- **D10 — McCulloch's estimator as the start.** `estimate_alpha_beta_(y)` computes
  `ν_α = (q₉₅ − q₀₅)/(q₇₅ − q₂₅)` and `ν_β = (q₉₅ + q₀₅ − 2q₅₀)/(q₉₅ − q₀₅)` per element
  [5]. McCulloch's printed table is not used: the table is computed from the head's own
  quantiles on 36 values of `α` from `¼` to 2 and 11 of `β` from 0 to 1 (about 6 s, once
  per process), and inverted by linear interpolation, `ν_β` within each row of `α`, then
  `ν_α` along `α`. The result is kept 1e-3 inside the bounds of the links, where they have
  a gradient. The user asked for this method.
- **D11 — Standardisation by the median and half the interquartile range.** The head is
  affine, but the mean and the standard deviation need not exist: `estimate_target_stats_`
  uses the median and `IQR/2`, which is the S0 scale for the Cauchy distribution and
  between 0.95 and 2.6 times it for `β = 0` and `¼ ≤ α ≤ 2`. `robust=True` gives the same
  statistics, and the check of §10.8 uses them.
- **D12 — No summaries, entropy, CRPS, CVaR or KL.** `mean` exists only for `α > 1` and
  `stddev` never below 2, and the summaries of a head do not depend on its weights:
  `supported_summaries()` is empty and the default outputs are the quantiles `p50`, `p90`,
  as for the Cauchy head. None of the entropy, the CRPS (infinite for `α ≤ 1`), the
  tail means or the KL divergence has a closed form. `to_torch` raises
  `NotImplementedError`: `torch.distributions` has no stable distribution.

## Not adopted

- **Porting Pyro's `Stable`** (pyro 1.9.2). Its `log_prob` uses 501 fixed Gauss–Legendre
  nodes that miss the peak of the integrand (5e-2 nats at `x = 200`), `coords="S"` applies
  `tan` to the whole `torch.where` (an error of 12 nats), it forces float64, branches in
  Python on tensor values (SPEC §8.6) and has no cdf or quantiles. The user chose an own
  implementation (2026-12-16).
- **Predicting `α` and `β` per row** (D2).
- **Nolan's integral in `θ` with fixed nodes.** The peak of the integrand moves with `z`
  and narrows to a spike near the ends and near `α = 1`; fixed nodes miss it, which D5
  avoids by placing the breakpoints where `u` crosses its levels.
- **Interpolating a precomputed density table.** Fast, but its error is that of the grid,
  it has no gradient in `α` and `β` worth the name, and it costs a large constant in an
  exported graph.

## Verification

- **Reference** (`tests/layers/heads/test_stable.py`): the log density and both tails in
  float64 against mpmath at 25 digits on hard points (`α` near 1 and 2, small `α`, `|β|`
  near 1, `x` near `ζ`, `|x|` up to 1e3) and random ones, to 1e-10 absolute and relative;
  float32 against float64; the closed forms at `α = 2`, at the Cauchy distribution and at
  the Lévy distribution; continuity through `α = 1`; agreement of the expansion and the
  integral on both sides of their thresholds.
- **Gradients**: against finite differences at 10 points, and finite at the edges
  (`β = ±1`, `α = ¼` and 2, `x = ζ`, `α = 1` exactly, `β = 0`).
- **Contract**: three entries in `tests/layers/heads/cases.py` (`()`, `(2,)`, `(2, 3)` with
  different `α` and `β` per element) against `scipy.stats.levy_stable` with its two
  tolerances set to 0, which then agrees with mpmath to 1e-14 at those points; the golden
  layout; ONNX and `.pt2` round trips.
- **Sampling**: the empirical cdf of 40 000 draws against the head's cdf; the reductions of
  D9; the gradient of `rsample`.
- **McCulloch**: exact quantiles give back `(α, β)`; 20 000 draws give `α` within 0.08 and `β`
  within 0.15 for `α < 1.8`.
- **Evaluation**: `benchmarks/evaluate_heads.py --only IndependentStable`.

## As implemented

`src/kleros/layers/heads/_stable.py` holds the numerics (`standard_log_prob`,
`standard_tails`, `standard_sample`, `standard_quantiles_many`, `mcculloch`) and
`src/kleros/layers/heads/stable.py` the head. One evaluation of `log_prob` costs about
30 µs per element in float32 and 90 µs in float64 on one CPU thread (17 and 40 µs on four;
20 000 elements, without the gradient). The backward pass keeps about 40 KB per element in
float32 (2 GB for 50 000 elements); a training step on 4000 rows with the backward pass
takes about 170 ms on four threads.

## Appendix A — Error budget (`0028/final_eval.py`)

References: 393 random points (`results/grid_ref.json`) and a lattice of 1008 points near
the Cauchy distribution (`results/near1_ref.json`), from `0028/ref.py` at 30 to 40 digits.
On the points with `|β| ≤ 0.99` and `|x| ≤ 1e3` (1261):

| | median | 99th percentile | max |
|---|---|---|---|
| float64, log density, absolute | 2.7e-15 | 2.2e-12 | 2.7e-11 |
| float64, smaller tail, relative | 1.5e-16 | 1.3e-13 | 3.9e-11 |

The maximum of the log density sits at `ρ = 3e-4`, where the expansion takes over. float32
against float64 on 20 000 random points, `¼ < α < 2`, `|β| ≤ 0.99`, `|z|` log-uniform in
`[1e-3, 1e3]`:

| | median | 99th percentile | max |
|---|---|---|---|
| float32, log density, absolute | 1.6e-7 | 1.5e-6 | 5.8e-5 |
| float32, smaller tail, relative | 7.9e-8 | 7.0e-7 | 4.3e-6 |
| float32, cdf, absolute | | | 4.0e-7 |

The largest float32 errors are at `α` within 1e-2 of 1, `ρ` near 0.5 and `|z|` about 150,
between the thresholds of D7 and the bulk; they are not the rounding of the inputs, which
moves the log density by about 3e-7 there. Beyond the range of the table, on the light
tail of `|β| = 1` past its mode, the log density is below −4e5, where the head keeps
about 5 digits of it (relative error 2.5e-5); the density itself is 0 in either dtype.
One reference point (`α = 1 + 1.6e-6`, `β = 0.82`, `x = ζ − 6e-8 ≈ 3.3e5`) is wrong in
mpmath, whose quadrature misses the spike there: it gives −585 for a log density that the
slope of its own survival function, 1.74e-6 at `x`, puts at −25.97, the value of the head.

## Appendix B — `scipy.stats.levy_stable` (`0028/scipy_compare.py`)

scipy 1.18.1, on the 390 points of `results/grid_ref.json` with `α ≠ 1` (S0 converted to
S1), `results/scipy_compare.json`:

| | scipy, default | scipy, tolerances 0 | kleros, float64 |
|---|---|---|---|
| log density fails (error or non-finite) | 19 | 50 | 0 |
| log density, median absolute error | 2.2e-15 | 8.9e-16 | 3.3e-16 |
| share of log densities off by more than 1e-6 | 23 % | 17 % | 2.3 % |
| share of smaller tails off by more than 1e-6, relative | 37 % | 36 % | 0.5 % |
| time per log density | 0.58 ms | 0.62 ms | 0.11 ms (batch of 390) |

The points where kleros is off by more than 1e-6 are the light tail of `|β| = 1` with a
log density below −4e5, and the mpmath point of appendix A. Where scipy (default) is off
by more than 1e-6:

| region | points | log density | smaller tail |
|---|---|---|---|
| `\|α − 1\| < 0.1` | 86 | 46 | 49 |
| `\|x\| > 1e3` | 80 | 46 | 68 |
| `x` within 1 % of `ζ` | 36 | 13 | 17 |
| `\|β\| = 1` | 21 | 1 | 1 |
| the rest (bulk) | 167 | 0 | 8 |

Its log density is accurate in the bulk, which is where the contract tests use it; its
cdf there misses tails of 1e-6 and below (it returns 0 for some of 1e-7 and 1e-8). The
regions are measured; why scipy fails in each was not investigated.

## Appendix C — Training (`0028/fit.py`)

4000 draws of `2 + 0.5 · S0(α, β)`, one constant input, Adam with learning rate 0.03 for
300 steps (`results/fit.txt`):

| truth `(α, β)` | McCulloch start | learned, default start | learned, McCulloch start |
|---|---|---|---|
| (1.3, 0.5) | (1.348, 0.493) | (1.327, 0.492) | (1.327, 0.492) |
| (0.8, −0.4) | (0.839, −0.390) | (0.819, −0.434) | (0.819, −0.434) |
| (1.9, 0.0) | (1.875, 0.059) | (1.912, −0.091) | (1.913, −0.091) |

Both starts reach the same maximum of the likelihood; McCulloch's start is closer to it
and leaves less to the optimiser. Near `α = 2`, `β` is weakly identified (the tails that
carry it are faint), as the user guide says.

## References

1. Nolan, J. P. (2020). *Univariate Stable Distributions: Models for Heavy Tailed Data*.
   Springer. doi:10.1007/978-3-030-52915-4
2. Nolan, J. P. (1997). Numerical calculation of stable densities and distribution
   functions. *Communications in Statistics. Stochastic Models* 13(4), 759–774.
   doi:10.1080/15326349708807450
3. Chambers, J. M., Mallows, C. L. and Stuck, B. W. (1976). A method for simulating stable
   random variables. *Journal of the American Statistical Association* 71(354), 340–344.
   doi:10.1080/01621459.1976.10480344
4. Weron, R. (1996). On the Chambers-Mallows-Stuck method for simulating skewed stable
   random variables. *Statistics & Probability Letters* 28(2), 165–171.
   doi:10.1016/0167-7152(95)00113-1
5. McCulloch, J. H. (1986). Simple consistent estimators of stable distribution parameters.
   *Communications in Statistics - Simulation and Computation* 15(4), 1109–1136.
   doi:10.1080/03610918608812563
