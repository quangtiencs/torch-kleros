# 0038 — A start of the beta quantile that needs five Halley steps

- **Status**: accepted 2026-12-25; implemented
- **Prototypes**: measured; `starts.py` (convergence) and `cost.py` (graph size and
  latency) next to this file, their output in `results/`
- **Date**: 2026-12-25
- **Follows**: design 0009 (D2, the start of `invbetai`; D3, the rule for the step count;
  D8, Halley's step), design 0024 (Q3, the right-tail start of the gamma quantile), and
  the rule of designs 0023 and 0024: accuracy never worse, latency at one row not worse
  than about 1.5 times
- **Amends**: `SPEC.md` §9.10; `CATALOG.md`, the row of `IndependentBeta`;
  `QUANTILE_STEPS` in `layers/heads/beta.py` (7 → 5)

## Context

The beta quantile (`IndependentBeta`, `Dirichlet`, `IndependentZeroOneInflatedBeta`,
`PowerSpherical`) solves `log F − log q = 0` on the smaller tail by safeguarded Halley
steps in `logit y`, each one evaluation of `betainc`. Design 0009 chose 7 steps: the
first count at which no point of its grids was worse than 10 Newton steps, in float32 as
in float64. The user asked to try better starts, the second of the special-function
experiments planned after 0.24.0 (JAX, TFP and Boost start `betaincinv` from DiDonato
and Morris's and Temme's approximations). Accepted if at least 2 steps fewer with no loss
of accuracy.

Measured first: where do the steps go? From the start of `invbetai`, 3 steps reach the
root on most of the grids of 0009. Two regions need more (`starts.py`, mirrored problem,
`a` the shape of the tail's side):

1. **`a ≥ 1 > b` at small levels** (for example `a = 6.5e4`, `b = 0.023`,
   `q = 1.4e-3`): the root lies near 1, `logit y` about 10, and the upper power law
   `1 − y ≈ (b w (1 − q))^{1/b}` places the start 3 to 6 units above it. The power law
   holds where `1 − y ≪ 1/a`; there `1 − y` is a few times `1/a`. The first step
   overshoots, and 5 steps follow. 11 % of the points of this region in 0009's grid of
   tiny shapes needed 5 steps or more in float64.
2. **`a, b ≥ 1` with `a` near 1, at deep levels** (`q` from 1e-300 to 1e-100):
   Abramowitz and Stegun 26.5.22 is a normal approximation and misses by tens to
   hundreds of units of `logit y` (median 44); the first step goes to the end of the
   bracket.

Elsewhere the start is good, and better starts would not save a step. The
DiDonato–Morris and Temme branches of Boost and TFP fix more regions than these two at a
larger graph; two corrections suffice.

## Decision

`beta_quantile_start` keeps the start of `invbetai` and corrects it in the two regions;
`QUANTILE_STEPS` becomes 5.

**D1 — The gamma limit, where `a ≥ 1 > b`.** With `Y = G_a/(G_a + G_b)` for independent
gamma variables, `−log Y = log(1 + G_b/G_a)`, and as `a` grows `a (−log Y)` tends to
`Gamma(b, 1)`. The scale `n = a + (b − 1)/2` matches the mean of `−log Y` to second order:
`E[−log Y] = ψ(a + b) − ψ(a) = b/a − b(b − 1)/(2a²) + O(a⁻³) = b/n + O(a⁻³)`. So the
start is `−log y = x / n` with `x` the gamma quantile of the upper tail at the level,
`Q_Γ(b, x) = q`, from `gamma_quantile_start` (Wilson–Hilferty, the left-tail power law
and the right-tail root of design 0024, Q3). That function gains an argument `upper`,
the upper tail given directly: at level `1 − q` with `q` below the float epsilon,
`1 − q` rounds to 1 and its root becomes infinite. The gamma head passes nothing and
keeps its results bit for bit.

The correction is taken as the lower of the two starts in `logit y`, where the start of
`invbetai` used its upper power law or lies above 1/2. The upper power law with the exact
`B(a, b)` gives a lower bound of `1 − y` (for `a ≥ 1`, `1 − F(y) ≤ (1 − y)^b / (b B)`),
so the root lies below it in `logit y`; `invbetai`'s `w` approximates `1/B`. Where it used
the lower power law and lies below 1/2, the root is near 0, where that law is exact, and
the limit (asymptotic in `a`) undershoots when `a` is near 1: taking the limit there too
left 591 points unconverged after 3 steps on the edge grid against 0 (variant "v5"
below).

**D2 — A power-law floor, where `a, b ≥ 1`.** For `b ≥ 1`, `(1 − t)^{b − 1} ≤ 1`, so
`F(y) ≤ y^a / (a B(a, b))`, and the root `y_p` of `y^a / (a B) = q` is a lower bound of the
quantile. The start becomes the larger of A&S 26.5.22 and `y_p` in `logit y`: it can only
move towards the root. `log B` comes from the terms `beta_quantile` already computes for
the density (`_log_beta_norm`: `log B = a log(a/s) + b log(b/s)` minus them), so the
floor adds no `lgamma`; called alone, `beta_quantile_start` computes them.

**D3 — Five steps.** As in 0009, D3: the steps the worst case needs in float64, plus one.
From the new start, 3 steps bring every point of the main and served grids within 1e-10
of `log q`, and 4 steps all but a handful elsewhere, which are the float64 cdf's noise
(table A). In float32 the distribution of the error after 3 to 5 steps is that after 12,
except one point of the huge-shape grid at 5 steps, at the edge of what float32 can
resolve (below). 5 = 4 + 1.

## Appendix A — Convergence (`starts.py`, `results/starts.txt`)

float64: points whose `|log F − log q|` exceeds 1e-10 after K steps, among those that
settle below it. Grids of 100 000 points: "main" and "tiny" of design 0009 (A3, A6),
"served" the main shapes at the 11 levels of `evaluate_heads`, "unequal" `a` in
`[1, 1e6]` and `b` in `[1e-4, 1]`, "edge" `a` in `[0.5, 4]` and `b` in `[0.3, 2]`, "huge"
`a` in `[1e5, 1e8]` and `b` in `[1e-3, 3]`; the last three with levels log-uniform down to
1e-300 on both sides, the shapes swapped at random.

| grid | `invbetai`, K = 2, 3, 4, 5, 6, 7 | 0038, K = 2, 3, 4, 5, 6, 7 |
|---|---|---|
| main | 12143, 249, 17, 0, 0, 0 | 1619, 0, 1, 0, 0, 0 |
| served | 13319, 2681, 926, 5, 0, 0 | 1793, 0, 0, 0, 0, 0 |
| tiny | 26933, 11219, 4871, 537, 10, 3 | 5618, 48, 2, 1, 2, 2 |
| unequal | 587, 278, 178, 42, 19, 11 | 98, 23, 15, 9, 6, 1 |
| edge | 1574, 1307, 296, 1, 1, 1 | 5, 0, 1, 1, 1, 1 |
| huge | 804, 548, 234, 38, 26, 15 | 92, 13, 14, 7, 6, 8 |

The few points left after 4 steps from the new start are at the noise of the cdf: their
`x` is fixed to ten digits after 2 or 3 steps while `g` alternates between 1e-14 and
1e-13 or, for `y > 1/2` at small levels, between 1e-10 and 1e-6.

float32: distance in float32 ulps of the smaller of `y` and `1 − y` from the float64 root,
p99.9 / max, over the points float32 resolves (a normal float, and no level below 1e-5
whose quantile lies above 1/2; see "Limits").

| grid | start | K = 3 | K = 4 | K = 5 | K = 7 | K = 12 |
|---|---|---|---|---|---|---|
| main | `invbetai` | 1.1e3 / 2.9e5 | 8.2e2 / 1.8e4 | 7.9e2 / 1.2e4 | 7.8e2 / 9.6e3 | 7.6e2 / 1.1e4 |
| main | 0038 | 8.2e2 / 2.4e4 | 8.0e2 / 1.9e4 | 7.9e2 / 2.4e4 | 7.9e2 / 2.4e4 | 7.8e2 / 1.9e4 |
| served | `invbetai` | 1.0e5 / 7.3e5 | 3.3e3 / 1.3e4 | 3.4e3 / 1.3e4 | 3.2e3 / 1.3e4 | 3.1e3 / 1.3e4 |
| served | 0038 | 3.3e3 / 1.4e4 | 3.2e3 / 1.4e4 | 3.1e3 / 1.4e4 | 3.1e3 / 1.4e4 | 3.1e3 / 1.4e4 |
| tiny | `invbetai` | 1.1e7 / 5.7e7 | 5.1e5 / 2.4e7 | 3.6e4 / 4.8e7 | 3.3e4 / 1.4e5 | 3.3e4 / 1.4e5 |
| tiny | 0038 | 3.4e4 / 1.4e5 | 3.3e4 / 1.3e5 | 3.3e4 / 1.3e5 | 3.3e4 / 1.3e5 | 3.3e4 / 1.3e5 |
| unequal | `invbetai` | 1.7e7 / 2.3e7 | 2.6e7 / 4.6e9 | 1.5e7 / 2.2e12 | 6.5e6 / 2.5e10 | 9.4e6 / 4.8e9 |
| unequal | 0038 | 4.0e5 / 1.7e7 | 4.2e5 / 1.7e7 | 3.9e5 / 1.7e7 | 3.9e5 / 1.6e7 | 3.8e5 / 1.6e7 |
| edge | `invbetai` | 1.7e2 / 2.9e3 | 1.7e2 / 4.1e2 | 1.7e2 / 3.9e2 | 1.7e2 / 4.0e2 | 1.7e2 / 4.1e2 |
| edge | 0038 | 1.7e2 / 4.5e2 | 1.7e2 / 3.8e2 | 1.7e2 / 4.2e2 | 1.7e2 / 4.2e2 | 1.7e2 / 4.2e2 |
| huge | `invbetai` | 1.5e7 / 2.1e7 | 2.8e7 / 1.7e13 | 1.0e7 / 9.1e11 | 4.5e5 / 4.7e9 | 2.1e5 / 8.4e8 |
| huge | 0038 | 2.1e5 / 8.5e6 | 2.0e5 / 8.5e6 | 1.9e5 / 7.9e6 | 1.9e5 / 3.3e5 | 2.0e5 / 3.3e5 |

From `invbetai`, 7 steps were not enough on the unequal and huge grids either. From the
new start the error after 3 steps is that after 12, but for one point of the huge grid
(`a = 1.5e6`, `b = 1.2`, level 2.2e-5, quantile above 1/2): there the float32 cdf keeps
about two digits of `F`, the first step jumps to `logit y = 57` and halving brings it back
by step 7. It is at the edge of the region that float32 cannot resolve (below). The
errors of tens to thousands of ulps that remain at 12 steps are those of the float32 cdf.

Against scipy, `|F(Q(q)) − q|` over the representable quantiles of the grids of 0009, A6
(100 000 points, seeds 0 and 1; `starts.py a6`, `results/a6.txt`), 7 steps from
`invbetai` against 5 from the new start:

| grid | max | p99.9 | p99 | worse / better by 1e-5 (float32), 1e-12 (float64) |
|---|---|---|---|---|
| main, float32 | 8.0e-5, 3.9e-5 / 8.0e-5, 5.4e-5 | 9.3e-6 / 9.3e-6 | 4.3e-6 / 4.3e-6 | 4 / 3, 1 / 1 |
| tiny, float32 | 2.0e-3, 2.3e-3 / 2.4e-3, 2.1e-3 | 2.9e-4, 2.4e-4 / 2.9e-4, 2.4e-4 | 3.2e-6, 2.9e-6 / 3.2e-6, 2.8e-6 | 92 / 83, 92 / 68 |
| main, float64 | 4.6e-6, 4.9e-6 / equal | 3.6e-6, 3.7e-6 / equal | 1.9e-6 / equal | 6 / 11, 8 / 10 |
| tiny, float64 | 1.6e-4, 8.5e-5 / 5.9e-5, 1.4e-4 | 1.8e-8, 2.9e-8 / 1.8e-8, 3.1e-8 | 5.8e-15 / equal | 53 / 54, 57 / 50 |

The maxima move by up to a factor 2.8 either way between seeds: they are single points
where the cdf's rounding decides where the steps stop, as between 10 Newton and 7 Halley
steps in design 0009 (A6: 31 to 41 worse against 20 to 37 better). Every quantile below
the least subnormal is still that subnormal (35 116 and 35 070 points in float32; one
point at the border of the classification in float64, as before).

Not adopted, measured on the same grids:

- "v2": the gamma limit for every level where `a ≥ 1 > b`, at level `1 − q`: the start
  became infinite where `q < eps`, and on the edge grid in float32 4 steps left a
  maximum of 6.7e7 ulps.
- "v4": the limit only where the upper power law applies: on the tiny grid in float32, 4
  steps left a maximum of 1.1e7 ulps (seed 0; 7.4e5 on seed 1), the lower law being as
  poor as the upper one where its root lies above 1/2.
- "v5": the limit for every level: see D1.

## Appendix B — Cost (`cost.py`, `results/cost.txt`)

Apple M2, 8 cores, torch 2.15.0, one thread, a fresh process per variant; as
`evaluate_heads`: served summaries and default quantiles of 1024 rows; the sampling graph
with `noise_input=True`; one `beta_quantile` call with shapes log-uniform in `[e⁻², e⁷]`.

| | 7 steps from `invbetai` | 5 steps from 0038 |
|---|---|---|
| `IndependentBeta`: ONNX nodes | 3970 | 3448 |
| ONNX / eager / `.pt2` (ms) | 39.4 / 19.4 / 22.3 | 30.8 / 14.8 / 17.2 |
| `Dirichlet`: ONNX nodes | 3964 | 3442 |
| ONNX / `.pt2` (ms) | 89.1 / 54.6 | 64.5 / 36.6 |
| `IndependentZeroOneInflatedBeta`: ONNX nodes, ONNX (ms) | 4172, 40.2 | 3649, 31.5 |
| sampling graph, beta / Dirichlet / power spherical (nodes) | 8095 / 12223 / 4193 | 7050 / 10655 / 3670 |
| `beta_quantile` eager, N = 1 / N = 4096 (ms) | 3.81 / 34.2 | 3.41 / 26.7 |

The eager time of the Dirichlet head varied between runs (44 and 64 ms with 7 steps, 34
ms with 5); the other times repeated within a few percent.

## Limits

Where the mirrored quantile lies above 1/2, `betainc` returns `F = 1 − I_{1−y}(b, a)`,
whose absolute error (6e-5 in float32, about 1e-16 in float64) is larger than the level
below about 1e-4 (float32) or 1e-13 (float64). There `F` rounds to 0, `g = −inf`, Halley's
step is NaN and the solver halves the bracket from the end of the dtype's range; the
answer depends on the path, not on the start. This predates this design: with 7 steps
from `invbetai`, float32 draws of `Beta(1173, 65)` land more than 3 standard deviations
from their quantile about 5 times in a million; with 5 steps from the new start the same
draws fail, by as much or more. A cdf with relative accuracy in that tail, not a start,
fixes it: design 0039, where both shapes are at least 1.

## References

1. Press, W. H., Teukolsky, S. A., Vetterling, W. T. and Flannery, B. P. (2007).
   *Numerical Recipes*, 3rd ed., §6.4.
2. Abramowitz, M. and Stegun, I. A. (1964). *Handbook of Mathematical Functions*, 26.5.22.
