# 0009 — Cheaper quantiles and samples for the special-function heads

- **Status**: accepted
- **Prototypes**: measured (appendices A and B, code in `0009/`); the library against 0.6.0
  in appendix C
- **Date**: proposed and accepted 2026-12-06
- **Amends**: `SPEC.md` §8 (special functions), §13 (quantile methods of the catalog);
  design 0001, D8 (quantile strategies)

The quantiles of `IndependentGamma` and `IndependentBeta`, and with them `transform_noise`,
the served path of their samples, invert an ONNX-safe cdf by **30 bisection steps**, and every
step evaluates a fixed-length series: 511 terms for `betainc`, 255 for `gammainc`. Each
evaluation materialises about seven `[N, 511]` temporaries in eager mode. One draw of
`IndependentBeta` costs about 19 µs in eager mode and 47 µs in onnxruntime, and about 15–40 KB
of temporaries per element in float64; `test_sample_statistics` needed 12.6 GB and was killed
on a 7 GB machine.

The same series serve every head whose cdf is an incomplete gamma or beta function:
`Dirichlet` and `PowerSpherical` (beta quantiles), `IndependentHurdleGamma`, the count heads
(`Poisson`, `NegativeBinomial`, `Binomial` and their zero-inflated forms), the cdf of
`IndependentStudentT`, and the normal scores of `GaussianCopulaLowRank`. The copula with a
Student-t marginal shows that fewer steps alone are not enough: its sampler already uses eight
Newton steps, and still needed 9.1 GB for 320 000 elements.

Goal: the same accuracy or better (the first priority of Kleros), less time and memory in
eager mode, and smaller exported graphs, with one implementation for eager mode and every
exported format (design 0001, D7).

## Decisions

- **D1 — Root finder.** The quantiles of the gamma and beta families use safeguarded Newton
  (the rule of `_math.newton_bisect`: take the Newton step when it stays inside the current
  bracket, the midpoint otherwise; the beta family takes Halley's step instead, D8), in the coordinates and brackets that bisection uses
  today: `log y` for the gamma, `logit y` for the beta. The slope is the derivative of the cdf
  in that coordinate, `y f(y)` for the gamma and `y (1 − y) f(y)` for the beta; both are the
  centred prefactors that the series already compute, so a Newton step costs one cdf
  evaluation. The gamma family solves `F(y) − q`. The beta family solves the log of the
  smaller tail, `log F − log q` for `q ≤ ½` and, through `Q(a, b, q) = 1 − Q(b, a, 1 − q)`,
  the same for `1 − q` above: in `logit y` the tail grows like `y^a`, so on `F − q` each step
  moves `logit y` by only `1/a`, and with shapes below 0.05 ten steps stopped at
  `y = 7e-323` (`F = 3e-3` for `q = 1e-4`) where the quantile lies below every float and
  bisection reaches the end of the bracket. The log of a tail is concave and linear far out,
  so Newton converges from any start and in one step there. The implicit gradient uses
  `F − q`, finite at the end of the bracket. Affected: `IndependentGamma`, `IndependentHurdleGamma`, `IndependentBeta`,
  `Dirichlet`, `PowerSpherical`. Mixtures, `IndependentVonMises` and the integer bisection
  of the count heads keep bisection (piecewise-constant or multimodal targets).
- **D2 — Starts.** Gamma: Wilson–Hilferty, `k (1 − 1/(9k) + z/(3√k))³`, with the left-tail
  asymptote `(q Γ(k + 1))^{1/k}` where the cube is not positive. Beta: the start of Numerical
  Recipes' `invbetai` [1]: Abramowitz and Stegun 26.5.22 [2] for `a, b ≥ 1`, the two tail
  power laws otherwise, every branch in log space so that starts far in a tail keep their
  digits. The start of `invgammp` [1] for `k ≤ 1` was measured and is not better (A4).
  Both starts need the normal quantile `z` of the level. For served levels, Python floats,
  `z` comes from `statistics.NormalDist` and enters the graph as a constant, as for the
  closed forms; only `transform_noise`, whose levels are an input, computes `ndtri` in the
  graph (F2).
- **D3 — Steps.** Fixed, chosen on the worst case of appendix A in float64, where the cdf is
  accurate enough to show the convergence: 6 for the gamma (5 reach the cdf's accuracy, plus
  one), 10 Newton steps for the beta (the first count with no excess error over bisection
  anywhere), replaced by 7 Halley steps (D8). They are constants of the heads, like
  `STUDENT_T_SCORE_STEPS`; see Q1.
- **D4 — Gradients.** The implicit-function gradient of `_math.bisect` moves into a helper
  that any root finder uses, so Newton quantiles keep the gradient that
  `test_quantile_gradients_match_finite_differences` checks. Converged Newton roots are
  smooth functions of the distribution parameters, so finite differences now match to 1e-8
  (A5); the bisection roots were step functions at the scale of their last bracket.
- **D5 — Series in blocks.** `betainc` and its `_at` form sum their 511 terms in blocks of
  128: each block adds the last partial sum of the previous one and rescales a running
  log-sum-exp, so at most `[N, 128]` temporaries exist. Same terms, same order within a
  block, same guards: most results are bitwise equal and the rest differ by a rounding (A1,
  A2, L1, L2). 128 is the smallest block that keeps one beta quantile at N = 1 within 1.5
  times the latency of 0.6.0 in eager mode and `.pt2` (B2); 64 needs half the memory but
  1.6 times the latency. `gammainc`, its `_at` form and the series of `log_gammainc_pair`
  sum their 255 terms with the same code in one block of 256: with two blocks of 128 the
  count heads, which evaluate `gammainc` dozens of times per quantile, took up to 1.8 times
  the time of 0.6.0 at small batches (B5), and the gamma quantile, which needs fewer
  evaluations than before, already uses less memory than 0.6.0 with one block.
- **D6 — Unchanged.** The cdf methods (series, Paulson's and Wilson–Hilferty's
  approximations, their switches), the brackets of design 0001 D8, the accuracy tiers, and the
  serving path's ONNX-safe operations.
- **D7 — Tests.** The statistical tests draw `SERVED_DRAWS = 4000` samples through
  `transform_noise`, as the count heads already did, and so do the heads whose `sample`
  inverts a special-function cdf (`root_finding_sampler` in `cases.py`: the copulas); the
  directional heads derive the tolerance of the standard deviation from the fourth moment of
  the draws. Peak of `test_sample_statistics`: 3.0 GB (was 12.6 GB).
- **D8 — Halley for the beta family.** With ten Newton steps the beta quantile still took
  1.4 times the time of 0.6.0 at `N = 1`. A profile of one call (B6) showed why: the slope
  recomputed `log_beta_prefactor` at every step, three Stirling remainders with a Lanczos
  `lgamma` each, 1220 operations against 570 for the cdf itself. The terms of `log B(a, b)`
  are now computed once, and each step takes Halley's step
  `(g / g') / (1 − g g'' / (2 g'^2))` (`_math.halley_bisect`, same safeguard; the
  denominator is kept in `[1/2, 2]`). The second derivative of `g = log F − log q` in
  `logit y` costs no special function: with the density `p = y^a (1 − y)^b / B(a, b)` in
  that coordinate, `g' = p / F` and `g'' = g' (a (1 − y) − b y − g')`. Halley converges
  cubically: 5 steps reach the float64 accuracy of 10 Newton steps on the main grid, and 7
  also below the least subnormal in float32 (A6). The bracket now ends at the least
  subnormal instead of below it, where `y` rounded to 0, `F` to 0 and `g` to `−inf`: the
  step was NaN, the midpoint followed, and the answer alternated between 0 and 0.5 with the
  parity of the step count (ten Newton steps passed by being even). A step beyond an end
  that no evaluation has replaced now goes to that end, so a quantile below every float is
  the least subnormal in one step, never 0, whose log density is `−inf`. Cost (B4): 1.4 to
  1.8 times faster than 0.6.0 at `N = 1` and 2.8 to 4.7 times from `N = 256`, with smaller
  graphs. `newton_bisect` and the gamma family are unchanged.

## Not adopted (measured)

- **A continued fraction for `betainc`** (modified Lentz or backward evaluation): in float32
  it loses up to 2.4e-3 (p99) when `max(a, b)` is between 1e5 and 1e6, against 2.2e-6 for the
  series, from the cancellation in `1 + d_{2m+1}` when `a ≫ b` (A1). Computing it in float64
  fixes that, but MPS has no float64 and consumer GPUs run it 32 times slower. In float64 it is
  as accurate as the series (max better, p99 worse) and 5 times faster at `N = 16384`, but 4
  times slower at `N = 1` with 2.4 times the graph (B1): not worth a second implementation
  for one dtype.
- **Splitting `gammainc` at `a + √a + 1`** with a shorter series below and the 16-step
  continued fraction above: 5.1e-7 in float64 near `a = 300` (the series: 8.0e-13) and 1.3e-2
  in float32 for small `a` (A2).

## Findings

- **F1 — `log_gammainc_pair` misses its documented accuracy (fixed separately).** Its docstring
  stated 3e-13 (float64) and 3e-5 (float32) for both logs. Measured (A2b, 300 000 points,
  half of them packed just above the split `a + √a + 1`), two causes, both in float64:
  - `_math.expm1` stopped its Taylor series at `x⁶` in every dtype: a relative error of 2e-10
    near `|x| = 0.1`, harmless in float32 but 1e6 ulps in float64. `log Q = log1mexp(log P)`
    inherits it: up to 1.2e-9 below the split.
  - Legendre's continued fraction converges in about `√a` steps just above the split; 16
    steps left `log Q` 3.5e-6 off at `a ≈ 300`. 32 steps give 1.8e-10, 48 reach the floor
    (8e-13).

  The fix takes the series of `expm1` to `x¹²` in float64 only, and 48 steps in float64 only;
  float32 graphs are unchanged. After it: float64 below 1e-11 for both logs (the floor is the
  255-term log-sum of `log P`, 8e-13, multiplied by `P / Q` near the split), float32 below
  5e-5 for normal-float `x` (4.4e-5 just below the split, the same conditioning in float32;
  unchanged). The float32 error of 1.3e-2 found earlier came from arguments
  that round to a subnormal or to 0 in float32; there `Q = 1` and `log Q` is a rounding of 0,
  not a defect. The docstring and a new row of the SPEC §8 table state the measured bounds.

- **F2 — `ndtri` of a constant and AOTInductor.** With `z = ndtri(q)` in the graph, the
  AOTInductor package of `IndependentGamma(event_shape=2)` serving two levels and noise took
  852 s and 21.6 GB to compile, against 15 s and 0.51 GB for 0.6.0 (12 bisection steps).
  Measured part by part: one constant level costs 55 s and 3.3 GB with one Newton step as
  with three, and 7 s and 0.42 GB without the `ndtri` start; `ndtri` of an input compiles in
  2 s, and the noise path alone in 10 s. With `z` from Python the package compiles in 15 s
  and 0.52 GB. ONNX and `.pt2` without AOTInductor were not affected.

## Questions

- **Q1 — `bisection_steps` (decided: removed).** `IndependentGamma`, `IndependentHurdleGamma`,
  `IndependentBeta`, `Dirichlet` and `PowerSpherical` take `bisection_steps=30`, which would no
  longer count bisection steps. Decided: remove it from these five heads. The Newton steps reach the
  accuracy of the cdf, so more steps change nothing and fewer lose accuracy without saving
  much; the Student-t scores already fix their steps the same way. A breaking change of five
  constructors (allowed before the first release on PyPI, with `!` and a `CHANGELOG` entry).

## Verification

- `tests/test_math.py`: the block sums against the previous full series, bounds against scipy
  unchanged.
- The contract tests, unchanged in their bounds: quantile accuracy tier "special",
  `transform_noise` equal to `quantile`, implicit gradients against finite differences, ONNX
  and `.pt2` round-trips.
- `benchmarks/evaluate_heads.py` for every affected head; `docs/user_guide/evaluation.rst`
  states the serving cost.
- Appendices A and B rerun on the library code before the change is accepted (appendix C,
  the library rows of B).

## References

1. W. H. Press, S. A. Teukolsky, W. T. Vetterling and B. P. Flannery, *Numerical Recipes*,
   3rd ed., Cambridge University Press, 2007, §6.2 and §6.4.
2. M. Abramowitz and I. A. Stegun, *Handbook of Mathematical Functions*, 26.5.22.

## Appendix A — Accuracy

`0009/accuracy.py`, results in `0009/results/accuracy.json`. Shapes log-uniform, levels
uniform in `[1e-4, 1 − 1e-4]`; arguments rounded to the dtype first and the reference
(scipy, float64) evaluated at the rounded values. Beta arguments come from `t = logit y` as
the library forms them; residuals near 1 use the complement. "max / p99" of absolute errors.

**A1 — `betainc`**, series region (`ab/(a + b) ≤ 1000`), 400 000 points per dtype:

| `max(a, b)` | float32 series | float32 blocks | float32 CF | float64 series | float64 CF (170) |
|---|---|---|---|---|---|
| ≤ 1e2 | 6.0e-6 / 2.0e-6 | same | 4.6e-6 / 1.6e-6 | 8.0e-13 / 2.9e-13 | 7.8e-13 / 1.8e-13 |
| 1e2–1e3 | 1.1e-5 / 1.8e-6 | same | 1.5e-5 / 2.9e-6 | 7.9e-13 / 1.7e-13 | 5.1e-13 / 8.7e-14 |
| 1e3–1e4 | 1.6e-5 / 2.5e-6 | same | 1.6e-4 / 2.7e-5 | 7.7e-10 / 1.4e-13 | 5.3e-13 / 9.0e-14 |
| 1e4–1e5 | 1.1e-5 / 2.2e-6 | same | 1.3e-3 / 2.6e-4 | 7.6e-13 / 1.4e-13 | 3.2e-12 / 5.0e-13 |
| 1e5–1e6 | 1.0e-5 / 2.2e-6 | same | 1.3e-2 / 2.4e-3 | 8.1e-13 / 1.5e-13 | 2.9e-11 / 4.9e-12 |

**A2 — `gammainc`**, `a ∈ [0.05, 299]`: blocks equal the series in every band (float32
5.7e-6, float64 8.0e-13). Split with 128 terms and CF 16: float32 1.3e-2 (`a ≤ 1`), float64
5.1e-7 (`a` 100–300).

**A2b — `log_gammainc_pair`**, largest error of `log P` / `log Q` by branch, `a ∈ [0.05, 299]`,
normal-float `x` (F1):

| dtype | version | small-`a` series | series | continued fraction |
|---|---|---|---|---|
| float64 | 0.6.0 | 4.8e-15 / 1.2e-9 | 8.2e-13 / 2.1e-10 | 6.0e-7 / 3.5e-6 |
| float64 | fixed | 4.8e-15 / 1.0e-13 | 8.2e-13 / 6.8e-12 | 8.9e-14 / 8.2e-13 |
| float32 | 0.6.0 = fixed | 1.5e-6 / 5.7e-6 | 6.2e-6 / 4.4e-5 | 7.8e-7 / 4.8e-6 |

**A3 — beta quantiles**, `|F(Q(q)) − q|`, `a, b ∈ [0.05, 1e5]`, 100 000 points:

| Method | float64, series region | float64, Paulson region | float32, series region |
|---|---|---|---|
| bisection 30 (today) | 8.6e-6 / 4.3e-6 | 5.5e-5 / 3.3e-5 | 6.8e-3 / 2.7e-6 |
| Newton 6 | 2.9e-5 / 2.5e-13 | 4.9e-6 / 3.7e-6 | 8.3e-3 / 2.2e-6 |
| Newton 8 | 2.5e-8 / 2.2e-13 | 4.9e-6 / 3.7e-6 | 5.3e-3 / 2.2e-6 |
| **Newton 10** | **9.1e-11 / 2.2e-13** | **4.9e-6 / 3.7e-6** | **4.8e-3 / 2.2e-6** |

The float32 maxima are the format's floor: where the quantile lies within a few ulps of 1 and
`a` is large, one ulp of `y` moves the cdf by 1e-3; bisection and Newton then land on
neighbouring floats.

**A4 — gamma quantiles**, `|F(Q(q)) − q|`, `k ∈ [0.05, 1e4]`, 100 000 points:

| Method | float64, `k < 300` | float64, `k ≥ 300` (WH cdf) | float32, `k < 300` |
|---|---|---|---|
| bisection 30 (today) | 3.2e-9 / 2.1e-9 | 1.8e-5 / 1.5e-5 | 5.0e-3 / 2.1e-6 |
| Newton 4, WH start | 1.3e-10 / 1.8e-13 | 1.8e-5 / 1.5e-5 | 4.2e-3 / 1.5e-6 |
| Newton 5, WH start | 8.1e-13 / 1.7e-13 | 1.8e-5 / 1.5e-5 | 5.0e-3 / 1.5e-6 |
| **Newton 6, WH start** | **8.1e-13 / 1.7e-13** | **1.8e-5 / 1.5e-5** | **4.1e-3 / 1.5e-6** |
| Newton 5, NR start | 1.5e-10 / 1.7e-13 | 1.8e-5 / 1.5e-5 | 5.0e-3 / 1.5e-6 |

**A6 — Halley for the beta family** (D8), `|F(Q(q)) − q|` against scipy, 100 000 points per
seed. The main grid is that of A3; on it, 7 Halley steps against 10 Newton steps:

| dtype | max (4 seeds) | p99.9 | p99 | points worse / better by more than 1e-5 (float32), 1e-12 (float64) |
|---|---|---|---|---|
| float32 | equal on every seed (5.1e-3 to 6.8e-3) | equal or 1e-6 lower (3.4e-5 to 3.6e-5) | equal (1.5e-5) | 31 to 41 / 20 to 37 |
| float64 | equal on every seed (4.6e-6 to 4.9e-6) | equal | equal | 10 to 22 / 11 to 20 |

Fewer steps, on seed 0 (prototypes): Halley matches the float64 statistics of 10 Newton
steps from 4 steps on, where 6 Newton steps leave a maximum of 8.4e-4; in float32 the
maximum is 1.4e-2, 8.9e-3 and 7.1e-3 after 4, 5 and 6 Halley steps against 6.4e-3, at
quantiles below the least subnormal (`a = 5e4`, `b = 0.05`, `q = 0.997`: 5 steps stop at
`1 − y = 1.4e-43`). 7 steps leave as many points worse as better, the rounding of the
float32 cdf.

A grid of tiny shapes (one shape in `[0.003, 0.3]`, the other in `[0.003, 1e5]`, levels
log-uniform towards both ends, two seeds), where a third of the float32 quantiles and a
tenth of the float64 ones lie below every float: there 10 Newton steps answered 0 for 251
to 264 points in float32 and 15 to 17 in float64; 7 Halley steps answer the least
subnormal for all of them but one, at the border of the classification. Where the quantile
is representable, maxima agree within one subnormal of `y` (2.0e-3 against 2.4e-3, 2.3e-3
against 2.0e-3 in float32; 1.6e-4 against 1.0e-4, 8.5e-5 against 1.4e-4 in float64), p99
is equal, and points worse and better balance (85 / 93, 78 / 81, 56 / 71, 57 / 62).
`0009/halley.py`, `results/halley.json`.

**A5 — gradients** of the quantile in the shapes and the level, float64, against central
differences (relative error, median / p99): beta Newton 10 3.3e-10 / 1.7e-8, gamma Newton 6
1.7e-10 / 3.2e-9. Bisection: 0.26 / 2e11 (beta) and 1.9e-4 / 3.2e-3 (gamma), because finite
differences of a bisection root see its last bracket.

## Appendix B — Cost

`0009/cost.py`: one call of the quantile at `N` uniformly drawn levels and shapes (beta: `a`,
`b` log-uniform in `[e^-2, e^7]`; gamma: `k` in `[e^-2, e^5.6]`), median latency of
repeated calls, one thread for torch and onnxruntime, a fresh process per measurement, on an
otherwise idle machine (Apple M-series, 10 cores, torch 2.14). Eager runs under
`torch.no_grad()`; `pt2` is the module of `torch.export` (not compiled); `onnx` is
onnxruntime on the graph of `torch.onnx.export(dynamo=True)`. KB per element: growth of the
peak resident memory from `N = 256` to `N = 65536`, divided by 65 536 (onnxruntime reuses
its arena, so its figures are rough; "—" where it did not grow). Nodes: ONNX nodes, or
`torch.export` graph nodes for `pt2`. The candidates of `proto.py` ran on kleros 0.6.0
(`results/cost.json`); the library rows on the code of this design with three block sizes
(`results/cost-library.json`). onnxruntime has no float64 `Softplus`, so no float64 beta
graph runs there, in 0.6.0 either; the float64 gamma graphs fail on another float64 kernel.

**B1 — Root finder and series.** Blocks alone (`bisect-30-chunked`) cut the memory by 10 to
13 but cost more operations: slower at `N = 1` (1.9 times) and in graph size. Newton cuts the
cdf evaluations from 31 to 11 (beta) or 7 (gamma): 3 to 5 times faster from `N = 256`, and
for the gamma family faster at `N = 1` too. The continued fraction for float64 (`newton-10-cf`)
is 5 times faster at `N = 16384` but 4 times slower at `N = 1`, with 2.4 times the graph;
together with a second implementation for one dtype, that rules it out ("Not adopted").

**B2 — Block size** (D5). The beta quantile at `N = 1` against 0.6.0 (eager 2.88 ms, `pt2`
4.60 ms, onnxruntime 0.91 ms, float32):

| Block | eager | `pt2` | onnxruntime | KB / element (eager) | ONNX nodes |
|---|---|---|---|---|---|
| 64 | 1.60 × | 1.62 × | 0.83 × | 1.1 | 5029 |
| 128 | 1.46 × | 1.39 × | 0.71 × | 2.1 | 4305 |
| 256 | 1.36 × | 1.30 × | 0.68 × | 4.1 | 3943 |

128 is the smallest block within the 1.5 times of the decision rule, at a seventh of the
memory of 0.6.0; 256 doubles the memory again and slows `N = 16384` in onnxruntime by 10 %.
For the gamma quantile every block size is faster than 0.6.0 at every `N`; the library
keeps its 255 terms in one block, for the count heads (B5).

**Beta, float32**

| Method | Backend | ms, N = 1 | ms, N = 256 | ms, N = 16384 | KB / element | nodes |
|---|---|---|---|---|---|---|
| bisect-30-series | eager | 2.88 | 14.7 | 781.4 | 14.0 |  |
| bisect-30-series | pt2 | 4.60 | 16.5 | 783.9 | 12.0 | 5523 |
| bisect-30-series | onnx | 0.91 | 13.9 | 895.3 | 11.7 | 5664 |
| bisect-30-chunked | eager | 5.52 | 16.8 | 691.8 | 1.1 |  |
| bisect-30-chunked | pt2 | 9.27 | 20.8 | 709.0 | 1.0 | 11271 |
| bisect-30-chunked | onnx | 1.54 | 12.9 | 743.9 | — | 9655 |
| newton-10-chunked | eager | 4.74 | 8.8 | 250.5 | 1.1 |  |
| newton-10-chunked | pt2 | 7.44 | 11.5 | 253.8 | 1.0 | 9049 |
| newton-10-chunked | onnx | 0.74 | 5.2 | 250.1 | 1.6 | 4933 |
| library, blocks 64 | eager | 4.62 | 8.7 | 248.4 | 1.1 |  |
| library, blocks 64 | pt2 | 7.47 | 11.4 | 251.4 | 1.0 | 8763 |
| library, blocks 64 | onnx | 0.76 | 4.5 | 249.4 | 1.8 | 5029 |
| library, blocks 128 | eager | 4.21 | 8.1 | 256.2 | 2.1 |  |
| library, blocks 128 | pt2 | 6.41 | 10.4 | 258.6 | 2.0 | 7723 |
| library, blocks 128 | onnx | 0.65 | 4.7 | 270.3 | 3.4 | 4305 |
| library, blocks 256 | eager | 3.93 | 7.9 | 269.0 | 4.1 |  |
| library, blocks 256 | pt2 | 5.99 | 10.0 | 269.3 | 4.0 | 7203 |
| library, blocks 256 | onnx | 0.62 | 5.1 | 295.0 | 4.6 | 3943 |

**Beta, float64**

| Method | Backend | ms, N = 1 | ms, N = 256 | ms, N = 16384 | KB / element | nodes |
|---|---|---|---|---|---|---|
| bisect-30-series | eager | 2.74 | 24.8 | 1485.7 | 28.1 |  |
| bisect-30-series | pt2 | 4.41 | 26.9 | 1474.6 | 24.1 | 5523 |
| bisect-30-chunked | eager | 5.37 | 27.9 | 1552.3 | 2.3 |  |
| bisect-30-chunked | pt2 | 9.05 | 31.3 | 1461.2 | 2.1 | 11271 |
| newton-10-chunked | eager | 4.48 | 12.2 | 525.8 | 2.3 |  |
| newton-10-chunked | pt2 | 7.27 | 15.1 | 513.4 | 2.1 | 9123 |
| newton-10-cf | eager | 10.86 | 12.2 | 102.6 | 4.1 |  |
| newton-10-cf | pt2 | 17.73 | 18.8 | 111.3 | 2.1 | 22327 |
| library, blocks 64 | eager | 4.31 | 12.0 | 507.5 | 2.3 |  |
| library, blocks 64 | pt2 | 7.49 | 15.7 | 516.3 | 2.1 | 9053 |
| library, blocks 128 | eager | 3.83 | 11.6 | 520.7 | 4.3 |  |
| library, blocks 128 | pt2 | 6.30 | 14.1 | 521.1 | 4.1 | 8013 |
| library, blocks 256 | eager | 3.60 | 11.5 | 535.4 | 8.3 |  |
| library, blocks 256 | pt2 | 5.88 | 13.7 | 524.9 | 8.1 | 7493 |

**Gamma, float32**

| Method | Backend | ms, N = 1 | ms, N = 256 | ms, N = 16384 | KB / element | nodes |
|---|---|---|---|---|---|---|
| bisect-30-series | eager | 1.98 | 7.4 | 333.9 | 4.1 |  |
| bisect-30-series | pt2 | 3.10 | 8.2 | 333.0 | 4.0 | 3597 |
| bisect-30-series | onnx | 0.57 | 6.2 | 366.9 | 4.2 | 3621 |
| bisect-30-chunked | eager | 3.08 | 8.5 | 331.6 | 1.1 |  |
| bisect-30-chunked | pt2 | 5.17 | 10.6 | 333.5 | 0.7 | 5964 |
| bisect-30-chunked | onnx | 0.79 | 5.8 | 327.2 | 2.3 | 5245 |
| newton-6-chunked | eager | 1.02 | 2.1 | 68.2 | 1.1 |  |
| newton-6-chunked | pt2 | 1.71 | 2.8 | 69.3 | 0.8 | 1951 |
| newton-6-chunked | onnx | 0.24 | 1.3 | 67.7 | 2.3 | 1579 |
| library, blocks 64 | eager | 1.16 | 2.2 | 69.8 | 1.1 |  |
| library, blocks 64 | pt2 | 1.84 | 3.0 | 70.2 | 0.8 | 2099 |
| library, blocks 64 | onnx | 0.28 | 2.0 | 109.8 | 2.3 | 1845 |
| library, blocks 128 | eager | 1.04 | 2.1 | 70.2 | 2.1 |  |
| library, blocks 128 | pt2 | 1.63 | 2.7 | 70.8 | 1.5 | 1823 |
| library, blocks 128 | onnx | 0.25 | 2.1 | 114.1 | 3.2 | 1651 |
| library, blocks 256 | eager | 0.94 | 2.1 | 72.2 | 3.1 |  |
| library, blocks 256 | pt2 | 1.52 | 2.6 | 73.0 | 3.0 | 1685 |
| library, blocks 256 | onnx | 0.24 | 2.2 | 121.0 | 4.2 | 1554 |

**Gamma, float64**

| Method | Backend | ms, N = 1 | ms, N = 256 | ms, N = 16384 | KB / element | nodes |
|---|---|---|---|---|---|---|
| bisect-30-series | eager | 1.83 | 12.0 | 673.3 | 8.2 |  |
| bisect-30-series | pt2 | 4.10 | 14.2 | 763.4 | 8.0 | 3597 |
| bisect-30-chunked | eager | 2.96 | 13.4 | 683.9 | 2.2 |  |
| bisect-30-chunked | pt2 | 5.00 | 15.6 | 679.1 | 1.5 | 5964 |
| newton-6-chunked | eager | 1.01 | 3.1 | 140.0 | 2.2 |  |
| newton-6-chunked | pt2 | 1.70 | 3.8 | 140.2 | 1.6 | 2025 |
| library, blocks 64 | eager | 1.16 | 3.3 | 140.3 | 2.2 |  |
| library, blocks 64 | pt2 | 1.91 | 4.0 | 139.7 | 1.6 | 2281 |
| library, blocks 128 | eager | 1.04 | 3.2 | 143.7 | 4.2 |  |
| library, blocks 128 | pt2 | 1.67 | 3.9 | 144.4 | 3.1 | 2005 |
| library, blocks 256 | eager | 0.95 | 3.2 | 143.6 | 6.2 |  |
| library, blocks 256 | pt2 | 1.55 | 3.7 | 144.6 | 6.1 | 1867 |

**B4 — The final library** (`betainc` in blocks of 128, `gammainc` in one block, the beta
family by Halley on the log of the smaller tail, D8;
`results/cost-library-final.json`), against 0.6.0:

| Quantile | dtype | Backend | ms, N = 1 | ms, N = 256 | ms, N = 16384 | KB / element | nodes |
|---|---|---|---|---|---|---|---|
| beta | float32 | eager | 2.88 → 1.92 | 14.7 → 4.5 | 781.4 → 178.6 | 14.0 → 2.2 | — |
| beta | float32 | pt2 | 4.60 → 3.13 | 16.5 → 5.8 | 783.9 → 175.5 | 12.0 → 2.0 | 5523 → 3650 |
| beta | float32 | onnx | 0.91 → 0.52 | 13.9 → 3.4 | 895.3 → 190.5 | 11.7 → 3.3 | 5664 → 3502 |
| beta | float64 | eager | 2.74 → 1.89 | 24.8 → 7.2 | 1485.7 → 356.2 | 28.1 → 4.3 | — |
| beta | float64 | pt2 | 4.41 → 3.12 | 26.9 → 8.4 | 1474.6 → 358.0 | 24.1 → 4.2 | 5523 → 3886 |
| gamma | float32 | eager | 1.98 → 0.96 | 7.4 → 2.1 | 333.9 → 72.9 | 4.1 → 3.1 | — |
| gamma | float32 | pt2 | 3.10 → 1.51 | 8.2 → 2.6 | 333.0 → 73.3 | 4.0 → 3.0 | 3597 → 1673 |
| gamma | float32 | onnx | 0.57 → 0.24 | 6.2 → 2.1 | 366.9 → 119.8 | 4.2 → 4.2 | 3621 → 1554 |
| gamma | float64 | eager | 1.83 → 0.97 | 12.0 → 3.2 | 673.3 → 147.1 | 8.2 → 6.2 | — |
| gamma | float64 | pt2 | 4.10 → 1.55 | 14.2 → 3.7 | 763.4 → 144.6 | 8.0 → 6.1 | 3597 → 1855 |

Both quantiles are faster than 0.6.0 everywhere. The beta quantile: 1.4 to 1.8 times at
`N = 1` (eager mode, `.pt2`, onnxruntime), 2.8 to 4.7 times from `N = 256`. The gamma
quantile: 1.9 to 5.3 times in eager mode and `.pt2`, 2.4 to 3.1 times in onnxruntime.
Memory falls 3.5 to 6.5 times for the beta quantile; for the gamma quantile it falls by a
quarter in eager mode and `.pt2` and stays the same in onnxruntime (one block, B5). The
graphs are smaller, and exporting to ONNX (the dynamo exporter, once per model) takes 8.9 s
instead of 15.9 s for the beta quantile and 3.9 s instead of 8.7 s for the gamma quantile.
With ten Newton steps, before D8, the beta quantile took 1.39 to 1.42 times the time of
0.6.0 at `N = 1` in eager mode and `.pt2`, and its ONNX export 23.8 s.

**B3 — Exported sampling graphs** (`export_onnx(..., noise_input=True)`, no summaries, no
quantiles):

| Head | 0.6.0 | this design |
|---|---|---|
| `IndependentGamma(event_shape=1)` | 3675 | 1664 |
| `IndependentBeta(event_shape=1)` | 5685 | 3525 |
| `Dirichlet(event_shape=3)` | 11361 | 7037 |
| `PowerSpherical(event_shape=3)` | 5733 | 3572 |

**B5 — Count heads and the block of `gammainc`** (D5). The count heads keep their integer
bisection, but every step evaluates `gammainc` or `betainc`. `evaluate_heads.py`, 1024 rows,
three levels and the summaries, ms, two runs each in one session:

| Head | Backend | 0.6.0 | `gammainc` in blocks of 128 | in one block of 256 |
|---|---|---|---|---|
| `IndependentPoisson` | eager | 20.3, 20.4 | 24.2, 24.3 | 21.0, 21.0 |
| | `pt2` | 22.9, 22.9 | 27.3, 27.2 | 23.7, 23.7 |
| | AOTInductor | 16.2, 16.2 | 28.5, 28.5 | 16.5, 16.5 |
| | onnxruntime | 59.3, 67.9 | 65.4, 57.6 | 60.5, 59.1 |
| `IndependentZeroInflatedPoisson` | eager | 41.5, 41.6 | 49.2, 49.2 | 43.2, 43.0 |
| | `pt2` | 46.7, 46.9 | 55.7, 55.3 | 48.5, 48.3 |
| | AOTInductor | 32.8, 32.8 | 59.2, 59.2 | 33.5, 33.5 |
| | onnxruntime | 119.4, 140.4 | 131.4, 118.2 | 124.6, 120.6 |

Two blocks cost the AOTInductor programs 1.8 times the time of 0.6.0, against the 1.5 of the
decision rule; one block keeps every backend within 5 %. The heads that use `betainc`
(negative binomial, binomial, their zero-inflated forms, the Student-t mixture) are as fast
as in 0.6.0 or faster with blocks of 128: in onnxruntime the binomial head takes 125 ms
instead of 207 ms.

**B6 — Where the beta quantile spent its time** (D8), one thread, eager mode. One float32
call with ten Newton steps at `N = 1`: 3.96 ms, 20 095 operations; one `betainc` evaluation
0.12 ms (570 operations), one `log_beta_prefactor` 0.22 ms (1220 operations). At
`N = 16384`, one `betainc` evaluation is 23.6 ms of the 256 ms. Prototypes, ms:

| N | dtype | 0.6.0 | Newton 10 | Newton 10, hoisted | Halley 5 | Halley 6 | Halley 7 | library |
|---|---|---|---|---|---|---|---|---|
| 1 | float32 | 2.88 | 4.32 | 2.37 | 1.48 | 1.67 | 1.86 | 1.90 |
| 256 | float32 | 14.7 | 8.3 | 6.2 | 3.5 | 4.0 | 4.5 | 4.6 |
| 16384 | float32 | 781 | 284 | 251 | 139 | 150 | 174 | 183 |
| 1 | float64 | 2.74 | 4.01 | 2.34 | 1.46 | 1.64 | 1.81 | 1.86 |
| 256 | float64 | 24.8 | 11.8 | 10.0 | 5.3 | 6.3 | 7.5 | 7.3 |
| 16384 | float64 | 1486 | 534 | 509 | 281 | 310 | 361 | 358 |

Halley columns hoist the prefactor too; `library` is the final code, with the bracket and the
end rule of D8 (`results/halley.json`; 0.6.0 from `results/cost.json`). AOTInductor compiles `IndependentBeta(event_shape=2)`
with two levels and noise in 94 s and 1.1 GB (0.6.0: 120 s, 1.5 GB), `Dirichlet(event_shape=3)`
in 62 s and 1.5 GB (0.6.0: 77 s, 2.3 GB).

## Appendix C — The library against 0.6.0

`0009/library.py` reruns appendix A on the library code and on kleros 0.6.0, on the same
inputs, in one process (`results/library.json`). Largest error / p99 against scipy:

| Function | dtype | region | library | 0.6.0 | bitwise equal |
|---|---|---|---|---|---|
| `betainc` | float32 | series | 1.6e-5 / 2.1e-6 | 1.6e-5 / 2.1e-6 | 99.2 % |
| `betainc` | float64 | series | 7.7e-10 / 1.9e-13 | 7.7e-10 / 1.9e-13 | 97.1 % |
| `gammainc` | float32 | series | 4.8e-6 / 1.4e-6 | 4.8e-6 / 1.4e-6 | 99.9 % |
| `gammainc` | float64 | series | 7.9e-13 / 1.7e-13 | 7.9e-13 / 1.7e-13 | 92.7 % |
| beta quantile `\|F(Q) − q\|` | float32 | series | 6.8e-3 / 2.2e-6 | 6.8e-3 / 2.7e-6 | |
| beta quantile | float32 | Paulson | 5.6e-5 / 3.5e-5 | 5.6e-5 / 3.5e-5 | |
| beta quantile | float64 | series | 9.1e-11 / 2.2e-13 | 8.6e-6 / 4.3e-6 | |
| beta quantile | float64 | Paulson | 4.9e-6 / 3.7e-6 | 5.5e-5 / 3.3e-5 | |
| gamma quantile | float32 | series | 5.0e-3 / 1.5e-6 | 5.0e-3 / 2.1e-6 | |
| gamma quantile | float32 | Wilson–Hilferty | 2.1e-5 / 1.5e-5 | 3.9e-5 / 2.7e-5 | |
| gamma quantile | float64 | series | 8.1e-13 / 1.7e-13 | 3.2e-9 / 2.1e-9 | |

The float32 maxima of the series regions are the format floor of appendix A (`y` rounds to
a float whose cdf is that far from `q`, for both versions). In the Paulson region the
quantile solves Paulson's approximation, whose own error reaches 2.5e-4 (A1), so where each
version lands within float32 rounding moves the error by up to 2.1e-5 either way; p99 is
equal. Gradients against central differences (median / p99 relative error, float64): beta
3.3e-10 / 1.7e-8 (0.6.0: 0.26 / 2e11, the step functions of bisection), gamma 1.7e-10 /
3.1e-9 (0.6.0: 1.9e-4 / 3.2e-3).

In float32 deep in the tails, where `betainc` sums log terms of order 300 (`I` within
rounding of 1, levels outside `[1e-4, 1 − 1e-4]`), 200 000 points per seed give the same
p99.9 (1.5e-5) and p99 (3.8e-6) for both versions; their maxima differ by one quantum of the
float32 result, 1.5e-5, either way with the seed.
