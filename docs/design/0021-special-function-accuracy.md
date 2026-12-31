# 0021 — Accuracy and cost of the special functions and the root finders

- **Status**: implemented; amended 2026-12-31 (D4, the float32 error of `gammainc`)
- **Prototypes**: measured (code and results in `0021/`)
- **Date**: proposed and accepted 2026-12-12
- **Source**: Temme's uniform expansion of the incomplete gamma function (Temme [1];
  Olver et al. [2], §8.12); Chebyshev approximation and Clenshaw's recurrence (Press et
  al. [3], §5.4 and §5.8); the asymptotic series of the Mills ratio (Abramowitz and Stegun
  [4], 7.1.23). No code is taken from another library
- **Amends**: `SPEC.md` §8.7 (the binomial warning), §16.2 (scipy in `[docs]`);
  `CATALOG.md`, the binomial and mixture rows and "Special functions"

On 2026-12-12 the user asked which heads have poor exported graphs, and whether a second
implementation with ONNX `Loop` should serve them. Measured: `Loop` gives identical
outputs and graphs 10 to 35 times smaller, but runs no faster in onnxruntime, and many
runtimes run it poorly or not at all. The user stopped that direction and chose to keep
one implementation, unrolled, and to make the special functions faster and more
accurate. Decisions, all accepted the same day:

- Q1 (b): the special functions and the step counts of the root finders; one
  implementation.
- Q2 (b): relative accuracy in the tails, in log space where a function has a log form:
  about 1e-12 in float64 and 1e-5 in float32.
- Q3: the "wide" float32 errors of `IndependentTruncatedNormal` and
  `IndependentJohnsonSU` in `benchmarks/results/head_evaluation.json` are investigated
  first (D1).
- Q4: the binomial steps follow the `total_count` of the constructor (D2).
- Q5: a fast start for the Poisson quantiles (D6); measured, then replaced by option (c)
  of D6, accepted on the same day.
- Q6: the order D1, the measurement harness, D2, D3, D4 and D6, then the other
  mixtures (D5).

The user also asked for a gallery example that compares the special functions and the
`log_prob`, `cdf` and quantiles of each head with SciPy (D7).

## D1. Three quantiles that lost their digits

- **`IndependentTruncatedNormal`**: next to a bound 20 or more standard deviations from
  `loc`, the quantile is `loc + scale z` with `z` of order the distance to the bound, so
  float32 kept one ulp of `loc` (2.4e-7 relative error on a scale of 1e-7). The quantile is
  now solved for its offset `d` from the bound: with `α` the standardised bound, three
  Newton steps solve `-d(α + d/2) - log1p(d/α) + log S(α + d) - log S(α) = t`, with
  `S(x) = 1 - 1/x² + 3/x⁴ - 15/x⁶ + 105/x⁸` the Mills-ratio series and `t` the log of the
  level within the truncated mass (`log1p` and `expm1` of the two `log_ndtr`). Against
  mpmath at `α` = 25, 3.6e3 and 1e4: 1e-9 relative in float64, 1e-4 in float32. SciPy's
  `truncnorm` is itself wrong at `α = 1e4`.
- **`IndependentJohnsonSU`**: `scale · sinh(w)` overflowed in float32 for `|w| > 89`
  where the product is finite. Above `|w| = 20` it is `sign(w) exp(log scale + |w| -
  log 2)`.
- **`IndependentWeibull`, `IndependentRightCensoredWeibull`**: `scale · exp(b)` likewise
  becomes `exp(log scale + b)`, but only for `|b| > 80`: the rounding error of `exp(x)`
  is about `|x| eps`, so the log-space form everywhere raised the typical quantile error
  from 3.0e-7 to 3.8e-7. With the switch the typical error stays 3.0e-7 and the "wide"
  quantile error falls from 0.1 to 5.1e-5.

## D2. Binomial steps from the constructor

The binomial quantile bisects the integers in `(-1, n]`, which takes `⌈log₂(n + 1)⌉`
steps; 30 covered `n` up to 1e9. `bisection_steps=None`, the new default, derives the
steps from the largest `total_count` given to the constructor, or keeps 30 when there is
none. A Python `int`, fixed when the head is built: `torch.export` cannot read a buffer.
Params with a larger `total_count` would get wrong quantiles, so `_loss_warnings` and
`_export_warnings` warn and name the `bisection_steps` to pass (`SPEC.md` §8.7). For
`total_count=20` (5 steps), measured with `cost.py`:

| | ONNX nodes | eager | onnxruntime | export |
|---|---|---|---|---|
| 30 steps (before) | 18 267 | 54.9 ms | 141 ms | 121 s |
| 5 steps | 3 092 | 9.3 ms | 19.3 ms | 7.9 s |

## D3. A Chebyshev cdf for the Student's t mixture

Every bisection step of `IndependentMixtureStudentT` evaluates `K` component cdfs, each an
incomplete beta function of 512 terms. For `z ≤ 0` the cdf factors as
`F(z) = w^{ν/2} h(u)` with `w = ν/(ν + z²)` and `u = -|z|/√(ν + z²) ∈ [-1, 0]`, where `h`
is analytic on the closed interval; `F(z) = 1 - F(-z)` above. `df` is a Python float, so
`student_t_cdf_chebyshev(df, dtype)` fits `h` once, in Python float64, at 96 Chebyshev
nodes (the Lentz continued fraction of `I_x(ν/2, ½)` keeps relative accuracy there), and
keeps the fewest terms whose next six coefficients are below a quarter of the tolerance:
1e-8 in float32 and 1e-14 in float64. Clenshaw's recurrence evaluates the series in the
graph. Beyond 41 terms (float64 above about `df = 100`) it returns `None` and the head
keeps `betainc`. `cdf` itself keeps `betainc`; only the bisection uses the series.

| `df` | float32 terms | float64 terms | float64 error |
|---|---|---|---|
| 0.3 | 9 | 16 | 3e-15 |
| 1 | 10 | 18 | below SciPy's 1.7e-11 (checked against `arctan`) |
| 4 | 11 | 20 | 9e-16 |
| 30 | 16 | 26 | 2e-15 |
| 100 | 21 | 33 | 2e-15 |
| 300, 1000 | 26, 35 | `betainc` | |

For `df = 4`, `num_components=3`: 18 571 → 2 251 ONNX nodes, onnxruntime 230 → 9.9 ms,
eager 98 → 5.4 ms, export 120 → 5.8 s.

## D4. Temme's expansion of the incomplete gamma function

From `a = 300`, `gammainc` used Wilson–Hilferty: 4.4e-6 absolute in both dtypes, and its
tails were 100 % wrong in relative terms; `log_gammainc_pair` was off by 0.6 in the log.
Temme's uniform expansion replaces it:

```
Q(a, x) = Φ(-η√a) + R,   P(a, x) = Φ(η√a) - R,
R = exp(-aη²/2) / √(2πa) · Σ_k C_k(η) / a^k,   η²/2 = λ - 1 - log λ,   λ = x / a.
```

The coefficients come from the recurrence `C_k = C'_{k-1}/η + (-1)^k γ_k/(λ - 1)` (`γ_k`
those of Stirling's series), expanded with sympy: each `C_k` is `(-1)^{k+1}(2k - 1)!!/η^{2k+1}`
plus a polynomial in `1/(λ - 1)`, which cancels near `η = 0`, so a Taylor series in `η`
(20 terms) is used for `|η| ≤ ½`. `C_k(0)` matches the published values (−1/3, −1/540,
25/6048, ...). Six terms leave less than 1e-16 at `a = 300` in float64; float32 uses
three terms and ten Taylor terms. `λ - 1` is computed as `(x - a)/a`, exact near `a`.

- `log_gammainc_pair` returns `log Φ(∓η√a) + log1p(±S · m)` with the Mills-type ratio
  `m` taken in log space, so both logs keep relative accuracy far beyond the underflow of
  `P` or `Q`.
- `gammainc` needs only an absolute error and uses `Φ(η√a) - R` with one `ndtr`.
- The sums over `k` and `n` are one `matmul` of the powers (built by products, not `pow`)
  with a constant table. The Poisson head calls `gammainc` with a new `a` at every
  bisection step, so nothing depending on `a` can be hoisted there. With Horner per
  coefficient the Poisson graph grew from 7 586 to 24 088 nodes, with `pow` and `matmul` it
  served 2.5 times slower; the final form costs 10 108 nodes.

| a ≥ 300 | before (float32 / float64) | after (float32 / float64) |
|---|---|---|
| `gammainc`, absolute | 4.5e-6 / 4.4e-6 | 5.0e-7 / 1.6e-15 |
| `log_gammainc_pair`, `log P` | 0.6 / 0.6 | 1.1e-4 / 4.1e-13 |
| `log_gammainc_pair`, `log Q` | 0.11 / 0.11 | 6.3e-5 / 4.2e-13 |

(the logs relative to `max(1, |log|)`, from `accuracy.py`; `tests/test_math.py` checks
them against mpmath up to `a = 1e6`.) Cost, measured back to back on one machine:
Poisson 7 586 → 10 108 nodes, onnxruntime 95.5 → 103.9 ms, eager 24.8 → 27.0 ms; gamma
1 493 → 1 948 nodes and about the same latency.

*Amended 2026-12-31*: the float32 `gammainc` reached 3.3e-6 absolute, not 5.0e-7, just
beyond `|λ − 1| = 0.01`, where `η` left its series in `λ − 1` for the difference
`λ − 1 − log1p(λ − 1)`, which has a float32 relative error up to 2.6e-5 there (against
mpmath); the points of `accuracy.py` did not fall there. float32 now keeps the series up
to `|λ − 1| = 0.1` (`TEMME_LM1_SERIES`): its nine terms leave 2e-10 of the sum there,
and the difference beyond is off by at most 2.4e-6. float64 keeps 0.01, and its error,
1.7e-15 on the points of the table, is unchanged. Against scipy, on shapes 300 to
1e6 with the band just beyond the switch (`tests/test_accuracy_claims.py`, the "Special
functions" table of `CATALOG.md`):

| float32, a ≥ 300 | switch at 0.01 | switch at 0.1 |
|---|---|---|
| `gammainc`, absolute, the band beyond 0.01 | 3.3e-6 | 2.5e-7 |
| `gammainc`, absolute, the band beyond 0.1 | — | 2.2e-7 |
| `log_gammainc_pair`, relative to `max(1, \|log\|)` | 1.4e-5 | 2.2e-6 |

The node counts of the exported gamma, hurdle gamma,
Poisson and zero-inflated Poisson heads (2 415, 2 622, 1 230 and 1 432 with three
quantiles). The float32 CRPS of the gamma head at a relative spread of 0.01 goes from
1.4e-5 to 6.8e-6 (design 0011, addendum).

`log_gammainc_pair` keeps the split of series and continued fraction below `a = 300`
(it already computed both branches), and its series now sums 120 (float32) or 180
(float64) terms, which the split needs (`_math._split_terms`); its accuracy is
unchanged (8.4e-5 and 8.4e-13 against mpmath).

Two fixes after review. First, gradients: `torch.where` sends `0 · inf = NaN` back through
the branch it does not select, and the expansion runs on every row (with `a` clamped to
300). It now runs at `x = a` below `a = 300`, forms `η = (λ − 1)√(2 poly)` near `λ = 1`
(no square root of 0), and gives `log1p` and `log` only the arguments of their own branch.
The gradients of `gammainc` and `log_gammainc_pair` are finite again on a grid of `a`
from 0.05 to 1e6 and `x` from 1e-30 to 1e9, as they were with Wilson–Hilferty. Second,
in float32 `log Q` was NaN for `x ≫ a`: `log_pref − log Φ(−z)` subtracted two numbers of
about `aη²/2`. Where `Φ(−z)` is the small tail, the ratio `R/Φ(−z)` is now
`s/(√a M(z))` with the Mills ratio `M` of `_log_mills_lower`, where the two cancel
analytically. Against mpmath for `x` from `10⁻⁴a` to `10³a`: 6e-5 relative in float32
and 1.5e-13 in float64. The graphs grow by about 3 % (Poisson 10 108 → 10 496 nodes,
gamma 1 948 → 2 009), with the same latency within the noise of the measurement.

## D5. Newton after the bisection of the mixtures, in float64

`0021/mixture_newton.py` (normal mixtures, `K = 3`, 4 000 rows, levels 1e-4 to
1 − 1e-4) measures the largest level error `|F(Q(q)) - q|`:

| dtype, spread of the locations | 30 steps | 30 + 1 Newton | 30 + 2 Newton | 60 steps |
|---|---|---|---|---|
| float32, 1 | 4.2e-7 | 2.4e-7 | 2.4e-7 | 4.2e-7 |
| float32, 1e4 | 4.1e-3 | 2.7e-3 | 2.7e-3 | 4.1e-3 |
| float64, 1 | 4.2e-9 | 5.5e-13 | 5.5e-13 | 6.7e-16 |
| float64, 100 | 4.9e-7 | 2.3e-13 | 3.4e-14 | 8.4e-14 |
| float64, 1e4 | 2.8e-5 | 5.5e-9 | 3.3e-12 | 6.5e-12 |

float32 is at its rounding after the bisection: neither Newton nor more steps help.
Newton does not buy fewer steps either: matching the error of 30 steps takes 17 to 25
steps plus one Newton step, which costs about two cdf evaluations. What it buys is
accuracy in float64. `_math.bisect` therefore gains an optional `density` and
`newton_steps`: Newton from the midpoint of the last bracket, a step kept only where it
stays inside the bracket and lowers the residual. The mixtures use two steps in float64
and none in float32 (a choice on the dtype, fixed when traced), so float32 graphs do not
change. The bisection steps stay at 30.

## D6. Count heads: steps from `max_stddev`

The proposal was an approximate start (Cornish–Fisher for Poisson, and for the negative
binomial), a narrow bracket around it verified with two cdf evaluations, and the Cantelli
bisection as a fallback. Measured on 4 000 rates from 0.05 to 1e7, the Cornish–Fisher
start is at most one count off for `λ ≥ 5` and levels in `[1e-12, 1 - 1e-12]`, but up to
43 off for `λ < 5` and 112 at levels of 1e-30; for the negative binomial with
concentration below 1 it is off by more than the standard deviation.

In an unrolled graph the fallback is computed for every row, so start + verify + fallback
costs more than the bisection alone. Steps can only shrink where the bracket is proven
narrow for every row, and the width of every proven bracket (Cantelli, Chernoff) grows
with the standard deviation, so the worst case stays `log₂` of it. The ways forward:

- (a) keep the Cantelli bisection; no change;
- (b) a measured, unproven domain: narrow-bracket bisection only, correct wherever the
  start error was measured, wrong outside it;
- (c) a bound of the rate given to the constructor, as for the binomial (D2), with a
  warning above it.

The user chose (c). `max_stddev=` on `IndependentPoisson`, `IndependentNegativeBinomial`
and their zero-inflated heads gives the largest standard deviation `s` served; it and
`bisection_steps` exclude each other, and without either the steps stay 30. The
bracket of `_math.count_bracket` holds at most
`min(s√((1 − q)/q), s²) + s√(q/(1 − q)) + 3` integers, the lower end clamped at −1
because the mean of these counts is at most their variance. Every call derives its
steps from its own levels (`_math.count_bisection_steps`): `quantiles` from the levels
asked for, `transform_noise` from the widest levels of its dtype (`tiny` and
`1 − eps/2`); the zero-inflated heads use the largest level asked for, which bounds the
level of their count component. At `max_stddev=10`: 7 steps for the levels 0.05 to
0.95, 16 for float32 noise, 30 for float64 noise. A larger standard deviation in params
warns in the losses and on export, with the `max_stddev` to pass. The quantiles and
samples equal those of 60 steps (`tests/layers/heads/test_poisson.py`).

Measured with `cost.py`, back to back, the served default levels, `max_stddev=100`:

| Head | ONNX nodes | onnxruntime | eager | export |
|---|---|---|---|---|
| Poisson | 10 108 → 3 052 | 109 → 53 ms | 28 → 9.4 ms | 48 → 10 s |
| negative binomial | 17 751 → 5 361 | 362 → 99 ms | 81 → 32 ms | 208 → 22 s |
| zero-inflated Poisson | 10 141 → 4 765 | 119 → 37 ms | 50 → 24 ms | 57 → 15 s |
| zero-inflated negative binomial | 17 783 → 8 343 | 380 → 107 ms | 77 → 40 ms | 211 → 53 s |

## D7. The gallery example

`examples/plot_numerical_accuracy.py` compares, in float32 and float64, eight special
functions of `kleros._math` and the `log_prob`, `cdf` and quantiles of 16 heads with
SciPy. Distribution parameters and targets are rounded to the dtype and SciPy evaluates
at the rounded values, so every error is the function's own. Targets that the dtype
rounds onto a bound of the support are left out, because Kleros treats the support as
open there. The quantile error is in level: a continuous quantile within one
representable number of SciPy's counts as exact, and a count quantile on the wrong side of
a jump has the distance from the level to that jump. SciPy joins the `[docs]` extra
(`SPEC.md` §16.2). It runs in about two seconds.

## Measured and not adopted

- **Series below `a + √a + 1` and Legendre's continued fraction above, in `gammainc`.**
  It removes the float64 truncation of the 256-term series in the upper tail (1.1e-7 →
  4.1e-13), and the series needs only 120 (float32) or 180 (float64) terms below the
  split. But both branches run for every element: the Poisson graph grew from 7 586 to
  19 670 nodes and its export from 26 to 121 s; gamma from 1 493 to 3 691 nodes. Not
  adopted: the 1e-7 is in the absolute error of a probability, and `log_gammainc_pair`,
  which needs the tail, already has the continued fraction.

## Not done

- `betainc` for `ab/(a + b) > 1000` keeps Paulson's approximation: 1.1e-6 absolute in
  float64, its tails 100 % wrong relatively. Temme's expansion of the incomplete beta
  function is the counterpart of D4, and the next candidate.
- `log_betainc_lower` outside its documented `b ≤ 1` is off by up to 26 in the log; no
  caller uses it there.

## Files

- `0021/accuracy.py`: every special function against SciPy, by region and dtype;
  `results/accuracy_baseline.json` (the commit before, `PYTHONPATH` to a worktree) and
  `results/accuracy_after.json`.
- `0021/mixture_newton.py` (D5) and `0021/count_start.py` (D6).
- `0021/cost.py`: ONNX nodes, size, export time and latency per head, from
  `benchmarks/evaluate_heads.py`, with constructor arguments as `Head:max_stddev=100.0`; `results/cost_baseline.json`, `results/cost_after.json`.
  Latency varies by a factor of 1.5 between runs on this machine, so only runs back to
  back are compared.

## References

1. Temme, N. M. (1979). The asymptotic expansion of the incomplete gamma functions.
   *SIAM Journal on Mathematical Analysis* 10(4), 757–766.
2. Olver, F. W. J., Lozier, D. W., Boisvert, R. F. and Clark, C. W. (eds.) (2010).
   *NIST Handbook of Mathematical Functions*. Cambridge University Press.
3. Press, W. H., Teukolsky, S. A., Vetterling, W. T. and Flannery, B. P. (2007).
   *Numerical Recipes*, 3rd edition. Cambridge University Press.
4. Abramowitz, M. and Stegun, I. A. (1964). *Handbook of Mathematical Functions*.
   National Bureau of Standards.
