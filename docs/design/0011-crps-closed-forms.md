# 0011 — The CRPS in closed form for the heads of a family

- **Status**: accepted; addendum 2026-12-31
- **Prototypes**: measured (appendices A, B and C, code in `0011/`)
- **Date**: implemented and accepted 2026-12-08
- **Source**: the closed forms collected by Jordan et al. [2], with the original
  derivations [1, 3, 4, 5]. The R package `scoringRules` was read for the formulas, not
  run; no code is taken from it
- **Amends**: `SPEC.md` §8 (special functions), §9 (head methods), §10 (training)

Design 0010 added `DistributionHead.crps` and `kleros.losses.CRPSLoss` for one head,
`IndependentSplineQuantile`, and left the other heads to a later design (its Q6). Every
other head trains with the likelihood only. The likelihood is the efficient estimator when
the family fits, and it has one weakness: the gradient of the NLL in the target grows with
the distance of the target, so a few distant targets, or noise with heavier tails than the
family's, widen the whole fit. With 5 % of distant training targets, `IndependentNormal`
trained with `NLLLoss` misses the central quantiles by 1.02 of the interquartile range,
and its 90 % interval covers 99.7 % of clean targets (appendix B).

The continuous ranked probability score is a second proper scoring rule, whose derivative
in the target is `2F(y) − 1`, between −1 and 1. It has a published closed form for many
families. Those forms are written for evaluation in float64: they subtract terms of the
size of the target or of the mean and leave a result of the size of the spread. In float32
the published log-normal score is wrong by 7 % at a relative spread of 1e-4 and negative
for 1.7 % of the targets at 1e-6 (appendix A3), which a training loss cannot afford.

Goal: `head.crps` in closed form, accurate in float32, for every head where that is
feasible, so that `CRPSLoss` trains them; and a measurement of what the loss changes
against `NLLLoss` and against the two alternatives that need no closed form.

## The score

`CRPS(F, y) = ∫ (F(x) − 1{x ≥ y})² dx` [1], which equals `E|X − y| − ½E|X − X'|` when
`E|X|` is finite. It is non-negative, in the units of `y`, and finite whenever `E|X|` is;
for some distributions without a mean it is finite too (the Cauchy, the Student's t for
more than ½ degree of freedom), where both expectations are infinite and only the
integral defines it. For a
distribution with a bounded support, a target beyond a bound scores the value at the
bound plus its distance to it.

## Decisions

**D1 — Which heads.** Eleven heads get the score; with the spline quantile head, twelve.

| Head | Published form | What the library changes |
|---|---|---|
| `IndependentNormal` | [1] | written as `E|N(y − loc, scale²)| − scale/√π` |
| `IndependentLaplace` | [2] | `expm1` |
| `IndependentLogistic` | [2] | `softplus(−|z|)` instead of `log F(z)` |
| `IndependentCauchy` | the limit of the next row at one degree of freedom | derived; checked against quadrature |
| `IndependentStudentT`, `df > ½` | [2], for `df > 1` | D4 |
| `IndependentGumbel` | [2], as the GEV with shape 0 | D5 |
| `IndependentAsymmetricLaplace` | [2], the two-piece exponential | `expm1`, the constant from `sigmoid(±2 log κ)` |
| `IndependentLogNormal` | [3] | D3 |
| `IndependentCensoredNormal` | [2] | D3 |
| `IndependentGamma` | [4] | D3 |
| `IndependentMixtureNormal` | [5] | `hypot`, differences of locations |

**D2 — One contract.** `crps(p, y)` takes and returns original units, per element; the
class flag `has_crps` says whether it exists; the private hook is `_crps` (as design 0010).
The method is on the training path: any differentiable op, no `.item()`, no Python branch
on a tensor value.

**D3 — Centred forms.** A formula is adopted only if every term is of the size of the
result. Three published forms are not:

- *Log-normal.* `y(2Φ(w) − 1) − 2M(Φ(w − σ) + Φ(σ/√2) − 1)` is a sum of terms of size
  `M`, the mean, that leaves `σM`. For `σ < 1` the library uses
  `2y(Φ(w) − Φ(w − σ)) − (M − y)·erf((w − σ)/√2) − M·erf(σ/2)`: the difference of the two
  cdfs is the integral of the density over a width `σ`, taken by quadrature around its
  midpoint when `σ < 1e-3`; `M − y = y·expm1(log M − log y)`; `erf(σ/2)` comes from its
  series, because `torch.erf` is accurate in absolute terms only (in float32 its relative
  error reaches 2e-2 near 1e-5). For `σ ≥ 1` the published form stands, with its products formed in log space.
- *Gamma.* `y(2P(k, x) − 1) − kθ(2P(k + 1, x) − 1) − θ/B(½, k)` subtracts two terms of
  size `kθ`. With `P(k + 1, x) = P(k, x) − x·f(x)/k` it becomes
  `θ((x − k)(2P(k, x) − 1) + 2x·f(x) − 1/B(½, k))`, with `x·f(x)` from the centred
  prefactor that `log_prob` uses and `log(1/B(½, k))` from Stirling's formula.
- *Censored normal.* The published form is the normal score minus two integrals of `Φ²`
  beyond the bounds, each of the size of the distance to the bound. The library splits
  `∫_{−∞}^x Φ² = max(x, 0) + R(x)` with `R` bounded in [−0.57, 0.12], takes the linear
  parts as differences in original units and the rest as `R(z) − R(α)`.

Each of the three, and the normal mixture, is clamped at 0: the score is non-negative, and
rounding can leave a few units in the last place below it.

**D4 — Student's t for `df > ½`.** The published form holds for `df > 1`, where the mean
exists. Its last two terms are `K₁(1 + z²/ν)^{−(ν − 1)/2} − C_ν` with `K₁ = 2νc/(ν − 1)`,
both of which diverge at `ν = 1` while their sum does not. Written as
`K₁·expm1(−(ν − 1)L/2) + (K₁ − C_ν)`, with `L = log1p(z²/ν)`, the formula is continuous
through `ν = 1` (limit `−νc·L + 2νc·log 2`, the Cauchy score) and is the score down to
`ν > ½`, below which the squared tail `(1 − F)²` of the definition is not integrable. Quadrature
confirms it at `ν = 1` and `ν = 0.8` (appendix A1). For `ν ≤ ½` the score is infinite for
every target: `crps` raises `ValueError`. `has_crps` is a class flag and stays `True`.

**D5 — One new special function.** The Gumbel score needs the exponential integral, which
torch lacks. `_math.ein_exp(t)` returns `Ein(e^t)`, with `Ein(x) = ∫₀^x (1 − e^{−u})/u du`
the entire function that is left of `E₁` without its logarithm: the score is
`scale·(z − γ − log 2 + 2·Ein(e^{−z}))`, with no difference of large terms on either side.
A power series below `x = e^{1.375}`, the continued fraction of `E₁` above. Relative error
3e-7 in float32.

**D6 — The unit of `CRPSLoss`.** The loss divides the score by the unit of `y` that the
head's buffers define, through one private hook, `_crps_unit`. It is `target_scale` for
every head with that buffer (affine or scale-only), as in design 0010. The statistics of
`IndependentLogNormal` describe `log y`: its unit of `y` is `exp(target_loc)·target_scale`,
a relative spread times a typical target. Without that override the loss of a target of
size 1e6 would be 1e6 times that of the same data in other units.

**D7 — Outside the support.** `crps` returns the finite score that the definition gives.
`CRPSLoss(validate=True)` rejects such a target as `NLLLoss` does, because the check is
shared and such a target usually is an error in the data.

**D8 — Neither loss replaces the other.** `NLLLoss` stays the documented default. The
user guide states when the score is the better choice, with the numbers of appendix B.

## Not adopted (measured)

- **The published forms as they are**, for the log-normal, gamma and censored normal
  heads (D3; appendix A3).
- **A stop-gradient that sets the derivative in `y` to `2F(y) − 1` exactly.** The centred
  gamma form has a derivative in `y` whose two terms cancel for `y` below 1e-7 of the
  mean (appendix A5). Replacing the gradient by the analytic one would repair the first
  derivative and silently zero the second, in `y` and in `scale`. The limit is documented
  instead; the gradients in the distribution parameters are not affected.
- **The estimate from samples as the loss of these heads.** `E|X − y| − ½E|X − X'|` from
  two sets of 16 draws of `rsample`: its quantile error is 8 % above the closed form's on
  data of the head's family, it costs 8 to 19 times more for the cheap families, it needs
  `rsample` (the normal mixture has none), and it does not converge for the Cauchy head
  in any seed (appendix B).
- **The pinball loss on a grid of levels** through `head.quantiles`. It is the score's
  quadrature in the level. On 19 levels it matches the closed form between 0.05 and 0.95
  and is 34 % worse at 0.01 and 0.99, which no level of the grid sees; on the normal
  mixture its excess NLL needs 1642 steps instead of 167. Where quantiles are a root
  search it costs 17 ms (mixture) and 541 ms (gamma) per 4000 elements.

## Deferred

A published form exists; each needs work of its own before it meets D3.

| Head | Why not now |
|---|---|
| `IndependentTruncatedNormal` | The published form divides by the squared mass of the interval, which underflows when the interval is in a far tail; a form in the conditional cdf is needed |
| `IndependentWeibull` | `y(2F − 1) − 2λ·γ(1 + 1/k, (y/λ)^k) + λΓ(1 + 1/k)·2^{−1/k}` cancels at large concentrations; a centred form needs a relative-accuracy incomplete gamma function at a non-integer shift |
| `IndependentBeta` | Two incomplete beta functions whose difference cancels at large concentrations |
| `IndependentPoisson`, `IndependentNegativeBinomial` | Bessel and hypergeometric functions; for counts the score is the ranked probability score, a sum over integers |
| hurdle and zero-inflated heads, mixtures of Laplace and log-normal components | Forms exist or can be derived; each is a design of its own |

No closed form is known for `IndependentJohnsonSU` and for mixtures of logistic or
Student's t components (*amended by design 0026, Q7*: the Johnson SU head has one, not
implemented by decision). The score is that of one real variable: joint, directional and
nominal heads have none by definition, and last-layer heads train with `ELBOLoss`.
(`IndependentBernoulli` has a closed form — the Brier score `(y − p)²` — added later.)

## Verification

`tests/layers/heads/test_crps.py` (99 tests) and `tests/test_math.py`:

- every head against quadrature of the definition with the cdf from scipy, float64,
  `rtol=1e-6`; `d CRPS/dy = 2F(y) − 1`; non-negativity;
- float32 against float64 on the same rounded inputs (`rtol=1e-4`,
  `atol=1e-5·scale`), at raw values of scale 1 and 10; finite values and gradients
  wherever float32 holds the score; a finite gradient at `safe_value`, so that a masked
  NaN target leaves no NaN;
- identities between families: Student's t at 1 degree of freedom is the Cauchy score
  and tends to the normal score; the asymmetric Laplace at `κ = 1` is the Laplace score;
  a mixture of equal components and a censoring far away are the normal score;
- the centred forms at relative spreads of 1e-2 to 1e-6 (appendix A3), both sides of the
  log-normal switch, a location of 250000;
- targets beyond the support; `df <= ½`; `CRPSLoss` on every head, its masks, and its
  unit for scale-only and log targets;
- `_math.ein_exp`, `_math.erf_small`, `_math.normal_abs_mean` and
  `log_inverse_beta_half` against mpmath and scipy, values and gradients.

## Questions

The work was done in one pass and the choices reviewed afterwards. All eight were decided
as implemented.

| # | Question | Decision |
|---|---|---|
| Q1 | Unit of `CRPSLoss` for `IndependentLogNormal` | `exp(target_loc)·target_scale` (D6). `target_scale` alone, as for every other head, would make the loss scale with the unit of `y`. |
| Q2 | `IndependentStudentT` with `½ < df <= 1` | Supported, by continuation of the published form, verified by quadrature (D4). |
| Q3 | `df <= ½` | `ValueError` from `crps`, at the first loss call; `has_crps` stays a class flag, not an instance attribute. |
| Q4 | A target outside the support | A finite score from `crps`; rejected by `validate=True`, with the check that `NLLLoss` uses (D7). |
| Q5 | `benchmarks/evaluate_heads.py` | Unchanged: it trains with the CRPS only a head that the likelihood cannot train, so the eleven heads keep their NLL evaluation. |
| Q6 | The next version | `.. versionchanged:: 0.9.0` in the two docstrings. |
| Q7 | A gallery example | None. The user guide carries the table of appendix B. |
| Q8 | The deferred heads | Not started; each is a design of its own. The truncated normal is the closest to what exists. |

## As implemented

- **`clamp` passes no gradient at its bound.** A switch written as
  `where(t <= c, f(t.clamp(max=c)), g(t.clamp(min=c)))` has a zero gradient at `t = c`
  exactly. `ein_exp` and `log_inverse_beta_half` select their safe arguments with `where`
  instead. The same pattern was in `_math.stirling_rem` and its derivative since design
  0001: at an argument of exactly 10 their gradient was 0 instead of −8e-4. Both are
  fixed here, with a test; values are unchanged. It is a fix of its own and can be
  committed separately.
- **`_bounds.integrate_around(f, mid, half)`**: the quadrature of `_bounds.integrate`
  for an interval given by its midpoint and half-width. The width `b − a` of two rounded
  ends loses the digits of a width far below their size: 1e-3 of a width of 5e-5 around
  0.5 in float32, which was the remaining error of the narrow log-normal score.
- **Costs** (appendix C). The Student's t score pays one incomplete beta function per
  element, 9.7 ms per 4000 elements against 0.13 ms for its NLL, and the gamma score one
  incomplete gamma function, 7.0 ms against 0.6 ms. A cheaper cdf on the training path
  would be a design of its own (numerical stability comes before speed).
- **Limits that remain** (appendix A2, A5): the conditioning floor of the log-normal and
  gamma heads, which their `log_prob` shares; overflow where the mean overflows; the
  derivative of the gamma score in `y` far below the mean; an error of 1e-3 for a normal
  mixture with a component of tiny weight thousands of scales away.

## Addendum (2026-12-31): the float32 gamma score at a relative spread of 0.01

A3 measured 7e-6 for the library's gamma score at a relative spread of 0.01. Rerun on
the same rows (`accuracy.a3`) before this addendum, it gave 1.4e-5; the spreads 1e-4 and
1e-6 and the published form (2e-2) did not move. Both changes came from `_math.gammainc`
above a shape of 300, where the rows of this case lie (shapes 5000 to 15000):

- **The reference.** A3 compares float32 with the library in float64, whose
  `gammainc` then used the Wilson–Hilferty approximation (4.4e-6 absolute, design 0021,
  D4) in both precisions, so that float32 and its reference shared that error. Run at
  commit `cb8dd11` on the float32 inputs of A3, the float64 score of that time was off
  by 3.4e-6 against today's, and the float32 score by 8.4e-6 rather than 7e-6.
- **The float32 `gammainc`.** Design 0021 (D4) replaced Wilson–Hilferty with Temme's
  expansion (commit `c8ba8a9`). The same run at the commits on both sides of it gives
  8.4e-6 and 1.4e-5. Just beyond `|x/a − 1| = 0.01`, where `η` left its series for a
  float32 difference that loses digits, `gammainc` was off by 3.3e-6 absolute, and the
  rows of this case sit there, about one standard deviation from the mean.

D4 is amended: float32 now keeps the series of `η` up to `|x/a − 1| = 0.1`, which
brings `gammainc` to 2.5e-7 at no cost in nodes. `0011/gamma_floor.py` compares the
error of each row with the change of the score that rounding `y` to float32 alone
causes, `|2F(y) − 1|·|y|·2⁻²⁴` relative to the same denominator:

| On the 20000 rows of A3 at 0.01 | median | largest |
|---|---|---|
| the library's float32 score against float64, before | 1.7e-6 | 1.4e-5 |
| the same, after | 1.6e-6 | 6.8e-6 |
| the rounding of `y` to float32 | 5.6e-6 | 9.0e-6 |

The largest error is now below the largest change that the rounding of `y` makes; 1.6 %
of the rows still exceed twice their own, rows where `2F(y) − 1` is near 0 and the
rounding changes the score little. The float32 `gammainc` in the bulk (shapes 300 to
1e5, six standard deviations either side of the mean) is off by 1.7e-7, against 1.4e-6
before (`gamma_floor.py`, against mpmath). The Notes of `IndependentGamma` quote 6.8e-6,
and `test_concentrated_gamma_keeps_its_accuracy` (shapes 5000 to 15000, 4000 rows, 6.4e-6
to 7.0e-6 over seeds 0 to 5) bounds the error at 1e-5 rather than 1e-4.

## References

1. T. Gneiting and A. E. Raftery. Strictly proper scoring rules, prediction, and
   estimation. *Journal of the American Statistical Association* 102(477), 359–378, 2007.
   doi:10.1198/016214506000001437
2. A. Jordan, F. Krüger and S. Lerch. Evaluating probabilistic forecasts with
   scoringRules. *Journal of Statistical Software* 90(12), 2019.
   doi:10.18637/jss.v090.i12
3. S. Baran and S. Lerch. Log-normal distribution based ensemble model output statistics
   models for probabilistic wind-speed forecasting. *Quarterly Journal of the Royal
   Meteorological Society* 141(691), 2289–2299, 2015. doi:10.1002/qj.2521
4. M. Scheuerer and D. Möller. Probabilistic wind speed forecasting on a grid based on
   ensemble model output statistics. *The Annals of Applied Statistics* 9(3), 1328–1349,
   2015. doi:10.1214/15-AOAS843
5. E. P. Grimit, T. Gneiting, V. J. Berrocal and N. A. Johnson. The continuous ranked
   probability score for circular variables and its application to mesoscale forecast
   ensemble verification. *Quarterly Journal of the Royal Meteorological Society*
   132(621C), 2925–2942, 2006. doi:10.1256/qj.05.235

## Appendix A — Accuracy

`0011/accuracy.py`, results in `0011/results/accuracy.json`. 20000 rows per case unless
stated; errors are the largest relative error over the rows, relative to
`max(score, 1e-3·scale)`.

**A1 — float64 against quadrature** of the definition, with the cdf from scipy: between
4e-16 and 2e-13 for the fourteen cases (the eleven heads, with the Student's t at 3, 1
and 0.8 degrees of freedom and two censoring intervals).

**A2 — float32 against float64** on the same rounded inputs, at raw values of scale 1, 10
and 30. No value is negative or non-finite in any case.

| Head | scale 1 | scale 10 | scale 30 |
|---|---|---|---|
| normal, Laplace, logistic, Cauchy, Gumbel, asymmetric Laplace | 2e-7 to 8e-7 | 2e-7 to 9e-7 | 2e-7 to 8e-7 |
| Student's t (3, 1, 0.8 degrees of freedom) | 4e-7 to 1.1e-6 | 3e-7 to 1.1e-6 | 4e-7 to 1.2e-6 |
| censored normal | 3e-5 to 4e-5 | 5e-5 | 4e-5 to 9e-5 |
| normal mixture, 3 components | 1.8e-6 | 1.1e-3 | 1.7e-3 |
| log-normal | 4.8e-6 | 1.3 (`log_prob`: 0.42) | 1.4 (`log_prob`: 0.65) |
| gamma | 1.2e-5 | 0.88 (`log_prob`: 0.81) | 1.3 (`log_prob`: 14) |

The censored normal's error is absolute, 1e-7 of the scale, on scores close to 0. The
last two rows are the conditioning of the inputs, not of the formula: at these raw values
the relative spread of the distribution is below the resolution of `log y` (log-normal)
or of `y` (gamma) in float32, and `log_prob` loses its digits on the same rows. The
log-normal score overflows float32 in 956 and 5878 of the rows, where its mean does, and
the asymmetric Laplace score in 153 rows at scale 30, where `scale·κ` does.

**A3 — Narrow distributions**: relative spreads of 1e-2, 1e-4 and 1e-6, the library's
form and the published one in float32, against float64.

| Head | library | published | published, negative values |
|---|---|---|---|
| log-normal | 9e-7, 9e-7, 9e-7 | 7e-4, 6.5e-2, 4.5 | 0, 0, 1.7 % of rows |
| gamma (relative spread `1/√k`) | 7e-6, 8e-4, 8e-2 | 2e-2, 1.0, 1.0 | 0, 0.7 %, 5.5 % |
| censored normal, `[−0.5, 1.5]` | 1.4e-5, 8e-7, 7e-7 | 7e-4, 2.4e-4, 7e-7 | 0.5 %, 0.005 %, 0 |
| the other heads | 2e-7 to 1.2e-5 | the same within a factor of 3 | 0 |

The gamma score at a relative spread of 1e-4 and below is at the resolution of `y`
itself: the spread is `eps·y` at 1e-7.
*Amended by the addendum below*: the library's gamma score at 0.01 was 1.4e-5 after
design 0021 (D4), and is 6.8e-6 since D4 was amended.

**A4 — A large location** (`target_loc = 250000`, `target_scale = 0.5`): 1.5e-7 to 1.8e-6
for the ten cases with a location and no bound.

**A5 — Gradients at raw values of scale 30.** The largest gradient of the score in a raw
value is between 1 and 31 for the six location and scale heads, the censored normal and
the mixture, where that of the NLL is between 1e6 and 4e7; `|d CRPS/dy| ≤ 1` for all of
them. The asymmetric Laplace score is proportional to `scale·κ` and so is its gradient
(up to 1.5e30 on the rows kept); it has no non-finite gradient where its NLL has 41.
Two heads have non-finite gradients: the log-normal on 16 rows where the mean overflows,
and the gamma on 45 rows with a concentration above 1e32. The derivative of the gamma
score in `y` reaches 3.6e27 for `y` far below the mean (D3, "Not adopted").

**A6 — The gradient in the raw values**, float32 against float64, raw values of scale 1:
1e-7 to 2e-6; 8e-6 for the log-normal and 2.4e-5 for the gamma head.

## Appendix B — Fits

`0011/fit.py`, results in `0011/results/fit.json` and `lr-*.json`; `0011/tables.py` prints
the tables. The setting of design 0010: `x` uniform on [−2, 2], 4000 training rows and
20000 test rows, a network with two hidden layers of 64 units, full-batch Adam at a
learning rate of 3e-3, 2000 steps, three seeds, `estimate_target_stats_` on the training
targets. Nineteen tasks:

- **the head's own family** (11): targets drawn from the family of the head that is
  fitted, with location `sin(2x)` and scale `0.2 + 0.15|x|` (positive parameters for the
  log-normal and gamma heads, censoring at 0, and two normal modes with weights 0.3 and
  0.7 fitted by a mixture of three components);
- **5 % outliers in training** (6): the same, with 5 % of the training targets replaced
  by a normal draw of ten times the scale; the test targets are clean;
- **another family's noise** (2): Gumbel and Student's t (3 degrees of freedom) noise
  fitted by `IndependentNormal`.

Four losses: `NLLLoss`; `CRPSLoss`; the score estimated from two sets of 16 draws of
`rsample`; twice the mean pinball loss of `head.quantiles` at the 19 levels `i/20`. The
last is not run for the gamma head (0.5 s per step).

Columns: the error of the fitted quantiles in units of the interquartile range of the
true distribution, at the levels 0.05 to 0.95 (central, mean ± standard deviation over the
seeds) and at 0.01 and 0.99 (extreme); the excess test CRPS in per cent of the CRPS of
the true distribution; the excess test NLL in nats; the coverage of the 90 % interval;
the central error after 250, 500 and 1000 steps; the first recorded step (every 25) from
which the excess CRPS stays below 5 % and the excess NLL below 0.05 nats, averaged over
the seeds; the largest gradient norm of the 2000 steps. No run had a non-finite loss or
gradient.

| Task | Loss | central | extreme | excess CRPS | excess NLL | coverage of 90 % | central at 250, 500, 1000 steps | steps to 5 % excess CRPS | steps to 0.05 excess NLL | largest gradient norm |
|---|---|---|---|---|---|---|---|---|---|---|
| normal | `NLLLoss` | 0.042 ± 0.003 | 0.062 | 0.22 % | 0.0030 | 0.895 | 0.047, 0.043, 0.042 | 58 | 58 | 1.41 |
| normal | **`CRPSLoss`** | 0.042 ± 0.007 | 0.068 | 0.19 % | 0.0031 | 0.895 | 0.055, 0.046, 0.045 | 67 | 75 | 0.45 |
| normal | CRPS from 2 × 16 draws | 0.053 ± 0.011 | 0.075 | 0.32 % | 0.0044 | 0.898 | 0.063, 0.057, 0.048 | 67 | 67 | 0.375 |
| normal | pinball, 19 levels | 0.052 ± 0.009 | 0.077 | 0.28 % | 0.0042 | 0.895 | 0.055, 0.048, 0.050 | 67 | 75 | 0.33 |
| Laplace | `NLLLoss` | 0.047 ± 0.006 | 0.103 | 0.14 % | 0.0026 | 0.902 | 0.051, 0.047, 0.045 | 50 | 50 | 1.49 |
| Laplace | **`CRPSLoss`** | 0.048 ± 0.006 | 0.102 | 0.16 % | 0.0030 | 0.901 | 0.054, 0.051, 0.046 | 67 | 67 | 0.452 |
| Laplace | CRPS from 2 × 16 draws | 0.046 ± 0.006 | 0.096 | 0.14 % | 0.0028 | 0.899 | 0.065, 0.066, 0.060 | 67 | 75 | 0.279 |
| Laplace | pinball, 19 levels | 0.050 ± 0.005 | 0.112 | 0.16 % | 0.0030 | 0.902 | 0.056, 0.052, 0.048 | 67 | 67 | 0.389 |
| logistic | `NLLLoss` | 0.040 ± 0.004 | 0.068 | 0.16 % | 0.0026 | 0.901 | 0.040, 0.039, 0.040 | 50 | 50 | 0.997 |
| logistic | **`CRPSLoss`** | 0.040 ± 0.006 | 0.071 | 0.16 % | 0.0027 | 0.901 | 0.043, 0.038, 0.039 | 50 | 50 | 0.375 |
| logistic | CRPS from 2 × 16 draws | 0.049 ± 0.011 | 0.089 | 0.20 % | 0.0035 | 0.896 | 0.051, 0.048, 0.044 | 50 | 50 | 0.236 |
| logistic | pinball, 19 levels | 0.042 ± 0.005 | 0.076 | 0.18 % | 0.0029 | 0.900 | 0.044, 0.041, 0.039 | 50 | 50 | 0.402 |
| Student t, 3 df | `NLLLoss` | 0.040 ± 0.007 | 0.106 | 0.12 % | 0.0020 | 0.901 | 0.048, 0.041, 0.041 | 50 | 50 | 1.2 |
| Student t, 3 df | **`CRPSLoss`** | 0.040 ± 0.006 | 0.109 | 0.10 % | 0.0019 | 0.900 | 0.053, 0.044, 0.040 | 67 | 67 | 0.427 |
| Student t, 3 df | CRPS from 2 × 16 draws | 0.057 ± 0.005 | 0.145 | 0.18 % | 0.0035 | 0.902 | 0.062, 0.047, 0.051 | 58 | 67 | 0.299 |
| Student t, 3 df | pinball, 19 levels | 0.041 ± 0.007 | 0.110 | 0.11 % | 0.0019 | 0.901 | 0.053, 0.045, 0.041 | 67 | 67 | 0.641 |
| Gumbel | `NLLLoss` | 0.037 ± 0.004 | 0.057 | 0.15 % | 0.0025 | 0.902 | 0.041, 0.039, 0.039 | 83 | 83 | 4.85 |
| Gumbel | **`CRPSLoss`** | 0.040 ± 0.005 | 0.068 | 0.16 % | 0.0031 | 0.900 | 0.048, 0.040, 0.041 | 75 | 83 | 0.538 |
| Gumbel | CRPS from 2 × 16 draws | 0.044 ± 0.010 | 0.075 | 0.18 % | 0.0034 | 0.899 | 0.055, 0.046, 0.044 | 67 | 83 | 0.538 |
| Gumbel | pinball, 19 levels | 0.042 ± 0.007 | 0.072 | 0.17 % | 0.0036 | 0.899 | 0.048, 0.042, 0.044 | 75 | 83 | 0.554 |
| Cauchy | `NLLLoss` | 0.655 ± 0.946 | 6.001 | 1.94 % | 0.1393 | 0.917 | 10.868, 4.388, 3.500 | 2 of 3 seeds | 2 of 3 seeds | 522 |
| Cauchy | **`CRPSLoss`** | 0.857 ± 1.288 | 7.431 | 4.25 % | 0.2529 | 0.918 | 1.974, 1.548, 1.204 | 2 of 3 seeds | 2 of 3 seeds | 5.06 |
| Cauchy | CRPS from 2 × 16 draws | 25.861 ± 33.957 | 275.940 | 91.63 % | 2.1190 | 0.705 | 23.012, 51.006, 286.307 | never | never | 4.74e+04 |
| Cauchy | pinball, 19 levels | 0.719 ± 1.045 | 6.281 | 2.92 % | 0.1946 | 0.917 | 3.509, 2.734, 1.331 | 2 of 3 seeds | 2 of 3 seeds | 5.29 |
| asymmetric Laplace | `NLLLoss` | 0.059 ± 0.005 | 0.136 | 0.18 % | 0.0041 | 0.899 | 0.049, 0.050, 0.049 | 50 | 67 | 1.26 |
| asymmetric Laplace | **`CRPSLoss`** | 0.060 ± 0.013 | 0.135 | 0.22 % | 0.0049 | 0.900 | 0.069, 0.057, 0.057 | 58 | 158 | 0.571 |
| asymmetric Laplace | CRPS from 2 × 16 draws | 0.059 ± 0.014 | 0.159 | 0.20 % | 0.0066 | 0.900 | 0.085, 0.060, 0.063 | 58 | 208 | 0.568 |
| asymmetric Laplace | pinball, 19 levels | 0.060 ± 0.003 | 0.144 | 0.18 % | 0.0049 | 0.900 | 0.077, 0.060, 0.056 | 58 | 217 | 0.601 |
| log-normal | `NLLLoss` | 0.048 ± 0.006 | 0.085 | 0.24 % | 0.0039 | 0.895 | 0.046, 0.046, 0.044 | 50 | 50 | 1.36 |
| log-normal | **`CRPSLoss`** | 0.047 ± 0.003 | 0.086 | 0.21 % | 0.0035 | 0.895 | 0.052, 0.050, 0.047 | 50 | 67 | 0.373 |
| log-normal | CRPS from 2 × 16 draws | 0.046 ± 0.006 | 0.089 | 0.18 % | 0.0031 | 0.895 | 0.059, 0.056, 0.059 | 50 | 67 | 0.278 |
| log-normal | pinball, 19 levels | 0.047 ± 0.003 | 0.089 | 0.22 % | 0.0036 | 0.894 | 0.053, 0.050, 0.050 | 50 | 67 | 0.232 |
| gamma | `NLLLoss` | 0.040 ± 0.009 | 0.071 | 0.15 % | 0.0023 | 0.894 | 0.057, 0.042, 0.038 | 50 | 50 | 1.33 |
| gamma | **`CRPSLoss`** | 0.044 ± 0.006 | 0.075 | 0.20 % | 0.0034 | 0.894 | 0.069, 0.045, 0.043 | 50 | 58 | 0.446 |
| gamma | CRPS from 2 × 16 draws | 0.047 ± 0.004 | 0.073 | 0.23 % | 0.0038 | 0.895 | 0.078, 0.060, 0.046 | 50 | 58 | 0.474 |
| censored normal | `NLLLoss` | 0.024 ± 0.002 | 0.035 | 0.19 % | 0.0020 | 0.945 | 0.022, 0.022, 0.022 | 83 | 83 | 2.28 |
| censored normal | **`CRPSLoss`** | 0.024 ± 0.002 | 0.040 | 0.22 % | 0.0034 | 0.945 | 0.024, 0.023, 0.023 | 108 | 117 | 0.429 |
| censored normal | CRPS from 2 × 16 draws | 0.025 ± 0.005 | 0.042 | 0.25 % | 0.0035 | 0.944 | 0.032, 0.021, 0.024 | 100 | 117 | 0.423 |
| censored normal | pinball, 19 levels | 0.023 ± 0.003 | 0.042 | 0.20 % | 0.0035 | 0.945 | 0.024, 0.024, 0.023 | 108 | 117 | 0.455 |
| bimodal | `NLLLoss` | 0.016 ± 0.004 | 0.016 | 0.23 % | 0.0076 | 0.897 | 0.013, 0.013, 0.013 | 50 | 75 | 1.6 |
| bimodal | **`CRPSLoss`** | 0.021 ± 0.008 | 0.015 | 0.46 % | 0.0090 | 0.897 | 0.022, 0.016, 0.015 | 50 | 167 | 0.268 |
| bimodal | pinball, 19 levels | 0.016 ± 0.005 | 0.128 | 0.24 % | 0.0322 | 0.900 | 0.042, 0.038, 0.027 | 58 | 1642 | 8.71 |
| normal, 5 % outliers in training | `NLLLoss` | 1.022 ± 0.073 | 2.282 | 27.26 % | 0.4270 | 0.997 | 1.069, 1.063, 1.052 | never | never | 2.69 |
| normal, 5 % outliers in training | **`CRPSLoss`** | 0.065 ± 0.013 | 0.129 | 0.34 % | 0.0072 | 0.919 | 0.076, 0.072, 0.068 | 58 | 58 | 0.348 |
| normal, 5 % outliers in training | CRPS from 2 × 16 draws | 0.076 ± 0.016 | 0.144 | 0.45 % | 0.0092 | 0.921 | 0.086, 0.074, 0.068 | 58 | 58 | 0.296 |
| normal, 5 % outliers in training | pinball, 19 levels | 0.059 ± 0.014 | 0.111 | 0.32 % | 0.0062 | 0.916 | 0.071, 0.065, 0.062 | 58 | 58 | 0.382 |
| Laplace, 5 % outliers in training | `NLLLoss` | 0.328 ± 0.033 | 0.958 | 1.86 % | 0.0418 | 0.953 | 0.329, 0.324, 0.323 | 50 | 525 | 1.53 |
| Laplace, 5 % outliers in training | **`CRPSLoss`** | 0.136 ± 0.020 | 0.384 | 0.47 % | 0.0105 | 0.925 | 0.143, 0.140, 0.137 | 50 | 58 | 0.387 |
| Laplace, 5 % outliers in training | CRPS from 2 × 16 draws | 0.134 ± 0.030 | 0.371 | 0.47 % | 0.0104 | 0.924 | 0.144, 0.141, 0.146 | 50 | 58 | 0.24 |
| Laplace, 5 % outliers in training | pinball, 19 levels | 0.120 ± 0.015 | 0.327 | 0.48 % | 0.0097 | 0.922 | 0.120, 0.120, 0.120 | 50 | 58 | 0.388 |
| logistic, 5 % outliers in training | `NLLLoss` | 0.196 ± 0.026 | 0.491 | 1.33 % | 0.0326 | 0.947 | 0.200, 0.200, 0.198 | 50 | 58 | 0.979 |
| logistic, 5 % outliers in training | **`CRPSLoss`** | 0.088 ± 0.011 | 0.208 | 0.42 % | 0.0087 | 0.922 | 0.091, 0.088, 0.087 | 50 | 50 | 0.382 |
| logistic, 5 % outliers in training | CRPS from 2 × 16 draws | 0.079 ± 0.023 | 0.176 | 0.39 % | 0.0078 | 0.919 | 0.097, 0.100, 0.101 | 50 | 50 | 0.231 |
| logistic, 5 % outliers in training | pinball, 19 levels | 0.077 ± 0.010 | 0.177 | 0.36 % | 0.0071 | 0.919 | 0.078, 0.078, 0.077 | 50 | 50 | 0.254 |
| Student t, 3 df, 5 % outliers in training | `NLLLoss` | 0.110 ± 0.013 | 0.346 | 0.40 % | 0.0090 | 0.922 | 0.114, 0.112, 0.108 | 58 | 58 | 1.42 |
| Student t, 3 df, 5 % outliers in training | **`CRPSLoss`** | 0.110 ± 0.013 | 0.349 | 0.41 % | 0.0093 | 0.923 | 0.116, 0.115, 0.111 | 58 | 58 | 0.355 |
| Student t, 3 df, 5 % outliers in training | CRPS from 2 × 16 draws | 0.117 ± 0.001 | 0.370 | 0.46 % | 0.0102 | 0.923 | 0.109, 0.109, 0.115 | 58 | 58 | 0.261 |
| Student t, 3 df, 5 % outliers in training | pinball, 19 levels | 0.094 ± 0.015 | 0.293 | 0.33 % | 0.0072 | 0.919 | 0.100, 0.096, 0.097 | 58 | 58 | 0.313 |
| Gumbel, 5 % outliers in training | `NLLLoss` | 3.510 ± 0.264 | 8.220 | 148.83 % | 1.1765 | 1.000 | 3.021, 3.198, 3.396 | never | never | 8.46e+05 |
| Gumbel, 5 % outliers in training | **`CRPSLoss`** | 0.084 ± 0.013 | 0.185 | 0.40 % | 0.0110 | 0.926 | 0.090, 0.082, 0.083 | 75 | 83 | 0.581 |
| Gumbel, 5 % outliers in training | CRPS from 2 × 16 draws | 0.080 ± 0.020 | 0.170 | 0.42 % | 0.0104 | 0.923 | 0.096, 0.089, 0.090 | 75 | 83 | 0.585 |
| Gumbel, 5 % outliers in training | pinball, 19 levels | 0.075 ± 0.010 | 0.160 | 0.35 % | 0.0089 | 0.922 | 0.079, 0.072, 0.076 | 75 | 83 | 0.605 |
| asymmetric Laplace, 5 % outliers in training | `NLLLoss` | 0.280 ± 0.017 | 0.851 | 1.93 % | 0.0566 | 0.955 | 0.285, 0.283, 0.278 | 58 | never | 1.14 |
| asymmetric Laplace, 5 % outliers in training | **`CRPSLoss`** | 0.126 ± 0.001 | 0.356 | 0.56 % | 0.0157 | 0.929 | 0.126, 0.123, 0.123 | 50 | 75 | 0.571 |
| asymmetric Laplace, 5 % outliers in training | CRPS from 2 × 16 draws | 0.118 ± 0.022 | 0.355 | 0.48 % | 0.0168 | 0.928 | 0.127, 0.128, 0.120 | 50 | 100 | 0.563 |
| asymmetric Laplace, 5 % outliers in training | pinball, 19 levels | 0.106 ± 0.013 | 0.296 | 0.45 % | 0.0111 | 0.923 | 0.108, 0.103, 0.132 | 50 | 117 | 0.599 |
| Gumbel noise, normal head | `NLLLoss` | 0.138 ± 0.003 | 0.606 | 1.47 % | 0.0936 | 0.925 | 0.139, 0.138, 0.138 | 50 | never | 1.41 |
| Gumbel noise, normal head | **`CRPSLoss`** | 0.148 ± 0.003 | 0.680 | 0.89 % | 0.1079 | 0.898 | 0.150, 0.149, 0.148 | 75 | never | 0.265 |
| Gumbel noise, normal head | CRPS from 2 × 16 draws | 0.145 ± 0.004 | 0.669 | 0.92 % | 0.1049 | 0.902 | 0.143, 0.145, 0.144 | 67 | never | 0.263 |
| Gumbel noise, normal head | pinball, 19 levels | 0.152 ± 0.004 | 0.687 | 0.90 % | 0.1113 | 0.895 | 0.152, 0.150, 0.149 | 75 | never | 0.277 |
| Student t noise (3 df), normal head | `NLLLoss` | 0.216 ± 0.024 | 0.523 | 2.35 % | 0.1733 | 0.922 | 0.201, 0.200, 0.199 | 50 | never | 1.43 |
| Student t noise (3 df), normal head | **`CRPSLoss`** | 0.093 ± 0.003 | 1.074 | 0.44 % | 0.2644 | 0.868 | 0.095, 0.089, 0.088 | 58 | never | 0.338 |
| Student t noise (3 df), normal head | CRPS from 2 × 16 draws | 0.091 ± 0.007 | 1.051 | 0.49 % | 0.2563 | 0.871 | 0.104, 0.095, 0.089 | 58 | never | 0.27 |
| Student t noise (3 df), normal head | pinball, 19 levels | 0.097 ± 0.002 | 1.112 | 0.40 % | 0.2811 | 0.863 | 0.104, 0.098, 0.096 | 58 | never | 0.495 |

**Ratios to `NLLLoss`**, geometric means over the tasks of a group:

| Tasks | Loss | central | extreme | excess CRPS | excess NLL |
|---|---|---|---|---|---|
| the head's own family, without the Cauchy task | **`CRPSLoss`** (10 tasks) | 1.05 | 1.05 | 1.11 | 1.17 |
| the head's own family, without the Cauchy task | CRPS from 2 × 16 draws (9 tasks) | 1.13 | 1.17 | 1.21 | 1.39 |
| the head's own family, without the Cauchy task | pinball, 19 levels (9 tasks) | 1.05 | 1.41 | 1.06 | 1.41 |
| 5 % outliers in training | **`CRPSLoss`** (6 tasks) | 0.22 | 0.21 | 0.10 | 0.12 |
| 5 % outliers in training | CRPS from 2 × 16 draws (6 tasks) | 0.22 | 0.21 | 0.10 | 0.12 |
| 5 % outliers in training | pinball, 19 levels (6 tasks) | 0.20 | 0.18 | 0.08 | 0.10 |
| another family's noise, normal head | **`CRPSLoss`** (2 tasks) | 0.68 | 1.52 | 0.34 | 1.33 |
| another family's noise, normal head | CRPS from 2 × 16 draws (2 tasks) | 0.67 | 1.49 | 0.36 | 1.29 |
| another family's noise, normal head | pinball, 19 levels (2 tasks) | 0.71 | 1.55 | 0.32 | 1.39 |

Readings:

- **The family fits.** `NLLLoss` is ahead, as the efficient estimator should be: the
  score's quantile error is 5 % higher after 2000 steps, 20 % higher after 250 and 30 %
  higher after 100, and it reaches an excess CRPS of 5 % after 64 steps on average
  instead of 57, and an excess NLL of 0.05 nats after 91 instead of 62 (ten tasks, without
  the Cauchy one). The largest gradient norm is 0.27 to 0.57 under the score and 1.0 to
  4.8 under the NLL.
- **Distant targets.** The score divides the quantile error by 4.5 and the excess CRPS by
  10 on average. The effect is the size of the family's weakness: a factor of 16 for the
  normal head (1.022 to 0.065) and 42 for the Gumbel head, whose NLL has an exponential
  term in the target (3.51 to 0.084, gradient norms up to 8e5); 2.4 for the Laplace and
  2.2 for the logistic head; none for the Student's t head, which absorbs the targets
  under either loss (0.110 and 0.110).
- **The family does not fit.** The score fits the centre (0.216 to 0.093 on Student's t
  noise) and gives up the tails: the error at the levels 0.01 and 0.99 doubles (0.52 to
  1.07) and the 90 % interval covers 86.8 % instead of 92.2 %. On Gumbel noise, where the
  misfit is a skew, the NLL has the better quantiles (0.138 against 0.148) and the score
  the better calibrated interval (89.8 % against 92.5 %).
- **The Cauchy task** is left out of the ratios. In one seed of three the largest
  training target sets `target_scale`, the head starts 917 interquartile ranges wide,
  and no loss recovers within 2000 steps (1.7 to 2.3). In the two other seeds the NLL and
  the closed form agree (0.10 to 0.12). The estimate from samples has no finite mean to
  estimate and fails in all three (1.4 to 65).
- **The estimate from samples** equals the closed form under outliers and misfit, and is
  8 % behind it when the family fits. **The pinball loss** equals it between its levels
  and is behind beyond them when the family fits or does not; with distant training
  targets it is slightly ahead at every level (extreme error 0.18 against 0.21, as ratios
  to `NLLLoss`).

**Learning rate.** `NLLLoss` / `CRPSLoss` at four rates, the same tasks and seeds. No run
had a non-finite step.

**central quantile error, `NLLLoss` / `CRPSLoss`**

| Task | lr = 0.001 | lr = 0.003 | lr = 0.01 | lr = 0.03 |
|---|---|---|---|---|
| normal | 0.042 / 0.052 | 0.042 / 0.042 | 0.045 / 0.044 | 0.048 / 0.046 |
| Laplace | 0.045 / 0.046 | 0.047 / 0.048 | 0.051 / 0.054 | 0.061 / 0.061 |
| logistic | 0.039 / 0.039 | 0.040 / 0.040 | 0.046 / 0.046 | 0.052 / 0.061 |
| Student t, 3 df | 0.039 / 0.039 | 0.040 / 0.040 | 0.045 / 0.049 | 0.058 / 0.053 |
| Gumbel | 0.037 / 0.040 | 0.037 / 0.040 | 0.036 / 0.042 | 0.049 / 0.053 |
| Cauchy | 1.307 / 0.593 | 0.655 / 0.857 | 0.457 / 0.481 | 0.689 / 0.582 |
| asymmetric Laplace | 0.049 / 0.056 | 0.059 / 0.060 | 0.063 / 0.062 | 0.069 / 0.063 |
| log-normal | 0.043 / 0.048 | 0.048 / 0.047 | 0.048 / 0.055 | 0.069 / 0.053 |
| gamma | 0.037 / 0.044 | 0.040 / 0.044 | 0.067 / 0.056 | 0.046 / 0.052 |
| censored normal | 0.022 / 0.024 | 0.024 / 0.024 | 0.025 / 0.026 | 0.030 / 0.029 |
| bimodal | 0.013 / 0.015 | 0.016 / 0.021 | 0.018 / 0.025 | 0.020 / 0.026 |
| normal, 5 % outliers in training | 1.058 / 0.067 | 1.022 / 0.065 | 0.986 / 0.067 | 71.090 / 0.071 |
| Laplace, 5 % outliers in training | 0.323 / 0.136 | 0.328 / 0.136 | 0.310 / 0.135 | 0.308 / 0.140 |
| logistic, 5 % outliers in training | 0.198 / 0.088 | 0.196 / 0.088 | 0.197 / 0.089 | 0.196 / 0.095 |
| Student t, 3 df, 5 % outliers in training | 0.111 / 0.110 | 0.110 / 0.110 | 0.109 / 0.109 | 0.111 / 0.113 |
| Gumbel, 5 % outliers in training | 3.307 / 0.085 | 3.510 / 0.084 | 3.943 / 0.086 | 12.661 / 0.087 |
| asymmetric Laplace, 5 % outliers in training | 0.280 / 0.122 | 0.280 / 0.126 | 0.287 / 0.121 | 0.291 / 0.130 |
| Gumbel noise, normal head | 0.137 / 0.148 | 0.138 / 0.148 | 0.140 / 0.152 | 0.147 / 0.151 |
| Student t noise (3 df), normal head | 0.200 / 0.088 | 0.216 / 0.093 | 0.225 / 0.101 | 0.201 / 0.099 |

**excess CRPS, `NLLLoss` / `CRPSLoss`**

| Task | lr = 0.001 | lr = 0.003 | lr = 0.01 | lr = 0.03 |
|---|---|---|---|---|
| normal | 0.21 % / 0.29 % | 0.22 % / 0.19 % | 0.22 % / 0.22 % | 0.26 % / 0.27 % |
| Laplace | 0.13 % / 0.13 % | 0.14 % / 0.16 % | 0.19 % / 0.21 % | 0.34 % / 0.33 % |
| logistic | 0.15 % / 0.15 % | 0.16 % / 0.16 % | 0.25 % / 0.24 % | 0.34 % / 0.41 % |
| Student t, 3 df | 0.09 % / 0.08 % | 0.12 % / 0.10 % | 0.17 % / 0.19 % | 0.21 % / 0.24 % |
| Gumbel | 0.14 % / 0.15 % | 0.15 % / 0.16 % | 0.15 % / 0.19 % | 0.29 % / 0.29 % |
| Cauchy | 5.16 % / 2.18 % | 1.94 % / 4.25 % | 1.08 % / 1.46 % | 1.84 % / 3.78 % |
| asymmetric Laplace | 0.14 % / 0.18 % | 0.18 % / 0.22 % | 0.25 % / 0.20 % | 0.33 % / 0.21 % |
| log-normal | 0.17 % / 0.19 % | 0.24 % / 0.21 % | 0.22 % / 0.29 % | 0.51 % / 0.26 % |
| gamma | 0.13 % / 0.20 % | 0.15 % / 0.20 % | 0.46 % / 0.34 % | 0.23 % / 0.31 % |
| censored normal | 0.14 % / 0.19 % | 0.19 % / 0.22 % | 0.25 % / 0.26 % | 0.37 % / 0.38 % |
| bimodal | 0.16 % / 0.29 % | 0.23 % / 0.46 % | 0.34 % / 0.73 % | 0.33 % / 0.61 % |
| normal, 5 % outliers in training | 28.12 % / 0.36 % | 27.26 % / 0.34 % | 26.11 % / 0.40 % | 6479.80 % / 0.39 % |
| Laplace, 5 % outliers in training | 1.78 % / 0.47 % | 1.86 % / 0.47 % | 1.78 % / 0.56 % | 1.82 % / 0.72 % |
| logistic, 5 % outliers in training | 1.30 % / 0.37 % | 1.33 % / 0.42 % | 1.50 % / 0.50 % | 1.55 % / 0.61 % |
| Student t, 3 df, 5 % outliers in training | 0.39 % / 0.38 % | 0.40 % / 0.41 % | 0.44 % / 0.42 % | 0.42 % / 0.55 % |
| Gumbel, 5 % outliers in training | 138.90 % / 0.39 % | 148.83 % / 0.40 % | 171.14 % / 0.47 % | 680.47 % / 0.53 % |
| asymmetric Laplace, 5 % outliers in training | 1.86 % / 0.48 % | 1.93 % / 0.56 % | 2.14 % / 0.53 % | 2.12 % / 0.59 % |
| Gumbel noise, normal head | 1.47 % / 0.87 % | 1.47 % / 0.89 % | 1.42 % / 0.92 % | 1.55 % / 1.03 % |
| Student t noise (3 df), normal head | 1.95 % / 0.38 % | 2.35 % / 0.44 % | 2.43 % / 0.59 % | 2.29 % / 0.61 % |

Neither loss diverges when the family fits; from a rate of 0.001 to 0.03 the central
error grows by a factor of 1.1 to 1.6 under the NLL and of 0.9 to 1.7 under the score
(the Cauchy task aside). With distant targets the
NLL of the normal head diverges at the largest rate (71 interquartile ranges, gradient
norms up to 1.2e12) and that of the Gumbel head degrades from 3.3 to 12.7; the score is
unchanged (0.065 to 0.071 and 0.084 to 0.087, gradient norms below 22).

## Appendix C — Cost of a training step

`0011/cost.py`, results in `0011/results/cost.json`: the loss of 4000 elements and its
backward pass through the head, float32, one thread, the median of 200 steps. The network
is left out, being the same for every loss.

| Head | `NLLLoss` | **`CRPSLoss`** | CRPS from 2 × 16 draws | pinball, 19 levels |
|---|---|---|---|---|
| `IndependentNormal` | 0.12 ms | 0.14 ms | 1.24 ms | 0.27 ms |
| `IndependentLaplace` | 0.11 ms | 0.11 ms | 2.06 ms | 0.27 ms |
| `IndependentLogistic` | 0.14 ms | 0.12 ms | 0.92 ms | 0.27 ms |
| `IndependentStudentT` | 0.13 ms | 9.69 ms | 3.11 ms | 0.27 ms |
| `IndependentGumbel` | 0.12 ms | 0.53 ms | 0.92 ms | 0.27 ms |
| `IndependentCauchy` | 0.12 ms | 0.13 ms | 1.60 ms | 0.29 ms |
| `IndependentAsymmetricLaplace` | 0.20 ms | 0.21 ms | 2.19 ms | 0.58 ms |
| `IndependentLogNormal` | 0.14 ms | 2.44 ms | 1.32 ms | 0.32 ms |
| `IndependentGamma` | 0.60 ms | 7.01 ms | 5.90 ms | 540.85 ms |
| `IndependentCensoredNormal` | 0.46 ms | 1.33 ms | 1.39 ms | 0.36 ms |
| `IndependentMixtureNormal` | 0.35 ms | 0.96 ms | — | 17.39 ms |

The score costs what the NLL costs for five heads; 2.7 to 4.4 times more for the Gumbel,
censored normal and mixture heads; 12 to 18 times more for the gamma and log-normal
heads; 75 times more for the Student's t head, whose cdf is an incomplete beta function
(a series of 512 terms). In the fits of appendix B, with the network and while other
runs shared the machine, a step of the Student's t head took 9 times as long under the
score as under the NLL (22.7 ms against 2.4 ms), and one of the gamma head 5 times.
