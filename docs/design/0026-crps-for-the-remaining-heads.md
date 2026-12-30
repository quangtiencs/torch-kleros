# 0026 — The CRPS of counts, ordered classes, bounded and circular targets

- **Status**: accepted and implemented (2026-12-16); addendum 2026-12-30
- **Prototypes**: measured, code and outputs in `0026/`, one folder per group of heads,
  each with a `NOTES.md` that holds its derivation and its full tables
- **Source**: the closed forms of Jordan, Krüger and Lerch (2019) for the truncated normal,
  Weibull, beta and two-piece Student's t; the ranked probability score (Epstein 1969;
  Czado, Gneiting and Held 2009); the circular score and the pair sums of mixtures (Grimit
  et al. 2006). Parseval's form of the ranked probability score is derived here
- **Amends**: `SPEC.md` §9.5 (the table, the limits, the circular score, the list of
  heads without a closed form), §10.15 (the unit of the log-normal heads), §10.18 (the
  `ValueError` of the skew Student's t)

Design 0011 gave `crps` in closed form to fourteen heads, and listed the rest as "a
published form, not yet implemented" or "no closed form known". This design does the
first group and two that 0011 had ruled out by definition: ordered classes, whose score is
the ranked probability score on the labels, and the von Mises head, whose score is the
circular CRPS. After it, `has_crps` holds for 32 heads.

## The standard

The standard of design 0011, D3, unchanged: every term of the size of the result, so the
score keeps its relative accuracy in float32 for narrow distributions and distant
targets; the training-path rules of `SPEC.md` §8.6 (no `.item()`, `torch.where` with
safe arguments in both branches, no clamp as a switch); a target outside the support
scores the bound's score plus its distance. Each form was prototyped against an
independent reference (mpmath quadrature or an exact sum), measured in float32 against
float64 over regimes that stress it, with its gradients and its cost against the NLL, and
then ported to the head with a check that the port equals the prototype.

## Decisions

- **Q1. Scope.** Every head with a published form (group A: ordinal, discrete Laplace,
  hurdle gamma and log-normal, skew Student's t) and every head with a derivable one
  (group B: Poisson, zero-inflated Poisson and negative binomial, negative binomial,
  binomial, beta-binomial, truncated normal, Weibull, beta, zero-one inflated beta,
  mixtures of Laplace and log-normal components), plus the von Mises head.
- **Q2. Skew Student's t.** `df > 1`, where the mean exists, has the closed form;
  `df <= 1` raises `ValueError` from `crps` (and so from the first call of `CRPSLoss`),
  with the fix in the message. The score for `1/2 < df <= 1` exists but has no form
  found here.
- **Q3. Ordered classes.** `CRPSLoss` was measured against `NLLLoss` for the ordinal head
  on a public set of 6497 samples with 7 ordered grades (appendix B). The user guide
  states the regime measured.
- **Q4. The circle.** The names stay `crps`, `has_crps` and `CRPSLoss`; `SPEC.md` §9.5 and
  the docstrings say that on the circle the score is the circular CRPS of Grimit et al.
  (2006), `E d(X, y) − ½ E d(X, X')` with `d` the arc distance. It is proper, strictly
  proper within the von Mises family, and blind to the even harmonics of a general
  distribution on the circle. A separate name would split one loss in two for one head.
- **Q5. Mixtures sum over pairs `i ≤ j`**, the off-diagonal pairs counted twice: the
  terms are symmetric to the bit, and the cost drops from `K²` to `K(K + 1)/2`.

## The forms

Each head's Notes give its formula and `SPEC.md` §9.5 its centred form. In short:

- **Integer support** (`0026/counts`, `0026/binomial`, `0026/parseval`). The ranked
  probability score `Σ_k (F(k) − 1{y ≤ k})²` at an integer `y`, linear between integers
  (the integral of the definition).
  - *Ordinal*: a finite sum over the cutpoints, each square from
    `exp(−2·softplus(·))`, so rare classes keep relative accuracy.
  - *Discrete Laplace*: two geometric series in closed form.
  - *Beta-binomial*: the sum over the table of masses that its cdf already builds; NaN
    above `max_total_count`, as the cdf.
  - *Poisson, binomial and the negative binomial from a concentration of 10*: Parseval's
    identity, `(1/π)∫₀^π |φ(θ) − e^{imθ}|²/(4 sin²(θ/2)) dθ`, with the integrand
    `(1 − ρ)² + 4ρ sin²(ψ/2)`, two non-negative terms, and the phase `ψ` formed as
    `(mean − m)·θ` plus a residual with relative accuracy. A change of variable
    `tan(θ/2) = c tan ω`, `c = min(1, 2/sd)`, follows the width of the distribution, so a
    midpoint rule with 24 nodes (float32) or 40 (float64) reaches the rounding for any
    mean; 48 and 128 for the negative binomial. A target beyond a Bernstein window,
    where each tail is below `e^{−20}` (`e^{−37}` in float64), scores the window's edge
    plus its distance. `_math.parseval_rps` holds the quadrature, each head its
    characteristic function.
  - *Negative binomial below a concentration of 10*: there the characteristic function
    is too peaked for a fixed rule (hundreds of nodes). The score is
    `(y − μ)(2F − 1) + 2μ·fr − D` with `D = ½E|X − X'|` by a trapezoidal rule of
    non-negative terms, or `S₀ − y + 2yF − 2μG` where `D` is not small against `μ`; an
    upper Bernstein window keeps the cdf away from the far tail, where the float32
    incomplete beta function has an absolute error of 3e-5 in `1 − F`.
- **A point mass at zero** (hurdle and zero-inflated heads). With `π = P(y = 0)` and the
  base's score `CRPS_c`: `π|y| + (1 − π)²·CRPS_c(0) + (1 − π)·(CRPS_c(y) − CRPS_c(0))`,
  the last term exactly 0 at `y = 0`. The first form tried, `(1 − π)·CRPS_c(y)` plus
  terms in `π`, cancelled as `π → 1` (4e-3 relative at `π = 1 − 1e-5`); this one is
  exact at 0 for any `π` (1.4e-6 measured).
- **Truncated normal** (`0026/loc_scale`). The published form divides three terms of the
  size of `1/Z` by `Z`, the mass of the interval: in float32 it is wrong by 0.2 to 190
  inside the bulk and NaN 10 standard deviations into a tail. The interval is split at
  the parent median into pieces where the density decreases, and each piece is written
  with the Mills ratio, so that `Z` is never formed.
- **Skew Student's t**: `(y − μ)(2F(y) − 1)` plus two bounded terms, the second from
  `expm1` and `log1p`; at `γ = 1` it is the Student's t score.
- **Weibull, beta, zero-one inflated beta** (`0026/gamma_beta`). The Weibull score as
  `λ·S` with `S` the integral of `F²` and `(1 − F)²` in `w = (x/λ)^k`, a series below
  `u = ½` and above it terms of the order of `1/k`. The beta score from the published
  form inside, a series of positive terms near each bound, and the score at a bound
  formed without cancellation. The inflated beta as five non-negative terms.
- **Mixtures of Laplace and log-normal components** (`0026/mixtures`). The pair sum
  `½ Σᵢⱼ wᵢwⱼ Bᵢⱼ` with `Bᵢⱼ = E|Xᵢ − y| + E|Xⱼ − y| − E|Xᵢ − Xⱼ| ≥ 0`, each `Bᵢⱼ` in a
  form without terms of the size of the locations. The log-normal pair takes one of three
  forms by its two scales (one narrow and one wide: the mixed form while `log M` of the
  narrow one is less than ½ above `log y`, the wide form beyond); products with the weights are formed in log space, so a wide
  component of negligible weight whose mean overflows leaves the score finite.
- **Von Mises** (`0026/circular`). With `a = |wrap(y − loc)|`, the Fourier series
  `π/4 − (4/π) Σ_{n odd} (ρ_n cos(na) − ρ_n²/2)/n²` in the Bessel ratios `ρ_n`, regrouped
  so that no term exceeds the result, below `κ = 50`; an asymptotic series in `1/κ` above
  (`_math.vonmises_crps`).

## Appendix A. Measurements

float32 against float64 on the same rounded inputs, relative to `max(score, 1e-3·spread)`
(design 0011); float64 against mpmath or an exact sum (— where the prototype's
notes give no single float64 figure); cost of the score and its backward
pass against the head's NLL, 4000 elements, one thread (timings move 20–40 % between runs).

| Head | float64 | float32 | Cost / NLL |
|---|---|---|---|
| Ordinal logistic | — | 5.2e-7 | 0.3 |
| Discrete Laplace | — | 3.1e-6 (rates 1e-3 to 1e6) | 3.6 |
| Poisson | 1.5e-10 | 3e-7 | 4.1 |
| Negative binomial | 5.5e-8 | 2e-5 (incomplete beta) | 20 |
| Binomial | — | 1.1e-6 to `n = 100`, 6e-6 at 1e4, 1.2e-4 at 1e7 | 2.6 |
| Beta-binomial | — | the cdf's | 3.8 |
| Zero-inflated Poisson | base's | 1.4e-5 at a rate of 2e4 | 7 |
| Zero-inflated negative binomial | base's | 3e-5 | 37 |
| Hurdle gamma, hurdle log-normal | base's | base's (gamma 2.2e-4 at tiny shapes, log-normal at its resolution floor) | 23, 34 |
| Truncated normal | 2.9e-14 | 1.5e-6 | 11 (one bound), 2.7 (two) |
| Skew Student's t | 3.1e-14 | 1.9e-6 | 3.5 |
| Weibull | 6.2e-14 | 1.7e-6 (concentration 0.1 to 1.3e6) | 100 |
| Beta | 1.5e-12 (concentration ≤ 1e3) | 2e-5 to concentration 100, 4.4e-4 at 1e6 | 24 |
| Zero-one inflated beta | 1.6e-12 | 2.4e-5 to concentration 1e3, 3.7e-4 at 1e6 | 21 |
| Mixture of Laplace | 8.1e-16 | 9.4e-7 | 10 |
| Mixture of log-normal | 7.1e-13 | 3e-6 (resolved rows) | 76 |
| Von Mises | 4e-12 | 9e-7 (`κ` from 0.0001 to 10⁶) | 34 |

The published forms, run in float32 on the same grids, are wrong by 3e-2 (Weibull at a
concentration of 1e4), 4.5e-3 (beta at 1e3), 0.2 to 190 (truncated normal) and 3.4e-3
(the ungrouped Laplace mixture). Every gradient on the grids is finite, and `dCRPS/dy`
matches `2F(y) − 1` (`2P(X ∈ (y − π, y)) − 1` on the circle).

## Appendix B. Ranked probability score against the likelihood, ordered classes

`IndependentOrdinalLogistic` on 6497 samples of 11 features in 7 ordered grades, the
network and training of the gallery example on ordered classes (1500 Adam steps, lr
1e-3, no early stopping), a fixed test set of 1625 samples, mean of three draws of each
training set (`0026/ordinal`):

| Training labels | test NLL, `NLLLoss` | test NLL, `CRPSLoss` | test RPS, `NLLLoss` | test RPS, `CRPSLoss` |
|---|---|---|---|---|
| 250 | 1.665 | 1.582 | 0.553 | 0.539 |
| 500 | 1.355 | 1.327 | 0.456 | 0.455 |
| 1000 | 1.161 | 1.156 | 0.392 | 0.393 |
| 2000 | 1.082 | 1.083 | 0.362 | 0.363 |
| 4872 | 1.055 | 1.059 | 0.351 | 0.352 |

With few labels the likelihood overfits, and the score, whose gradient is bounded, does
less: it wins even by the likelihood's measure. From about 1000 labels the two are equal
within the spread of the draws, and on the full set the likelihood is 0.4 % better. This
is one dataset and one network; it shows the regime, not a rule.

## Limits

- The scores built on `_math.betainc` share its float32 absolute error, about 1e-5: the
  negative binomial (2e-5 of the score) and the beta heads at large concentrations.
- The Weibull's `Γ(1 + 1/k)` overflows float32 below a concentration of 0.03 (float64
  below 0.006), whatever the scale: the score is not finite there.
- The point-mass composition loses `eps·E[Y_c]/CRPS` where the base is narrow and far
  from 0.
- The binomial's float32 error grows with `n`: 6e-6 at `n = 1e4`, 1.2e-4 at `n = 1e7`.
- The log-normal scores lose digits where float32 does not resolve the spread, as
  `log_prob` does; the gradients of wide log-normal components carry the float32
  accuracy of `log_ndtr`, about 1e-4.
- A raw output so large that the score approaches 1e30 overflows the backward pass of
  `softplus` in float32.

## Found on the way

- `_math.phi_ratio` (`r − 1 − log r`) chose its safe argument with a clamp at `r = ½`,
  which gave the numerator's derivative the wrong sign at `r = ½` exactly; fixed with
  `torch.where`, and tested.
- The comment above `_bounds.integrate_around` claims an error below 1e-12 for intervals
  narrower than `NARROW`; one piece over a half-width of 0.25 measured 2.9e-9
  (`0026/mixtures/NOTES.md`, Q6). The log-normal mixture splits its intervals into 3 or 5
  pieces and is not affected. The comment is left for its own change.
- The backward of `torch.expm1(x)` is `grad·(result + 1)`, which is 0 below about
  `x = −17` in float32 and inexact before (`0026/gamma_beta/NOTES.md`); the Weibull form
  uses `exp(x) − 1` below `x = −1`, where nothing cancels.

- The review before commit found the skew Student's t series branch built from the
  unmasked argument, whose square overflows for extreme asymmetry and gave NaN gradients;
  fixed, and tested.

## Not adopted

- **A separate `circular_crps`** (Q4): one loss with one name, documented per head.
- **Parseval's form for the negative binomial below a concentration of 10**: its
  characteristic function needs hundreds of nodes there.

## Deferred

- No closed form is known for `IndependentJohnsonSU`, the mixtures of logistic or
  Student's t components and `IndependentStudentTLearnedDf`; the right-censored heads
  would need the censoring distribution; the skew Student's t for `1/2 < df <= 1`.
  *Amended by the addendum below*: `IndependentStudentTLearnedDf` has the score (Q6),
  and `IndependentJohnsonSU` a closed form, not implemented by decision (Q7).
- `_lgamma1p` lives in `weibull.py` and `beta.py` imports it; the Mills-ratio helpers
  live in `truncated_normal.py`. Both move to `_math.py` in a change of their own, with
  rows in the "Special functions" table of `CATALOG.md`.

## Addendum (2026-12-30): the learned-`df` head, and the forms decided against

Written with design 0045, which closed the gaps of §9.15 to §9.17; the CRPS of the heads
that `SPEC.md` §9.5 still listed is recorded here, with the other forms of this record.

- **Q6. CRPS of the learned-`df` Student's t head.** Design 0013, D9 left it out because
  it needs the gradient of the incomplete beta function in `ν`, which automatic
  differentiation of `_math.betainc` now gives (design 0045, D6). The score is that of
  `IndependentStudentT`, `|z|(2F(|z|) − 1) + K₁ expm1(−(ν − 1) log1p(z²/ν)/2) + K₀`, with
  tensor constants `K₁ = 2ν f(0)/(ν − 1)` and `K₀ = −K₁ expm1(log B(½, ν − ½) − log B(½, ν/2))`.
  The log of the beta ratio is `log_norm(ν) − log_norm(2ν − 1) + ½ log(ν/(2ν − 1))`, from
  the normalising constant of the head at `ν` and `2ν − 1`, which takes its series from
  `ν = 20` on: two differences of `lgamma` would lose the gradient in float32 at large `ν`.
  `ν > 2`, so `K₁` has no singularity.
- **Q7. CRPS decided against.** `CRPS = 2E[(Y − y)⁺] + y − E[max(Y, Y′)]
  = 2E[(y − Y)⁺] + E[min(Y, Y′)] − y`, since `∫_{−∞}^y F² = E[(y − max)⁺]` and
  `∫_y^∞ (1 − F)² = E[(min − y)⁺] = 2E[(Y − y)⁺] − E[(max − y)⁺]`. With the expected
  excess of the heads, both are closed forms for the Johnson SU, log-logistic, Dagum and
  Kumaraswamy heads:
  - Johnson SU: `E|Y − Y′| = 2λ e^{c²/2} cosh(γc) erf(c/2)`, `c = 1/δ` (mpmath: 1e-31).
    The two terms cancel as the tails grow heavy; `∫_y^∞ (1 − F)²` in `w = γ + δ asinh`,
    integrated by parts, leaves `∫ Φ̄(w) φ(w − c) dw`, a bivariate normal probability,
    and `_math` has no bivariate normal cdf. Not implemented.
  - Log-logistic and Dagum: `E[max]` is the mean of the Dagum of shape `2p`
    (`∫ u Q(u) du = b p B(2p + 1/a, 1 − 1/a)`, mpmath 1e-31), infinite for `a ≤ 1`, and
    `E[min] = b Γ(1 − 1/a)(2Γ(p + 1/a)/Γ(p) − Γ(2p + 1/a)/Γ(2p))`, finite for `a > ½`
    (against quadrature of `∫(1 − F)²`: 1e-21 to 1e-31 at `a = 3, 1.5, 0.8, 0.9`, 2e-7 at
    `a = 0.6`, where the tail `x^{−1.2}` limits the quadrature). Below `a = 1`,
    `E[(y − Y)⁺] = α (1/a) B_{F(y)}(1 + 1/a, −1/a)` for the log-logistic, an incomplete beta
    function with a negative parameter. Not implemented.
  - Kumaraswamy: `E[min]` is the mean of `Kumaraswamy(a, 2b)`. With the excess fixed below
    the bulk (commit `1bea8f4`), the form is within the excess's own accuracy, whose
    float32 error grows with `concentration1` (2.7e-3 at 1e4, table below). Not
    implemented, by decision of the maintainer.
  The table below measures the forms built from the heads' own excess, the upper one where
  `F(y) ≥ ½` and the lower one with `E[(y − Y)⁺] = E[(Y − y)⁺] + y − mean` elsewhere.

**CRPS forms of Q7.** Worst relative error against mpmath quadrature of
`∫F² + ∫(1 − F)²`, the constants `E[max]`, `E[min]` in mpmath, the excess from the head:

| head | grid | float64 | float32 |
|---|---|---|---|
| Johnson SU | `tailweight` 5 to 0.1, `skewness` 0 and ±1, `y` in [−30, 30] | 1.5e-2 (`tailweight = 0.1`) | no digits |
| Johnson SU | `tailweight` 5 to 0.2 | 1.7e-11 | 7.0e-3 (0.2) |
| log-logistic | concentration 1.001 to 1000, `y` in [1e-3, 100] | 6.2e-12 | 0.15 (1.001), 1.6e-4 (1000) |
| Dagum | concentration 1.001 to 100, shape 0.3 to 5 | 9.4e-12 | 0.16 (1.001) |
| Kumaraswamy | both concentrations 0.5 to 1000, `y` in [0.01, 0.99] | 2.5e-13 | 6.9e-5 |
| Kumaraswamy | `concentration1 = 1e4`, `y` up to `1 − 1e-5` | 7.1e-12 | 2.7e-3 |

**CRPS of the learned-`df` head (Q6).** Against mpmath for `ν` from 2.05 to 999 and `|z|`
from 0 to 1e4: the score within 1.2e-11 (float64) and 9.2e-7 (float32), its gradient in
the weight of `ν` within 4.6e-8 and 1.2e-3 of `|gradient| + 1e-3 · score`, the largest
in float32 at `ν = 10`, `z = 1`, where the gradient changes sign.

Apple M2, torch 2.15.0, Python 3.14.11; mpmath at 30 to 80 digits as the reference. Errors
are relative unless stated.

## References

- Czado, C., Gneiting, T. and Held, L. (2009). Predictive model assessment for count data.
  *Biometrics* 65(4), 1254–1261. doi:10.1111/j.1541-0420.2009.01191.x
- Epstein, E. S. (1969). A scoring system for probability forecasts of ranked categories.
  *Journal of Applied Meteorology* 8(6), 985–987.
- Grimit, E. P., Gneiting, T., Berrocal, V. J. and Johnson, N. A. (2006). The continuous
  ranked probability score for circular variables and its application to mesoscale
  forecast ensemble verification. *Quarterly Journal of the Royal Meteorological Society*
  132(621C), 2925–2942. doi:10.1256/qj.05.235
- Jordan, A., Krüger, F. and Lerch, S. (2019). Evaluating probabilistic forecasts with
  scoringRules. *Journal of Statistical Software* 90(12). doi:10.18637/jss.v090.i12
