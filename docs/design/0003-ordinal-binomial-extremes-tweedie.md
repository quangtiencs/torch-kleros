# 0003 — Ordinal, binomial, extreme-value and Tweedie heads

- **Status**: accepted for three heads; three deferred
- **Date**: proposed and accepted 2026-11-30
- **Amends**: `SPEC.md` §2, §5, §6, §9, §13, §14

This document designs the remaining families of the "new distributions" plan, the first of
three groups decided on 2026-11-30 (this one; then correlated vectors, design 0004; then
directions on the sphere, design 0005):

| Head | Target | Status in this design |
|---|---|---|
| `IndependentOrdinalLogistic` | ordered classes `0, …, K − 1` | **implement** |
| `IndependentBinomial` | successes out of a known number of trials | **implement** |
| `IndependentBetaBinomial` | the same, overdispersed | **implement** |
| `IndependentGeneralizedPareto` | exceedances over a threshold | deferred (2026-11-30) |
| `IndependentGEV` | block maxima | deferred: blended form or none (Q5) |
| `IndependentTweedie` | non-negative with exact zeros (insurance claims, rainfall) | deferred; implemented by design 0031, D7, with a cdf |

The user decided on 2026-11-30 to implement only the first three. The sections and
measurements of the deferred heads stay as the starting point of a later design.

The rules become binding only when they move into `SPEC.md`, in the same commit as the code
that implements them (AGENTS.md, "Commits"). Until then `SPEC.md` wins.

Contents: 1 Families · 2 Cross-cutting changes (C1–C3) · 3 Heads · 4 Tests · 5 Milestones ·
6 Questions · References · Appendix A Measurements

---

## 1. Families

References are scipy 1.18 (`binom`, `betabinom`, `genpareto`, `genextreme`) and
`torch.distributions` (`Binomial`, `GeneralizedPareto`). Tweedie and cumulative-link ordinal
references are written for the tests with mpmath.

**Other libraries** (source read at TFP `df8c454`, Pyro 1.9.2 `a31bc17`, NumPyro `fc7691c`;
not installed, not run):

| Family | TFP | Pyro | NumPyro |
|---|---|---|---|
| ordinal | `OrderedLogistic(cutpoints, loc)`: `log_sub_exp` of `log_sigmoid`, in log space | `OrderedLogistic(predictor, cutpoints)`: differences of sigmoids in probability space | `OrderedLogistic(predictor, cutpoints)`: probabilities from `SimplexToOrderedTransform`, probability space |
| binomial | `Binomial(total_count, logits)`: `lbeta` normaliser; cdf by `betainc` | torch's: three `lgamma` | `BinomialLogits`: `gammaln` |
| beta-binomial | `BetaBinomial(total_count, concentration1, concentration0)`: three `lbeta`; no cdf | three log-betas, `lgamma` unless an approximation tolerance is set | `gammaln` and `betaln` |
| generalised Pareto | `GeneralizedPareto(loc, scale, concentration)`; switch to the exponential only at exactly 0 | — | — |
| GEV | `GeneralizedExtremeValue(loc, scale, concentration)`, a transformed distribution; support checked only with `validate_args` | — | — |
| Tweedie | — | — | — |

Consequences for this design:
- Every library takes the cutpoints of an ordinal model as an argument; the user builds them
  (Pyro and NumPyro offer an ordered transform `c_k = c_{k−1} + exp(θ_k)`). Here the head owns
  them (C2). The log-space form of TFP agrees with P1; the probability-space form of Pyro and
  NumPyro is the "direct" column of P1, which loses 5e-3 nats and reaches `inf`.
- Every library takes `total_count` as a distribution parameter that may vary per element, as
  C1 proposes.
- None computes the binomial or beta-binomial mass in a centred form: torch, Pyro and NumPyro
  use the `lgamma` form of P2 (2.7 nats of error at `n = 1e7` in float32). TFP's `lbeta` was
  not measured here.
- torch and TFP switch the generalised Pareto to its exponential limit only at `ξ = 0`
  (torch: `isclose`, about `|ξ| < 1e-8`). Near 0 their values stay accurate, but the gradient
  with respect to `ξ` loses 2–4 % in float32 at `|ξ| = 1e-4` to `1e-5` (P3c), where the series
  keeps it.
- Design 0001, D1 names distribution parameters after `torch.distributions`: the generalised
  Pareto and GEV shape is therefore `concentration`, not `shape`.

## 2. Cross-cutting changes

### C1. Known distribution parameters (SPEC §5, §6)

Binomial and beta-binomial targets are counts out of `n` trials, and `n` is known for every
row (the number of patients, of shots, of days). It is not predicted, so it cannot come
from raw. Proposal:

- `ParamSpec(shape, constraint, role=None, known=True)`: a **known** distribution parameter
  is taken from `forward(raw, total_count=...)` (a tensor of shape `[B..., *event_shape]`) or
  from the constructor (`total_count=` a number or a tensor of `event_shape`, the default for
  every row). It takes no raw values, and `init_bias_` skips it.
- It is in params like any other distribution parameter, so every method sees it, and an
  export with `include_params=True` returns it. A model that passes it per row exports with
  two inputs (`input_names=("x", "total_count")`).
- `NLLLoss(validate=True)` checks `0 <= y <= total_count`, whole numbers, with the support
  check of §10.

The alternative, `total_count` as a Python constant only, is simpler but cannot serve the
common case of a different number of trials per row (Q2).

### C2. Heads with their own weights (SPEC §4)

The cumulative-link ordinal model has one set of **cutpoints** shared by all rows; only the
location depends on the input. Cutpoints predicted per row would make the location
redundant and turn the model into a reparameterised categorical one. So
`IndependentOrdinalLogistic` owns its cutpoints as an `nn.Parameter`, like the last-layer
heads of design 0002 own their weights (SPEC §4 rule 4). They are not distribution
parameters from raw: `param_specs()` declares `loc` and `cutpoints`, and `cutpoints` is
filled from the parameter, broadcast to the batch, by `_unit_params` (design 0002, D1).
Strict order comes from the parameterisation `c_1 = θ_1`,
`c_k = c_{k−1} + softplus(θ_k) + min_gap` (Q1).

### C3. Accuracy (SPEC §8)

Every log mass and log density below is written so that no large terms cancel (Appendix A):
the ordinal interval probability from `log σ(a) − log σ(b)` in a mirrored form, the binomial
and beta-binomial masses from centred Bernoulli divergences, the extreme-value densities with
a series for `log1p(ξz)/ξ` near `ξ = 0`, and the Tweedie series from centred Poisson and gamma
terms.

## 3. Heads

### `IndependentOrdinalLogistic(num_categories=K)`

Proportional-odds (cumulative logit) model [1]: `P(y <= k) = σ(c_k − loc)` for
`k = 0, …, K − 2`, with ordered cutpoints `c_0 < … < c_{K−2}`.

- **Params**: `loc` (E, real, no role: labels are not standardised), `cutpoints` (E, K − 1,
  from the head's parameter, C2).
- **log_prob**: `log(σ(c_k − loc) − σ(c_{k−1} − loc))` in the stable form
  `b + log expm1(a − b) − softplus(a) − softplus(b)` for `a + b <= 0`, mirrored otherwise,
  with `a = c_k − loc`, `b = c_{k−1} − loc` (`c_{−1} = −∞`, `c_{K−1} = +∞` handled as the
  end classes). Float32 error ≤ 2.4e-6 nats everywhere; the direct difference of sigmoids
  loses 5e-3 nats and gives `inf` once `loc` is 20 below the cutpoints (P1).
- **cdf** at class `k`: `σ(c_k − loc)`, closed form. **Quantiles**: the smallest `k` with
  `F(k) >= q`, a count of cutpoints, closed form, ONNX-safe.
- **Summaries**: `probs`, `mode`, and the quantiles (the median class); `mean` and `stddev`
  of class indices are not served (ordered classes have no metric). Default `probs`.
- **Noise**: `u ~ U(0, 1)`; the quantile at `u`. No `rsample`.
- `init_bias_(proj, loc=)` sets the location; the cutpoints start at the logistic quantiles of
  a uniform class distribution, or at given class frequencies with
  `estimate_class_cutpoints_(y)` (Q1).

### `IndependentBinomial(total_count=None)`

- **Params**: `logits` (E, `logits_sigmoid`), `total_count` (E, known, C1).
- **log_prob**: `log_beta_prefactor(k + 1, n − k + 1, p, 1 − p) − log p − log(1 − p) −
  log(n + 1)`, centred: float32 error ≤ 6e-5 relative up to `n = 1e7`, against 2.7 nats for
  the `lgamma` form (P2).
- **cdf**: `betainc(n − k, k + 1, 1 − p, p)` (special tier). **Quantiles**: integer
  bisection between Cantelli brackets, as the count heads.
- **Summaries**: `mean` `np`, `stddev` `√(np(1 − p))`, `probs` (the success probability);
  default `mean`. **Noise**: `u`; the quantile. `sample` uses `torch.distributions.Binomial`.
- `to_torch`: `Binomial(total_count, logits=logits)`.

### `IndependentBetaBinomial(total_count=None, max_total_count=1000)`

Mean-precision parameterisation as `IndependentBeta`: `proportion` (E, `unit_interval`) and
`concentration` (E, `positive_exp`), `α = proportion·concentration`, `β = (1 −
proportion)·concentration`; `total_count` known.

- **log_prob** (form C of P2d): with `p̃ = (k + α)/(n + α + β)`, `p₀ = α/(α + β)` and
  `p₁ = (k + 1)/(n + 2)`,

  ```
  log P(k) = −(α + β) KL(p₀ ‖ p̃) − (n + 2) KL(p₁ ‖ p̃) − log p̃ − log(1 − p̃) − log(n + 1)
             + ½ log[(n + α + β) α β (k + 1)(n − k + 1) / ((k + α)(n − k + β)(α + β)(n + 2))]
             − ½ log 2π + Stirling remainders,
  ```

  with Bernoulli divergences written as `p φ(p̃/p) + (1 − p) φ((1 − p̃)/(1 − p))`. Every term is
  either non-negative and centred or a logarithm of moderate size. Float32 error ≤ 2e-5
  relative from `n = 1` to `1e7` and `α, β` from 0.1 to 1e7; the `lgamma` form loses up to 2
  nats, and the two simpler centred forms lose up to 0.3 nats where `n` and `α + β` are both
  large (P2–P2d).
- **cdf and quantiles**: no closed form. The pmf over `0, …, max_total_count` by its ratio
  recurrence, a cumulative sum, and a count, as `IndependentCategorical` samples: graph size
  `O(max_total_count)`, exact. Rows with `total_count > max_total_count` raise in eager mode and
  give NaN in exported graphs (Q3).
- **Summaries**: `mean` `nα/(α + β)`, `stddev` `√(nαβ(α + β + n)/((α + β)²(α + β + 1)))`;
  default `mean`. `to_torch` raises `NotImplementedError` (torch has no beta-binomial).

### `IndependentGeneralizedPareto`

For exceedances `y = x − u >= 0` over a threshold `u` that the user subtracts [2].

- **Params**: `scale` (E, `positive`, role `scale`: scale-only standardisation),
  `concentration` `ξ` (E). Q4: `ξ >= 0` (`positive` from 0, unbounded support, heavy and exponential tails) by
  default. A negative `ξ` bounds the support at `scale/|ξ|`, and a predicted bound below an
  observed exceedance gives an infinite loss.
- **log_prob**: `−log σ − log1p(ξz) − log1p(ξz)/ξ`, `z = y/σ`, with the series of
  `log1p(u)/u`, `u = ξz`, near 0: exact at `ξ = 0` (the exponential), where the direct form
  gives NaN (P3). The series must hold to `|u| ≈ 0.1` with enough terms for the gradient in
  `ξ`, not only the value: with the cut at `|u| < 1e-3` and four terms, the float32 gradient
  still loses 1.8e-3 at `ξ = 1e-3` (P3c).
- **cdf**: `−expm1(−log1p(ξz)/ξ)`. **Quantiles**: closed form `σ·expm1(ξt)/ξ`,
  `t = −log1p(−q)` in Python; float32 error 5e-7 relative (P3b).
- **Summaries**: `mean` `σ/(1 − ξ)` and `stddev` `σ/((1 − ξ)√(1 − 2ξ))`, `inf` where they
  do not exist (`ξ >= 1`, `ξ >= 1/2`); default `mean`, `p50`, `p90`, `p99`.
- **Noise**: `u`; the quantile; `rsample` yes. `to_torch`: `GeneralizedPareto(0, scale, shape)`.

### `IndependentGEV` (Q5)

The GEV density has a support bound `μ − σ/ξ` that moves with the parameters for every
`ξ ≠ 0`. In a regression, one row whose predicted bound passes its target makes the loss
infinite. Two options:
- the **blended GEV** [3], which replaces the lower tail by a Gumbel one, so that the
  support is the whole line and training is stable; it changes the model below a quantile;
- deferring the head and pointing to `IndependentGumbel` (the `ξ = 0` case) and to
  `IndependentGeneralizedPareto` for threshold exceedances.

The closed forms themselves are accurate (P3b: quantiles 3e-7 in float32).

### `IndependentTweedie(power=p)`, `1 < p < 2`

A compound Poisson–gamma distribution [4]: `Y = Σ_{i <= N} G_i`, `N ~ Poisson(λ)`, with an
atom `P(Y = 0) = e^{−λ}` and a continuous positive part. `power` is fixed (a Python float).

- **Params**: `rate` `μ` (E, `positive_exp`, role `scale`: the mean) and `event_rate` `λ`
  (E, `positive_exp`, no role: the expected number of events, unit-free). The usual
  dispersion is `φ = μ^{2−p}/(λ(2 − p))`. Parameterising by `λ` instead of `φ` keeps the
  standardisation scale-only: `φ` transforms as `target_scale^{2−p}`, which no role
  expresses.
- **log_prob**: `−λ` at 0; for `y > 0`, the log-sum of `K` terms
  `log Pois(j; λ) + log Gamma(y; jα, γ)` around the mode `j*` of the series, with centred
  Poisson and gamma terms. `K = series_terms` (default 128): with 64 terms the error is ≤ 5e-5
  nats for `λ` up to about 60, and 2e-4 at `λ = 314`, where the window must grow with `√λ`
  (P4).
- **Summaries**: `mean` `μ`, `stddev` `√(φμ^p)`, `zero_prob` `e^{−λ}`; default `mean`,
  `zero_prob`.
- **No cdf or quantiles** (Q6): the cdf is a series of `K` incomplete gamma functions; a
  bisection over it multiplies its graph by the number of steps. **Sampling**: `sample`
  draws `N` and the gamma sum directly; no `transform_noise` and no `rsample`.

## 4. Tests

- Every head in `cases.py` (the contract tests), with the references above; the ordinal and
  Tweedie references are written with mpmath.
- The accuracy claims of Appendix A, as tests at their measured bounds: ordinal interval
  probabilities in the tails; binomial and beta-binomial log masses over the grid of P2d;
  generalised Pareto at `ξ = 0` and `±1e-8`; the Tweedie window against mpmath.
- Known parameters: per-row `total_count` in `forward`, the constructor default, the support
  check, and ONNX and `.pt2` round trips with a second input.

## 5. Milestones

Each head is one `feat(heads)` commit with its SPEC entry, tests, docs, skill row, README row
and evaluation (AGENTS.md, "Adding a layer"):

1. `IndependentOrdinalLogistic` (C2).
2. `IndependentBinomial` (C1 lands with it), then `IndependentBetaBinomial`.

The generalised Pareto, GEV and Tweedie heads are deferred.

## 6. Questions

| # | Question | Proposal |
|---|---|---|
| Q1 | Ordinal cutpoints | **Decided:** owned by the head, shared by all rows (C2); one `loc` per row. A per-row variant is a categorical head in disguise. |
| Q2 | `total_count` of the binomial heads | **Decided:** a known parameter (C1): per row through `forward`, or one value from the constructor. |
| Q3 | Beta-binomial cdf and quantiles | **Decided:** exact sums up to `max_total_count=1000` (a hyper-parameter); beyond it, no quantiles. |
| Q4 | Range of the generalised Pareto shape | `ξ >= 0` (unbounded support), so that no prediction can exclude an observed exceedance. |
| Q5 | GEV | The blended GEV [3], or defer it; the plain GEV is unstable in regression. |
| Q6 | Tweedie | `log_prob`, `mean`, `stddev`, `zero_prob` and direct sampling; no quantiles, which would need a bisection over a series of incomplete gamma functions. |
| Q7 | Names | `IndependentOrdinalLogistic`, `IndependentBinomial`, `IndependentBetaBinomial`, `IndependentGeneralizedPareto`, `IndependentGEV`, `IndependentTweedie`; params `loc`, `cutpoints`, `logits`, `total_count`, `proportion`, `concentration` (beta-binomial precision; generalised Pareto and GEV shape, as torch), `scale`, `rate`, `event_rate`. |

## References

1. McCullagh, P. (1980). Regression models for ordinal data. *Journal of the Royal
   Statistical Society, Series B* 42(2), 109–142.
2. Pickands, J. (1975). Statistical inference using extreme order statistics. *The Annals of
   Statistics* 3(1), 119–131.
3. Castro-Camilo, D., Huser, R. and Rue, H. (2022). Practical strategies for generalized
   extreme value-based regression models for extremes. *Environmetrics* 33(6).
4. Dunn, P. K. and Smyth, G. K. (2005). Series evaluation of Tweedie exponential dispersion
   model densities. *Statistics and Computing* 15(4), 267–280.

## Appendix A — Measurements

Prototypes in eager torch on CPU, against scipy 1.18 or mpmath (50 digits).

- **P1 — ordinal interval probability**, max |error| of `log P(y = k)` in float32 (nats),
  intervals of width 1e-3 to 5 centred from −60 to 60: stable form ≤ 2.4e-6; direct
  difference of sigmoids 5.2e-3 at centre 5, width 1e-3, and `inf` from centre 20 on.
- **P2 — binomial log mass**, float32, relative to `1 + |log P|`, over the bulk and both
  tails: centred ≤ 1e-6 up to `n = 1e3`, ≤ 7e-6 at `1e5`, ≤ 6e-5 at `1e7`; `lgamma` form
  1.6e-4, 3.7e-2 and 2.7.
- **P2–P2d — beta-binomial log mass**, float32, the same error, `n` from 1 to 1e7 and
  `(α, β)` from (0.1, 0.5) to (3, 1e7):

  | Form | worst error |
  |---|---|
  | `lgamma` (torch or Lanczos) | 2.9 (n = 1e7); 8.7e-3 already at n = 10 with α, β = 1e4, 3e4 |
  | A: gamma ratios at `k + 1`, `n − k + 1`, `n + 1` | 0.5 where `α + β` is large |
  | B: binomial at `p̃` plus ratios at `α`, `β` | 0.3 where `n` is large |
  | A or B by `α + β > n` | 0.3 where both are large |
  | **C: two centred Bernoulli divergences (chosen)** | **2e-5**; 3e-9 in float64 |

- **P3 — generalised Pareto log density**, float32, `y` up to 20 times the scale: both forms
  ≤ 1.2e-6 relative for `ξ` from −0.3 to 0.5, but the direct form is NaN at `ξ = 0`; the
  series keeps it exact.
- **P3c — gradient in the shape**, `d log p / d ξ` for `y` from 0.1 to 10 times the scale,
  max relative error in float32, TFP/torch form | series form with the cut at `|u| < 1e-3`:
  ξ = 1e-1: 1.8e-5 | 1.8e-5; 1e-2: 1.2e-4 | 8.4e-5; 1e-3: 1.8e-3 | 1.8e-3; 1e-4: 2.1e-2 |
  3.8e-6; 1e-5: 4.3e-2 | 1.1e-6.
- **P3b — quantiles** with the level constants in float64: generalised Pareto ≤ 4.9e-7
  relative, GEV ≤ 3.2e-7 (relative to `max(|Q|, 1)`), for `ξ` from −0.4 to 0.9 and levels
  1e-4 to `1 − 1e-4`.
- **P4 — Tweedie log density**, window of `K` terms around the series mode against mpmath, 30
  positive draws per setting, max |error| in nats (float64 | float32 with plain `lgamma`):

  | `λ` | K = 16 | K = 64 | K = 256 |
  |---|---|---|---|
  | 0.2 – 5 | ≤ 4e-4 \| 4e-4 | ≤ 1e-14 \| 1e-6 | ≤ 1e-14 \| 1e-6 |
  | 10 – 25 | ≤ 5e-2 | ≤ 6e-14 \| 5e-5 | ≤ 6e-14 \| 5e-5 |
  | 63 | 0.2 | 7e-7 \| 3e-5 | 6e-14 \| 3e-5 |
  | 314 | 0.4 | 2e-4 \| 5e-4 | 9e-13 \| 5e-4 |

  The float32 floor at large `λ` comes from plain `lgamma`; the centred terms of the
  implementation remove it (to be confirmed by the tests).
