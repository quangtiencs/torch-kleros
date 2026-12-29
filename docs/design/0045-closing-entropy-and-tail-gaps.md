# 0045 — Closing the gaps of entropy and tail risk

- **Status**: implemented 2026-12-30
- **Date**: 2026-12-30
- **Follows**: designs 0027 (entropy and tail risk), 0031 (Dagum), 0033 (lower tail without
  a mean), 0013 (learned `df`), 0004 (copulas)
- **Amends**: `SPEC.md` §9.15, §9.16, §9.17; `AGENTS.md` ("Adding a layer", step 6, and
  "Documentation"); `kleros.layers.heads.lognormal` (its excess as a function of `log k`)

## Context

`SPEC.md` §9.17 listed the heads without a closed form of §9.15 or §9.16 in three groups,
one of them "a closed form not written yet". A review checked each entry against its design
record, `_math` and mpmath and found that the lists had drifted from the facts:

- some entries said "not yet" for forms that need care rather than new functions (the
  expected excess of the binomial and negative binomial heads, the lower tail of the
  log-logistic and Dagum heads below a concentration of ½);
- one said the lower tail needed `₂F₁`, which `_math/beta.py` has;
- the binomial entropy was called a closed form; it is an exact finite sum, with no closed
  form;
- three entries under "no closed form" have one: the conditional values at risk of
  `IndependentJohnsonSU` and `IndependentStudentTLearnedDf`, and the entropy of the two
  copulas;
- the differential entropy of a distribution with atoms was listed as "no closed form";
  it is not defined.

The rule that follows: every gap is closed, or recorded here as decided against with its
reason, and §9.17 keeps four headings only (D9).

## Decisions

- **D1. Lower tail of the log-logistic and Dagum heads for every concentration.** Below
  `concentration = ½` the integral `B_v(A, B)` of design 0033 has `B = 1 − 1/concentration
  <= −1`. Its positive series `v^A (1 − v)^B / A · ₂F₁(A + B, 1; A + 1; v)` still holds,
  since `A + B = shape + 1 > 0`, and the binomial series beyond the split point needs only
  two changes: its coefficients are carried as `d_n u*^n` and its terms scaled by `lo^B`
  where `B < 0`, so that no factor overflows in float32. The value is `inf` only beyond the
  float range, with a stand-in exponent so that its gradient is finite.
- **D2. Expected excess of the negative binomial head.** It is a Poisson count of a gamma
  rate, so the Poisson head's dual applies, mixed over the rate: with `n = ⌊k⌋`,
  `p = r/(r + μ)` and `U ~ Beta(r, n + 1)`,
  `E[(Y − k)⁺] = (r + n + 1)/p · E[(U − p)⁺] + (n + 1 − k)·P(Y > n)`, two positive terms,
  the first the beta excess of `IndependentBeta`. The deficit is `(r + m)/p · E[(p − U)⁺]`,
  `U ~ Beta(r, m)`, plus `(k − m)·P(Y <= m)`.
- **D3. Expected excess of the binomial head.** With `j = ⌊k⌋ + 1` in `[1, n − 1]`,
  `d/dp E[(Y − j)⁺] = n·P(Bin(n − 1, p) >= j)`, whose integral over `p` is
  `n·E[(p − B)⁺]`, `B ~ Beta(j, n − j)`; then `(j − k)·P(Y >= j)` is added. The deficit is
  the same through `n − Y ~ Bin(n, 1 − p)`.
- **D4. Lower tail mean of the count heads.** Rockafellar and Uryasev's
  `q − E[(q − Y)⁺]/α` cancels where a small concentration puts a spike at 0 far below the
  mean: float32 errors of 3e-2 (negative binomial, `r = 0.05`) and 0.19 (zero-inflated
  negative binomial). From `y·p(y) = μ·p′(y − 1)`, with `p′` the head with concentration
  `r + 1` (negative binomial) or `n − 1` trials (binomial), the values below the quantile
  `m` sum to `μF′(m − 2)`, and the tail mean is `(μF′(m − 2) + m(α − F(m − 1)))/α`, two
  positive terms. The zero-inflated head adds no count with its zeros.
- **D5. Tails of the Johnson SU head.** With `V = e^{(Z − γ)/δ}` and
  `u = asinh((k − ξ)/λ)`, `Y − k = λ/2·((V − e^u) + (e^{−u} − V⁻¹))`, and both brackets
  have the sign of `Z − z_k`: the excess is the excess of the log-normal `λV/2` at `λe^u/2`
  plus the deficit of `λV⁻¹/2` at `λe^{−u}/2`, the forms of `IndependentLogNormal`, which
  now takes `log k` and the normal score `w` of the threshold
  (`lognormal_excess_and_deficit`). `w = γ + δu` is given directly: as `log k − loc`
  it lost its digits where `c = 1/δ` is small (3e-4 in float32 at `δ = 1e4`). The tail
  means are Rockafellar–Uryasev at the quantile, or the closed form
  `ξ + λ/2·(A − B)`, `A = e^{c²/2 − γc}Q(z_α − c)/(1 − α)`,
  `B = e^{c²/2 + γc}Q(z_α + c)/(1 − α)`, in log space. The first loses
  `(|q − ξ| + E/(1 − α))/|result − ξ|`, much where a heavy tail puts the quantile far from
  the tail mean (7e-3 in float32 at `γ = −3`, `δ = 0.15`, lower tail at 0.9999); the second
  loses `coth(|log A − log B|/2)`, much for a small `c`. Each element takes the one that
  loses fewer digits, and the second alone where the exponents of the first could leave
  the float range (`log λ + c²/2 + c(|γ| + |z|)` within 10 of the largest float), where it
  gives the value or `inf` of its sign. Each branch gets harmless values where the other is
  used, so that no gradient is NaN. The forms are per element: the CVaR of a sum of
  elements has no closed form and is not offered. The exporters do not serve these tails
  (`_serve_tail_error`, `ValueError`): both forms are needed, and the measurements below
  show the graph 45 times larger and 145 times slower than without them; no lighter form
  is known. The head computes them in PyTorch.
- **D6. Tails of the learned-`df` Student's t head.** Design 0013 left them out because
  they "would need the gradient of the incomplete beta function in `df`". Automatic
  differentiation of the series that the head's cdf already uses gives it (measured below).
  The excess is that of `IndependentStudentT` with a tensor `ν`. The tail means are the
  constants of `IndependentStudentT` in Python for the current `ν`, as the quantiles, which
  have no gradient in `ν`; in training, the term `e − e.detach()` adds the gradient of
  `e = t + E_ν[(T − t)⁺]/(1 − α)` at the fixed quantile `t`. The derivative of `e` in `t`
  is `1 − P(T > t)/(1 − α) = 0` at the quantile, so its gradient at a fixed `t` is the
  whole derivative. `2 < ν < 1000` by the link, so the values are finite. An exported graph
  holds the constants only.
- **D7. Entropy of the copulas.** `H(Y) = Σ H(Yᵢ) + H(copula)`, the copula's entropy being
  that of the scores minus that of independent scores. Gaussian: `log √det C <= 0`, from
  the factor of `MultivariateNormalLowRank`. Student's t: `log √det C + H_E(ν) − E·H_1(ν)`,
  the constant in Python; it is not 0 for `C = I` (−0.1105 for `ν = 3`, `E = 3`; −0.0132
  for `ν = 10`): uncorrelated t scores are not independent. Every marginal the copulas
  accept has an entropy. With normal marginals, or Student's t marginals of the copula's
  `ν`, the joint is `MultivariateNormalLowRank` or `MultivariateStudentTLowRank`, whose
  entropies the tests compare to 1e-12.
- **D8. Decided not to implement.**
  - The entropy of `IndependentBinomial`: no closed form is known; the exact sum over the
    `total_count + 1` values varies in length by row, so the graph needs a bound on
    `total_count`, as the `max_total_count` of `IndependentBetaBinomial`, which this head
    does not take. It raises `NotImplementedError`.
  - The lower tail of `IndependentDagum` without a mean for `shape > 20`: the series of
    design 0033 loses its digits there, and the expansion of design 0031, D4 would need
    `Γ(s, x)` of an order `s <= 0`, which `_math` does not have. NaN, since the gap depends
    on a value (§8.6).
  - Unchanged and now justified in §9.17: the entropy of mixtures, of the Poisson and
    negative binomial heads and the zero-inflated count heads (infinite series), of the
    Johnson SU head (`E[log cosh((Z − γ)/δ)]`), of the α-stable head and of
    `AnyOrderCategorical`; the CVaR of the α-stable head; the expected excess of the
    Tweedie head (a series of incomplete gamma functions, and no quantiles for its CVaR).
  - Not defined, rather than without a closed form: the differential entropy of the
    censored normal, hurdle, zero-one-inflated beta and Tweedie heads, which have atoms.
- **D9. Coverage rule.** §9.17 keeps the headings "No closed form", "Not defined", "Not
  implemented, by decision" and "No meaning", and every entry its reason;
  `tests/layers/heads/test_risk.py` checks the headings and that "not yet" is absent.
  `AGENTS.md` asks that a mathematical claim in the docs cite the record, test or
  measurement that shows it, in the same commit.

## Measurements

Apple M2, torch 2.15.0, Python 3.14.11; mpmath at 30 to 80 digits as the reference. Errors
are relative unless stated.

**Log-logistic and Dagum lower tail without a mean (D1).** The binomial-series piece
against mpmath, values in the float range:

| concentration `1/c` | float64 | float32 |
|---|---|---|
| ½ to 1/200 | 2.3e-13 | 2e-5 |
| 1/1000 | 2.3e-13 | 6.6e-5 |
| 1/10⁴ | 1.3e-12 | 6.1e-4 |

Through the heads, the bounds of `test_dagum.py` and `test_loglogistic.py`: 1e-13 and
1e-5 for ½ < concentration <= 1; for 0.01 <= concentration <= ½, 3e-13 and 2e-5
(Dagum), 1e-13 and 1e-5 (log-logistic). Values and gradients are finite for
concentrations from 1e-5 to 1 and levels from 1e-6 to 1 − 1e-6.

**Count heads (D2 to D4).** Means 0.05 to 1e4, concentrations 0.05 to 300, 1 to 1e4
trials, gates 0.1 and 0.6, levels 1e-4 to 1 − 1e-4:

| | float64 | float32, levels 0.01 to 0.99 | float32, levels to 1e-4 |
|---|---|---|---|
| negative binomial, tail means | 8.3e-13 | 2.6e-5 | 7.1e-5 |
| negative binomial, excess | | 1.1e-5 | |
| binomial, tail means | 8.1e-14 | 8.0e-6 | 2.0e-4 |
| binomial, excess | 1.3e-13 | 9.8e-5 | 4.6e-3 (1e4 trials) |
| zero-inflated negative binomial, lower | 3.8e-12 | 6.1e-5 | 7.5e-5 |

The float32 excess of the binomial far in the tails of 1e4 trials, and the deficit of the
negative binomial at `r = 0.05` (1.4e-3), are the float32 limit of the beta excess for a
concentrated beta beyond its mean, which `IndependentBeta` documents. A wider grid of
thresholds (levels to 1e-6) reaches 22% in float32 for 1e4 trials; float64 stays within
4.4e-11. The bounds of `test_risk.py`: 1e-11 in float64; 3e-4 (tail means) and 5e-3
(excess) in float32.

**Johnson SU (D5).** `skewness` in {−3, 0, 0.7, 4}, `tailweight` from 0.08 to 1e4:

| | float64 | float32 |
|---|---|---|
| tail means, of `|value| + stddev` | 1.1e-15 | 1.2e-6 |
| tail means, `tailweight <= 1`, of the value | 1.0e-13 | 3.4e-5 |
| excess and deficit, thresholds −1e6 to 1e8 | 1.0e-13 | 8.8e-6 |

Rockafellar–Uryasev alone gave 7.3e-3 in float32 in the second row. Every value beyond the
float range is `inf` of its sign, with finite gradients, for `skewness` ±30 and
`tailweight` down to 1e-6.

**Learned `df` (D6).** The gradient in `ν` of the head's cdf, autograd against
`mpmath.diff`, `ν` from 2.1 to 900 and `t` from 0.05 to 30: 6.6e-6 in float64, 2.4e-4 in
float32 (where the true value is above 1e-30). The tail means for `ν` from 2.1 to 999:
2.1e-13 (float64) and 9.9e-8 (float32) in value; their gradient in `df_raw` 1.8e-9 and
1.5e-4. The bounds of `test_risk.py`: 1e-12 and 3e-7 in value, 1e-8 and 5e-4 in gradient.

**Copulas (D7).** The identities with the multivariate heads hold to 1e-12 for `ν` of 3, 10
and 1e4; with gamma marginals, the closed form lies within 4 standard errors of
`−mean log p` over 2e5 draws, for both copulas.

**Cost of serving the tails.** `export_onnx` of `Linear(4, ·)` and the head with
`event_shape = 2`, without and with `upper_cvar=(0.95,)`, `lower_cvar=(0.05,)`: export
time, ONNX nodes, and onnxruntime time for 1024 rows (mean of 20 runs, CPU):

| head | without | with tails |
|---|---|---|
| `IndependentNegativeBinomial` | 22 s, 4858 nodes, 48 ms | 280 s, 19625 nodes, 225 ms |
| `IndependentBinomial` (`total_count=50`) | 12 s, 2754 nodes, 24 ms | 172 s, 14272 nodes, 117 ms |
| `IndependentZeroInflatedNegativeBinomial` | 27 s, 5069 nodes, 54 ms | 385 s, 20760 nodes, 195 ms |
| `IndependentJohnsonSU` | 0.7 s, 115 nodes, 0.24 ms | 28 s, 5135 nodes, 35 ms |
| `IndependentStudentTLearnedDf` | 0.5 s, 16 nodes, 0.10 ms | 0.5 s, 22 nodes, 0.22 ms |
| `IndependentNormal`, for reference | 1.0 s, 16 nodes, 0.10 ms | 0.5 s, 22 nodes, 0.16 ms |

The count heads add the incomplete beta function of the beta excess and the shifted cdfs;
the Johnson SU head both of its forms, the first with the Mills ratios and the quadrature
of the log-normal excess, which is why its tails are not served (D5). The tails are served only when asked for; the default export is
unchanged. The contract tests export them, so the ONNX round-trips of these families take
longer than the times of `bazel/test_durations.json`.

