# 0004 — Correlated vectors

- **Status**: accepted
- **Date**: proposed and accepted 2026-11-30
- **Amends**: `SPEC.md` §9, §13 (and §5 for the copula's hooks)

The second group of the "new distributions" plan (design 0003 was the first): heads for
real vectors whose elements are correlated, beyond `MultivariateNormalTriL`,
`MultivariateNormalLowRank` and `MixtureMultivariateNormalDiag`.

| Head | Use | Proposal |
|---|---|---|
| `MultivariateStudentTTriL(df=)` | correlated vectors with outliers | implement first: closed forms, no new mechanism |
| `MultivariateStudentTLowRank(df=, rank=)` | the same for long vectors | with it, sharing the Woodbury code of `MultivariateNormalLowRank` |
| `GaussianCopulaLowRank(marginal=, rank=)` | any continuous marginal head, correlated through a Gaussian copula (multivariate forecasting) | needs accurate log cdf and log survival hooks on the marginal heads (C1); Q2 |
| `MixtureMultivariateNormalLowRank` | several correlated modes | Q3 |
| `condition(params, y, mask)` on the Normal and Student-t heads | conditional distribution of the missing elements | Q3 |

Contents: 1 Other libraries · 2 Heads · 3 Cross-cutting change C1 · 4 Tests · 5 Questions ·
Appendix A Measurements

## 1. Other libraries

Read from source at the commits of design 0003 (not installed, not run).

| | TFP | Pyro | NumPyro |
|---|---|---|---|
| multivariate Student-t | `MultivariateStudentTLinearOperator(df, loc, scale)`; `df` a tensor | `MultivariateStudentT(df, loc, scale_tril)`: `lgamma` normaliser, `log1p` of the Mahalanobis term; `rsample` as `loc + L x / √(χ²/df)` | `MultivariateStudentT` |
| Gaussian copula | — | — | `GaussianCopula(marginal_dist, correlation_cholesky)`: `z = ndtri(clamp(F(x)))`; its docstring warns that the density is not exact at the boundaries and in the extreme tails |
| matrix normal | `MatrixNormalLinearOperator` | — | — |
| mixtures of correlated normals | — | `MixtureOfDiagNormals`, `…SharedCovariance` (diagonal) | — |

## 2. Heads

### `MultivariateStudentTTriL(df=)`, `MultivariateStudentTLowRank(df=, rank=)`

Joint heads (`joint_ndims = 1`, `E >= 2`) with a fixed `df` (Python float), as
`IndependentStudentT` (design 0001, Q8).

- **Params**: as `MultivariateNormalTriL` (`loc`, `scale_tril`) and `MultivariateNormalLowRank`
  (`loc`, `cov_factor`, `scale_diag`); the same roles and standardisation.
- **log_prob**: `log Γ((ν + E)/2) − log Γ(ν/2) − (E/2) log(νπ)` in Python, then
  `− log|L| − (ν + E)/2 · log1p(m/ν)`, with the Mahalanobis term `m = ‖L⁻¹(y − loc)‖²` from a
  triangular solve (TriL) or the QR-based Woodbury form of `MultivariateNormalLowRank`
  (LowRank). `log1p(m/ν)` has no cancellation.
- **Masks**: a sub-vector of a multivariate Student-t is a multivariate Student-t with the
  same `ν` and the sub-scale, so the masked marginal reuses the exact constructions of the
  normal heads (QR of `[M L, I − M]ᵀ`; `W = 0`, `d = 1` for missing elements), with `E` replaced
  by the number of observed elements in the constants.
- **Marginals** (cdf, quantiles, summaries): element `i` is `t_ν(loc_i, σ_i)` with
  `σ_i = ‖L_i‖` or `√(‖W_i‖² + d_i²)`, so `IndependentStudentT`'s closed forms apply.
  `mean` exists for `ν > 1`, `stddev` `σ_i √(ν/(ν − 2))` for `ν > 2`.
- **Noise**: `{"eps": N(0, I) (E), "w": Gamma(ν/2, ν/2) ()}`, one `w` per vector;
  `loc + L·eps/√w`. `rsample` yes (the gamma draw is reparameterised as in
  `IndependentStudentT`).
- `to_torch`: none in torch; `NotImplementedError` (Pyro's class is not a dependency).

### `GaussianCopulaLowRank(marginal=, rank=)` (Q2)

`p(y) = Π f_i(y_i) · c(z)`, `z_i = Φ⁻¹(F_i(y_i))`, with a low-rank correlation
`C = W̃W̃ᵀ + diag(d̃²)`, the rows of `[W, d]` normalised to unit length (Salinas et al.,
NeurIPS 2019). `marginal` is any continuous head of `event_shape = (E,)`.

- **Params**: the marginal's params, plus `cov_factor` (E, R) and `scale_diag` (E) of the
  copula, unitless. Raw: the marginal's raw layout, then the copula's.
- **log_prob**: the marginal log densities plus `log N(z | 0, C) − Σ log φ(z_i)`, by the same
  Woodbury form. **The scores `z` need the log cdf and the log survival of the marginal**
  (C1): from the cdf alone they are wrong beyond about 5 standard deviations (P1).
- **Marginals**: those of `marginal`, unchanged: the copula changes only the dependence.
- **Noise**: `z` from the low-rank normal noise, then `F_i⁻¹(Φ(z_i))` through C1's
  `from_normal_score`, with the same tail accuracy.

## 3. Cross-cutting change C1: normal scores of the continuous heads

Two private hooks on `DistributionHead`, implemented with tail accuracy by every continuous
family a copula accepts, and refused (`TypeError` naming the head) by the others:

- `_normal_score(p, y)`: `Φ⁻¹(F(y))`, from `ndtri_log(log F, log(1 − F))`. The family supplies
  `log F` and `log(1 − F)` with relative accuracy in both tails: closed forms for Normal,
  LogNormal, Logistic, Laplace, Gumbel, Weibull, Cauchy; the mirrored `betainc` for Student-t;
  `gammainc` and its complement for Gamma (Q4).
- `_from_normal_score(p, z)`: `F⁻¹(Φ(z))` for tensors `z`, the inverse: closed forms where the
  quantile is closed form (`loc + scale z` for Normal); for Student-t and Gamma, eight steps of
  safeguarded Newton on the log of the smaller tail (P3), not bisection.
- Gamma tails: `log_gammainc_pair(a, x)` returns `log P` from the series of `gammainc` below
  `x = a + √a + 1` and `log Q` from 16 steps of Legendre's continued fraction above (P2).

## 4. Tests

- Student-t heads in `cases.py`, against scipy's `multivariate_t` (joint) and `t` (marginals);
  masked marginals against the sub-distribution.
- The copula against an mpmath reference of `Π f_i · c(z)` with z from exact tails, for `z` up
  to ±30; `_normal_score` and `_from_normal_score` of every accepted family round-trip in
  float32.

## 5. Questions

| # | Question | Proposal |
|---|---|---|
| Q1 | Student-t heads | **Decided:** implement both, TriL and LowRank, with fixed `df`. |
| Q2 | Gaussian copula | **Decided:** implement after C1, as a second step; it is the main use of this group (multivariate forecasting with any marginals). |
| Q3 | Mixture of low-rank normals, `condition`, matrix normal | **Decided:** defer; none was asked for, and the mixture's marginal quantiles need a bisection over `K` components per element. |
| Q4 | Families accepted by the copula | **Decided:** only Normal, LogNormal, Logistic, Laplace, Gumbel, Weibull, Cauchy, Student-t, Gamma (C1); the others raise `TypeError`, and their tails are not written now. |
| Q5 | Names | **Decided:** `MultivariateStudentTTriL`, `MultivariateStudentTLowRank`, `GaussianCopulaLowRank`. |

## Appendix A — Measurements

- **P1 — normal scores of a Normal marginal** in float32, where the exact score is known:

  | exact `z` | `ndtri(clamp(F))` (NumPyro) | `ndtri(F, 1 − F)` | `ndtri_log(log F, log(1 − F))` |
  |---|---|---|---|
  | −30 | −5.17 | −14.12 | −30.00 |
  | −12 | −5.17 | −12.00 | −12.00 |
  | −8 | −5.17 | −8.00 | −8.00 |
  | −5 to 2 | exact | exact | exact |
  | 5 | 4.99 | 4.99 | 5.00 |
  | 8 | 5.17 | 14.12 | 8.00 |
  | 30 | 5.17 | 14.12 | 30.00 |

  From the cdf alone every observation beyond about 5 standard deviations gets the score of
  5; `1 − F` loses the upper tail from 5 on. Only log-space tails are exact.

- **P2 — gamma log tails.** Worst error of `log P` and `log Q` over `a` from 0.05 to 299 and
  `x` from `1e-30 a` to `a + 40√a`, in float32 (float64 reaches 3e-13):

  | switch to the continued fraction above | 8 steps | 12 steps | 16 steps | 24 steps |
  |---|---|---|---|---|
  | `x = a + 1` | 9e-2 | 2e-2 | 2e-3 | 2e-5 |
  | `x = a + √a + 1` | 1e-3 | 6e-5 | **2e-5** | 2e-5 |
  | `x = a + 2√a + 1` | 6e-5 | 6e-5 | 6e-5 | 6e-5 |

  The later the switch, the faster the fraction converges, until `log1p(−P)` of the series
  loses digits where `Q` is small. `a + √a + 1` with 16 steps keeps 2e-5. For `a < 1/2`, `Q`
  is small already below the switch (`Q(1e-6, 0.75) = 4e-7`, where `1 − P` is 0 in
  float32, which gave infinite scores in the evaluation at raw x10): there
  `Q = −expm1(a log x − lgamma(1 + a)) − x^a a T / Γ(1 + a)`, `T = Σ (−x)ⁿ/(n!(a + n))`, with
  `lgamma(1 + a)` from its zeta series, keeps 2e-5 in float32 and 2e-9 in float64.
- **`ndtri_log` far out.** For `log t < −5e13` its degree-5 polynomial overflowed float32 and
  returned NaN (a gamma marginal with concentration 1e20); `−√(−2 log t)` is used there.
- **P3 — the sampling graph of a copula** (ONNX export, `E = 3`, rank 1):

  | marginal | inverse | nodes | export time |
  |---|---|---|---|
  | normal | closed form | 33 | 1 s |
  | gamma | bisection, 6 steps, 32-step fraction | 6833 | 32 s |
  | gamma | bisection, 30 steps | — | over 10 min |
  | gamma | safeguarded Newton, 8 steps, 16-step fraction | 6708 | 33 s |
  | Student-t | safeguarded Newton, 8 steps | 5228 | 16 s |

  For comparison, `IndependentGamma` quantiles have 3673 nodes and `IndependentBinomial`
  16344. Newton converges in 3 to 5 steps from the Wilson–Hilferty start (gamma) or the
  larger of the normal quantile and the power-law tail (Student-t, on `asinh t`).
