# 0005 — Directions on the sphere

- **Status**: accepted
- **Date**: proposed and accepted 2026-12-01
- **Amends**: `SPEC.md` §5 (constraint `unit_vector`), §8 (special functions), §9 (cdf
  exception, KL list), §13, §14 (summaries)

The third group of the "new distributions" plan (designs 0003 and 0004 were the first two):
heads for unit vectors, the directions on the sphere `S^{E−1}` that `IndependentVonMises`
covers only for `E = 2`, as angles.

| Head | Use | Proposal |
|---|---|---|
| `PowerSpherical` | latent directions (hyperspherical VAE), embeddings on the sphere | implement: `lgamma` only, `rsample`, exact ONNX-safe sampling from noise |
| `VonMisesFisher` | observed directions (surface normals, 3-D wind, normalised embeddings with labels) | implement for every `E >= 2`: the prototype of `log I_ν` (P1) meets the `_math` accuracy, so the `E = 3`-first plan is dropped |

Contents: 1 Other libraries · 2 Heads · 3 Cross-cutting changes · 4 Tests · 5 Questions ·
Appendix A Measurements

## 1. Other libraries

Read from source at the commits of design 0003 (not installed, not run).

| | TFP `PowerSpherical` | TFP `VonMisesFisher` | Pyro | NumPyro |
|---|---|---|---|---|
| dimensions | any `d >= 2` | any `d`; the docstring says only 2–5 | `VonMises3D` (`d = 3`, `log_prob` only) | none on the sphere (`ProjectedNormal` only) |
| log normaliser | `lgamma(α) − lgamma(α + β)`, Stirling difference above `α = 8` | `log_bessel_ive`: Olver's expansion for `ν >= 50`, Temme/Steed plus a forward recurrence below, in loops; no gradient in `ν` | `log κ − log sinh κ`: `−inf` above `κ ≈ 89` in float32, NaN at 0 | — |
| density term | `κ · log1p(clip(μᵀx, −1, 1))` | `κ · μᵀx` | `κμᵀx` | — |
| sampling | `Beta` by gamma rejection (implicit gradients), Householder `u = e₁ − μ` | `d = 3`: inverse cdf; otherwise Wood's rejection in an unbounded `while_loop`, not reparameterised | — | — |
| KL | to `SphericalUniform` (via the entropy), to vMF | to `SphericalUniform` | — | — |

Tests: TFP checks `log_prob` and the KL divergences for `κ <= 4.6` only (`rtol` 3e-2 to
0.7); sample means for `κ <= 1000`.

Problems this design avoids: `κ · log1p(μᵀx)` loses `κ · eps` near the mode and returns
`−inf` near the antipode in float32 (P2); `u = e₁ − μ` is ill-conditioned when `μ ≈ e₁`;
an unbounded rejection loop cannot be exported.

## 2. Heads

Both are joint heads (`joint_ndims = 1`) over the last dim of `event_shape = (..., E)`,
`E >= 2`; leading dims index independent directions, as for `Dirichlet`. Names drop the
`Independent` prefix (design 0001, D1).

- **Params**: `loc` (`(..., E)`, new constraint `unit_vector`, no role) and `concentration`
  (`(...)`, one per direction, `positive_exp`, no role). No standardisation.
- **Support**: finite `y` with `|‖y‖² − 1| <= 1e-6 · E` (the tolerance of `Dirichlet`).
- **Masks**: a direction is observed whole or not at all. A partially observed vector is out
  of support: `NLLLoss(validate=True)` raises, and its log density is `−inf`.
- **cdf and quantiles** raise `NotImplementedError` ("no order on the sphere"), as for
  `IndependentCategorical`; `default_quantiles()` is `()`. A coordinate's marginal has no
  closed form for either family.
- **Summaries**: `mean` is `E[y] = R μ`, inside the ball, with the mean resultant length `R`;
  its direction is `loc`. `stddev` is per coordinate:
  `√(Var(t) μᵢ² + E[1 − t²] (1 − μᵢ²)/(E − 1))` with `t = μᵀy`. Default: `("mean",)`.
- **`kl_divergence_uniform(p)`** (Q1): `KL(p ‖ uniform on S^{E−1}) = log|S^{E−1}| − H(p)`,
  exact, one value per direction; `log|S^{E−1}| = log 2 + (E/2) log π − lgamma(E/2)`.
- `to_torch`: none in torch; `NotImplementedError`. `safe_value` is `loc`.

### `PowerSpherical` (De Cao and Aziz, 2020)

`p(y) ∝ (1 + μᵀy)^κ`; `s = (1 + t)/2 ~ Beta(α, β)` with `β = (E − 1)/2`, `α = β + κ`.

- **log_prob**, centred (P2):
  `κ · log((1 + t)/2) − (E − 1) log 2 − β log π + [lgamma(α + β) − lgamma(α)]`, with
  `log((1 + t)/2) = log1p(−‖y − μ‖²/4)` near the mode and `2 log(‖y + μ‖/2)` near the
  antipode, both from sums of squares; the `lgamma` difference with Stirling remainders,
  `β log(α + β) − α φ((α + β)/α) − ½ log1p(β/α) + rem(α + β) − rem(α)`. The density is 0 at
  `y = −μ` (`−inf`, the gradient grows like `κ/‖y + μ‖`): the user guide recommends
  `VonMisesFisher` as the likelihood of observed directions.
- **KL to the uniform**: `E[log p] + log|S^{E−1}|` with `E[log((1 + t)/2)] = E[log s] =
  ψ(α) − ψ(α + β)`, that is `κ(ψ(α) − ψ(α + β)) + lgamma(α + β) − lgamma(α) − (E − 1) log 2 −
  β log π + log|S^{E−1}|`; the digamma difference from Stirling's series,
  `−log1p(β/α) − 1/(2α) + 1/(2(α + β)) + r'(α) − r'(α + β)`. `has_kl` is `False` (Q1).
- **Moments**: `R = κ/(κ + E − 1)`; `Var(t) = 4αβ/((α + β)²(α + β + 1))`,
  `E[1 − t²] = 4αβ/((α + β)(α + β + 1))`: no cancellation.
- **Noise**: `{"u": U(0, 1) (...), "v": N(0, I) (..., E − 1)}`. `s` and `1 − s` from the beta
  quantile of `IndependentBeta` (bisection, "special" tier), `t = s − (1 − s)`,
  `√(1 − t²) = 2√(s(1 − s))`, then the frame step below. `sample` and `rsample` draw `s` from
  log-space gamma draws (implicit reparameterisation), as `IndependentBeta`: `rsample` yes.

### `VonMisesFisher`

`p(y) = C_E(κ) exp(κ μᵀy)`, `C_E(κ) = κ^ν / ((2π)^{E/2} I_ν(κ))`, `ν = E/2 − 1`.

- **log_prob**, centred: `−κ ‖y − μ‖²/2 − (E/2) log 2π − g_ν(κ)` with
  `g_ν(κ) = log I_ν(κ) − ν log κ − κ` (C2), finite at `κ → 0`.
- **Moments**: `R = A_ν(κ) = I_{ν+1}(κ)/I_ν(κ)`, `E[1 − t²] = (E − 1) A/κ`, and
  `Var(t) = dA/dκ`, from the derivative of the expansion (P3): the textbook form
  `1 − A² − (E − 1)A/κ` loses every digit in float32 for `κ >= 100`.
- **Noise**: `{"z": Beta((E − 1)/2, (E − 1)/2) (..., 16), "u": U(0, 1) (..., 16), "v": N(0, I)
  (..., E − 1)}`. The beta draws depend only on `E`, so they are noise. `transform_noise`
  runs Wood's rejection on 16 candidates at once and keeps the first accepted one, with
  `1 − w = 2bz/(1 − (1 − b)z)` and the acceptance test written without cancellation. Wood's
  acceptance rate is at least 0.68 for every `E` and `κ` (P4), so all 16 are rejected with
  probability below `0.32¹⁶ = 1.2e-8`; the last candidate is then kept. `sample` uses the
  same map. `rsample`: no (no stable reparameterisation of the rejection step).
- **KL** (`has_kl`): `KL = B(κ₂, κ₁) + A(κ₁) κ₂ ‖μ₁ − μ₂‖²/2`, with `B` the Bregman
  divergence of `f = log I_ν − ν log κ` (`f' = A`). `κ₂ = 0` is the uniform distribution,
  the prior of a hyperspherical VAE. For `|κ₂ − κ₁| <= κ₁/2` the two first-order terms of
  `B` cancel (15 % error in float32 at `κ = 1e4`, `κ₂/κ₁ = 1.001`), so `B` is
  `∫ (A(s) − A(κ₁)) ds` by 8-point Gauss–Legendre on `expm1(log A(s) − log A(κ₁))`: 2e-6
  relative at `κ₂/κ₁ = 1.1`, and at `1.001` the rounding of `κ₂` itself (2e-4).

**Frame step** (both heads): `v` normalised, `x₀ = [σt, √(1 − t²) v]` in the frame of
`e₁`, then the Householder reflection with `u = e₁ + σμ`, `σ = sign(μ₁)` (`+1` at 0), which
maps `e₁` to `σμ`: `‖u‖² >= 2`, so it is well conditioned for every `μ`. The result is
normalised.

## 3. Cross-cutting changes

- **C1 — constraint `unit_vector`** (§5): forward `x / ‖x‖` over the last axis, with
  `‖x‖² ≥ tiny`; raw size `prod(shape)`; inverse: the unit vector itself (needs
  `|‖v‖ − 1| <= 1e-6`).
- **C2 — Bessel functions of any order** in `_math` (§8), ONNX-safe:
  - `log_bessel_iv_scaled(ν, κ) = log I_ν(κ) − ν log κ − κ`: for `s = √(ν² + κ²) < 15` the
    power series (40 terms, log-sum-exp); above, Debye's uniform expansion with 8 terms,
    written in `s` and `t = ν/s` so that it is regular at `ν = 0` (its `t → 0` limit is
    Hankel's expansion), by Horner in `1/s`. Truncation: `24.4/s⁹ <= 7e-10` at the switch
    (12 in the prototype; 15 keeps the float64 ratio moments within 2e-7). `s` is formed
    without squaring `κ`, which overflows float32 above 1.8e19 (`κ` reaches `e^80`).
  - `log_bessel_ratio(ν, κ) = log(I_{ν+1}/I_ν)` from the difference of the two expansions,
    term by term without cancellation, or the ratio of the series; and its derivative.
- **C3 — cdf exception** (§9, design 0001 D11): directional heads join nominal heads.
- **C4 — summaries** (§14): unchanged names; `mean` and `stddev` of a directional head are
  those of the vector `y`.

## 4. Tests

- `cases.py`: both heads against mpmath references of the log density (`E` ∈ {2, 3, 5}),
  float32 against float64 up to `κ = 1e5`.
- `test_math.py`: `log_bessel_iv_scaled`, the ratio and `Var(t)` against mpmath for
  `ν <= 511.5`, `κ <= 1e6`, in float32 and float64.
- Samples: the mean and `Var(t)` of `sample` against the formulas, with tolerances from the
  sample size; the normalisation of both densities by Monte Carlo.
- ONNX: `transform_noise` and the summaries round-trip.

## 5. Questions

| # | Question | Proposal |
|---|---|---|
| Q1 | KL divergence of `PowerSpherical` | **Decided:** a new method `kl_divergence_uniform(p)` on both heads, exact; `PowerSpherical.has_kl` is `False` (no closed form between two power spherical distributions, none in TFP either), so `kl_divergence` raises with the Monte Carlo hint |
| Q2 | `VonMisesFisher` for every `E` | **Decided** by the plan of 2026-11-30: after a `log I_ν` prototype; P1 passes |
| Q3 | Names | **Decided:** `PowerSpherical`, `VonMisesFisher` |

## Appendix A — Measurements

- **P1 — `log_bessel_iv_scaled`** against mpmath (40 digits), `κ` ∈ [1e-6, 1e6]:

  | ν | 0.5 | 1 | 4 | 11.5 | 63.5 | 383 | 511.5 |
  |---|---|---|---|---|---|---|---|
  | float64, relative | 2.7e-9 | 9.2e-10 | 1.9e-10 | 1.9e-12 | 1.3e-15 | 3.9e-15 | 3.8e-15 |
  | float32, relative, `ν log(κ/(ν + s))` | 3.3e-7 | 3.7e-7 | 1.6e-7 | 3.1e-7 | 6.8e-7 | 1.3e-6 | 3.9e-6 |

  The float32 maximum is at `κ = 1e6`, from `ν log(κ/(ν + s))`; written as
  `−ν log1p((ν + ν²/(s + κ))/κ)` it has no cancellation, and the float32 error falls to
  9e-8 at `ν` = 0.5, 63.5 and 511.5.
- **P2 — `PowerSpherical` log density** in float32, maximum absolute error over 20 draws
  (reference: mpmath on the same float32 inputs):

  | `E` | `κ` | TFP form, near mode | centred, near mode | TFP form, near antipode | centred, near antipode |
  |---|---|---|---|---|---|
  | 3 | 1e3 | 6.5e-5 | 6.8e-7 | `inf` | 1.9e-3 |
  | 3 | 1e5 | 1.9e-2 | 8.1e-7 | `inf` | 2.2 |
  | 64 | 1e5 | 5.5e-2 | 4.9e-5 | `inf` | 0.19 |
  | 512 | 1e5 | 3.2e-2 | 2.1e-4 | `inf` | 0.25 |

  Near the antipode `‖y + μ‖ ≈ 3e-5`, so the rounding of the inputs' norms (1e-7) alone moves
  `log((1 + t)/2)` by `1e-7/1e-9`: the remaining error is the conditioning of the problem.
- **P3 — vMF moments** in float32, relative error over `κ` ∈ [1e-4, 1e6]:

  | ν | 0.5 | 1 | 4 | 11.5 | 63.5 | 383 |
  |---|---|---|---|---|---|---|
  | `1 − A` | 6.2e-6 | 1.0e-6 | 1.7e-7 | 2.1e-7 | 2.3e-7 | 1.8e-7 |
  | `Var(t)`, `1 − A² − (E − 1)A/κ` | 2.7e4 | 1.3e4 | 1.3e4 | 3.2e3 | 6.1e2 | 1.2e2 |
  | `Var(t)`, derivative of the expansion | 1.5e-4 | 2.6e-5 | 3.3e-6 | 6.5e-6 | 4.8e-7 | 6.9e-7 |

- **P4 — Wood's acceptance rate** (400 000 draws per cell), minimum over
  `κ` ∈ [1e-3, 1e5]: `E = 3` 0.681, `E = 4` 0.688, `E = 8` 0.699, `E = 64` 0.707,
  `E = 1024` 0.709, reached at large `κ`. Probability that 16 candidates all fail:
  `(1 − 0.681)¹⁶ = 1.2e-8`.
