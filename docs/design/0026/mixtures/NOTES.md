# Draft 0026 — the CRPS of `IndependentMixtureLaplace` and `IndependentMixtureLogNormal`

Research notes for a design record; nothing here is library code. Files in this folder:

| File | What |
|---|---|
| `proto.py` | the forms (A, B, naive) as plain functions of `logits, loc, scale, y`, and the measurements L, R, K1, P, G, C |
| `output.txt` | the output of `proto.py` quoted below (one run, 2026-12-16, machine under load ~20) |
| `quickcheck.py` | the two pair formulas against mpmath quadrature of `E|X - Y| = ∫ F_X(1 − F_Y) + F_Y(1 − F_X)` |
| `gl_accuracy.py`, `mass_float32.py` | accuracy of the Gauss-Legendre normal mass against `ndtr` differences |
| `profile_pieces.py` | time of the pieces of the log-normal form |

Both heads have `K` components per element, `w = softmax(logits)`, `loc` and `scale` of
shape `(*event_shape, K)`. Laplace: `X_k ~ Laplace(loc_k, scale_k)`, the density
`exp(−|x − μ|/b)/(2b)`. Log-normal: `log X_k ~ N(loc_k, scale_k²)`; `M_k = exp(loc_k +
scale_k²/2)` is the component mean. Below, `μ` = `loc`, `b` or `s` = `scale`.

## 1. The score of a mixture, and two ways to sum it

For a mixture with finite mean, `CRPS = E|X − y| − ½E|X − X'|` gives

    (A)  CRPS = Σ_i w_i E|X_i − y| − ½ Σ_ij w_i w_j E|X_i − X_j|

the form of `IndependentMixtureNormal._crps` [Grimit et al. 2006]. Since `Σ_j w_j = 1`,
`Σ_i w_i c_i = ½ Σ_ij w_i w_j (c_i + c_j)`, so the same score is

    (B)  CRPS = ½ Σ_ij w_i w_j B_ij,   B_ij = E|X_i − y| + E|X_j − y| − E|X_i − X_j|.

For points, `|a − y| + |b − y| − |a − b| = 2 (min(a, b) − y)_+ + 2 (y − max(a, b))_+`
(check the three cases y below, between, above). With `X_i`, `X_j` independent this gives
`B_ij = 2 E[(min(X_i, X_j) − y)_+ + (y − max(X_i, X_j))_+] ≥ 0`, and `B_ii = 2 CRPS_i(y)`
(an independent copy). So B is a weighted sum of non-negative terms; A subtracts two
sums. Neither is centred by itself: B is only useful if each `B_ij` is formed without its
large parts. Sections 2 and 3 do that.

Why A is not enough (measured, P and K1 below):

- **A component of small weight or small scale far from the target.** Every `E|X_i − y|`
  and `E|X_i − X_j|` is of the size of the distance between components, the score of
  the size of the scales. Laplace, A: 1.2e-3 and 3.4e-3 at raw values of scale 10 and 30
  (the normal mixture of the library has 1.1e-3 and 1.7e-3 there, design 0011 A2), 7e-5
  with scales 1e-3 : 1 : 1e3. The worst rows have one dominant component of scale 1e-6
  and a second of weight 1e-4 and scale 10 at a distance of 10.
- **Wide log-normal components.** `E|X − y| → M` and `½E|X − X'| = M erf(s/2) → M`
  while the score is about `M erfc(s/2)`: A loses `1/erfc(s/2)` (30 at `s = 3`, 5e4 at
  `s = 6`). In float64 at `K = 1`, A differs from `IndependentLogNormal.crps` by up to
  100 % at raw values of scale 3 (scales up to 11). This is why the library's
  single-component score switches to a second form at `scale = 1`.

## 2. Laplace mixture

### 2.1 Published form

No published closed form of the CRPS of a Laplace mixture is known to me. The parts:
`E|X − y| = d + b e^{−d/b}` with `d = |y − μ|`, from the single-component score
`d + b e^{−d/b} − 3b/4` [Jordan et al. 2019]. `E|X_i − X_j|` is derived here.

### 2.2 E|X_i − X_j| for two independent Laplace variables

Let `m = μ_i − μ_j`, `a = |m|`, and `S = X_i − X_j − m = b_i L_1 − b_j L_2` with `L`
standard Laplace (symmetric, so `−L_2 ~ L_2`).

1. Characteristic function: `φ_S(t) = 1/((1 + b_i²t²)(1 + b_j²t²))`. For `b_i ≠ b_j`,
   partial fractions give `φ_S = (b_i² φ_{b_i} − b_j² φ_{b_j}) / (b_i² − b_j²)` with
   `φ_b(t) = 1/(1 + b²t²)` the characteristic function of `Laplace(0, b)`. So the density
   of `S` is the signed combination of the two Laplace densities with these weights.
2. `E|m + bL| = h(b) = a + b e^{−a/b}`. By linearity,
   `E|X_i − X_j| = (b_i² h(b_i) − b_j² h(b_j)) / (b_i² − b_j²) = a + H`,
   `H = (b_i³ e^{−a/b_i} − b_j³ e^{−a/b_j}) / (b_i² − b_j²)`.
3. `H` is a divided difference: it divides by `b_i − b_j`. Let `b_1 = max`, `b_2 = min`,
   `δ = b_1 − b_2 ≥ 0`, `u = a δ/(b_1 b_2) ≥ 0`. Factor `e^{−a/b_1}`:
   `b_1³ − b_2³ e^{−u} = δ (b_1² + b_1 b_2 + b_2²) + b_2³ (1 − e^{−u})`. Divide by
   `b_1² − b_2² = δ (b_1 + b_2)` and use `(1 − e^{−u})/δ = (a/(b_1 b_2)) ψ(u)` with
   `ψ(u) = (1 − e^{−u})/u`:

       H = e^{−a/b_1} (b_1 (1 + r + r²) + a r² ψ(u)) / (1 + r),   r = b_2/b_1 ∈ (0, 1].

   Every term is non-negative, `ψ ∈ (0, 1]` (series below `u = 0.1`, `(1 − e^{−u})/u`
   above), and nothing divides by `δ`. Limits: `b_1 = b_2 = b` gives
   `e^{−a/b}(3b/2 + a/2)`; `a = 0` gives `(b_1² + b_1 b_2 + b_2²)/(b_1 + b_2)`; both give
   `3b/2 = E|X − X'|`, the diagonal term.
4. The rewriting is an algebraic identity for either order of `b_i`, `b_j`, so the
   derivative is right at ties (`torch.maximum`/`minimum` split a tie's gradient evenly,
   checked). `d(a + H)/da = 0` at `a = 0`, so the kink of `|m|` is harmless.

Checked: `quickcheck.py` against mpmath quadrature (6 points, relative error 0 to 1e-41);
R, 2000 points with scales from 1e-6 to 1e6, scale ratios as close as 1 + 1e-12 and
`a` from 1e-6 to 1e2 scales: 4.2e-16 in float64; L: `E|X_i − X_j|` tends linearly to
`3b/2` as component `j` approaches `i`, to 0 at `ε = 0`, in float64 and float32.

### 2.3 Form A (the model)

`Σ_i w_i (d_i + b_i e^{−d_i/b_i}) − ½ Σ_ij w_i w_j (a_ij + H_ij)`. At `K = 1`:
`d + b e^{−z} − 3b/4`, the library's score (1.1e-15 in float64, K1).

### 2.4 Form B (recommended)

In `B_ij = (d_i + g_i) + (d_j + g_j) − (a + H)`, `g_k = b_k e^{−d_k/b_k}`, two groups of
terms are large and cancel:

- `d_i + d_j − a = 2 max(0, min(μ_i, μ_j) − y, y − max(μ_i, μ_j))` (the point identity of
  section 1): of the size of the distance of `y` beyond both locations, formed from
  differences `y − μ`; 0 between them.
- `H = b_1 e^{−a/b_1} + e^{−a/b_1} r² (b_1 + a ψ(u))/(1 + r)`, since
  `(1 + r + r²)/(1 + r) = 1 + r²/(1 + r)`. With `1` the component of the larger scale,
  `g_1 − b_1 e^{−a/b_1} = b_1 (e^{−d_1/b_1} − e^{−a/b_1})`, taken as
  `b_1 e^{−a/b_1} expm1((a − d_1)/b_1)` when `|a − d_1| < b_1` and as the difference
  otherwise (the two exponentials then differ by a factor `e`). `a − d_1` lies in
  `[−d_2, d_2]` (triangle inequality); when `y` and `μ_2` lie strictly on the same side of
  `μ_1` it equals `sign(μ_1 − μ_2)(y − μ_2)`, one rounding instead of a difference of two
  distances of the size of `a` (this was the remaining 7e-5 at raw scale 10).

So

    B_ij = 2 max(0, min(μ) − y, y − max(μ)) + g_2 + b_1 (e^{−d_1/b_1} − e^{−a/b_1})
           − e^{−a/b_1} r² (b_1 + a ψ(u)) / (1 + r)

with no term of the size of the locations or of the distance between components.

**Kinks.** `B_ij` is continuously differentiable in `y` and the locations, but its
pieces have kinks (at `y = μ_k`, at `μ_i = μ_j`). Each piece must take the mean of its
one-sided derivatives (as `abs` does, and `torch.maximum`, which splits ties); then the
sum is right. With `clamp(min=0)` for the `max(0, ·)` and a non-strict side test, the
derivative in `y` was off by 0.25 in float64 wherever `y` equals a location exactly
(which float32 rounding produces for scales near 1e-6 of the location); with `relu` in the
far-target form below, by 0.46. After the change: `|dCRPS/dy − (2F − 1)| ≤ 7.8e-16`
(float64) and 3.8e-7 (float32) in every regime (G).

**Far targets and the gradient in the logits.** In A and in the pair sum of B, the
derivative in the logits is `w_k (c_k − Σ_j w_j c_j)` with every `c_k` of the size of
`|y − μ|`; for a target far outside the mixture the difference loses
`eps·|y − μ|/spread`. With `E|X − y| = (y − E X) + 2 E(X − y)_+`,

    CRPS = (y − mean) − ½ G + Σ_k w_k · 2E(X_k − y)_+,   G = Σ_ij w_i w_j E|X_i − X_j|

(and its mirror below), where `y` stands outside the weighted sums. It is used where
`y − mean > max(G, (|y| + |mean|)/8)`: the first bound keeps the score above
`(y − mean)/2` (cancellation at most 3), the second keeps the rounding of `y − mean`
below `16 eps` of the score. For the Laplace, `2E(X − y)_+ = d + g − (y − μ)`
(`abs`, not `relu`, for the kink). Effect, G: the largest logits error per row goes from
1.8e-3 to 4.2e-6 (coinciding components, targets up to 1000 scales away) and from 3.6e-2
to 3.1e-5 (scales 1e-3 : 1 : 1e3).

### 2.5 Row for SPEC §9.5

| Head | `crps(p, y)` |
|---|---|
| `IndependentMixtureLaplace` | `½ Σᵢⱼ wᵢwⱼ Bᵢⱼ`, `Bᵢⱼ = 2·max(0, min(locᵢ, locⱼ) − y, y − max(locᵢ, locⱼ)) + b₂e^{−d₂/b₂} + b₁(e^{−d₁/b₁} − e^{−a/b₁}) − e^{−a/b₁}r²(b₁ + a·ψ(u))/(1 + r)`, with `1` the component of the larger scale, `a = |locᵢ − locⱼ|`, `r = b₂/b₁`, `u = a(b₁ − b₂)/(b₁b₂)`, `ψ(u) = (1 − e^{−u})/u`; the difference of exponentials by `expm1` within one scale, `a − d₁` as `±(y − loc₂)` when `y` and `loc₂` are on one side of `loc₁`. Beyond the mixture, `|y − mean| > max(G, (|y| + |mean|)/8)`: `|y − mean| − G/2 + Σ wₖ(dₖ + gₖ ∓ (y − locₖ))`, `G = E|X − X'|` |

## 3. Log-normal mixture

### 3.1 Published form

The single-component score `y(2Φ(w) − 1) − 2M(Φ(w − s) + Φ(s/√2) − 1)`,
`w = (log y − μ)/s` [Baran and Lerch 2015], so
`E|X − y| = y(2Φ(w) − 1) + M(2Φ(s − w) − 1)` (add `½E|X − X'| = M erf(s/2)`). No
published form of `E|X_i − X_j|` for two log-normal variables with different parameters
is known to me; it is derived here.

### 3.2 E|X_i − X_j| for two independent log-normal variables

Let `A = log X_i ~ N(μ_i, s_i²)`, `B = log X_j ~ N(μ_j, s_j²)`, independent.

1. `|e^A − e^B| = e^B |e^D − 1|` with `D = A − B ~ N(μ_i − μ_j, τ²)`,
   `τ² = s_i² + s_j²`. `(B, D)` is jointly normal with `Cov(B, D) = −s_j²`.
2. Exponential tilting: for jointly normal `(B, D)`, `E[e^B g(D)] = E[e^B] · E[g(D̃)]`
   with `D̃ ~ N(E D + Cov(B, D), Var D)` (the density `e^B p(b, d)/E e^B` is normal with
   the mean of `D` shifted by its covariance with `B`). So
   `E|X_i − X_j| = M_j · E|L − 1|` with `L = e^{D̃}`, `D̃ ~ N(μ_i − μ_j − s_j², τ²)`,
   a log-normal variable with mean `M_i/M_j`.
3. The single-component `E|L − y|` at `y = 1` gives

       E|X_i − X_j| = M_i erf(v_i/√2) + M_j erf(v_j/√2),
       v_i = (μ_i − μ_j + s_i²)/τ,   v_j = (μ_j − μ_i + s_j²)/τ,   v_i + v_j = τ.

   Symmetric in `i, j`. On the diagonal `v = s/√2`: `2M erf(s/2) = E|X − X'|`.
4. **Centring.** `v_i − v_j = 2(log M_i − log M_j)/τ`. With `Δ = |log M_i − log M_j|`,
   `a` the component of the larger mean and `b` the other, `v_a = τ/2 + Δ/τ > 0` and
   `v_b = τ/2 − Δ/τ`. Writing `M_a = M_b + (M_a − M_b)`:

       E|X_i − X_j| = 2 M_b P(|Z + Δ/τ| < τ/2) + M_a (1 − e^{−Δ}) erf((τ/2 + Δ/τ)/√2)

   (`erf(v_a/√2) + erf(v_b/√2) = 2P(−v_a < Z < v_b)`, an interval of width `τ` centred at
   `−Δ/τ`). Both terms are non-negative. Nearly coinciding components: both terms of the
   size of `τ M`, like the result. `Δ = (μ_i − μ_j) + (s_i − s_j)(s_i + s_j)/2`, formed from
   differences.
5. The probability is the normal mass over a known width `τ`: below `τ = 2`, 5-point
   Gauss-Legendre around the midpoint in 5 pieces (float64) or 3 (float32, a Python
   choice on the dtype); above, `_bounds.mass` (`ndtr` with a relative lower tail).
   Measured on centres in `[−3, 0]` and widths 0.5 to 2: 4.9e-14 (float64, 5 pieces),
   5.0e-7 (float32, 3 pieces), against 1.8e-6 for `_bounds.mass` in float32
   (`mass_float32.py`). One piece over a half-width of 0.25 has up to 3e-9 at a centre of
   −6 (`gl_accuracy.py`), so one piece, as `_bounds.integrate_around` is used by the
   library below `scale = 1e-3`, would not reach 1e-13 at `τ` near 0.5.
6. `1 − e^{−Δ}` is `−expm1(−Δ)` below 1 and `1 − exp(−Δ)` above: torch differentiates
   `expm1` as `expm1(x) + 1`, which is 0 once `expm1(−Δ)` rounds to −1 (`Δ > 37` in
   float64). With `expm1` throughout, `dCRPS/dy` was 0 instead of −1 for `y` below about
   `1e-20` of the median (measured).
7. **A target is a component of scale 0**: `E|X − y|` is the same function with
   `log M_j = log y` and `τ = s`. For `y ≤ M` it is exactly the library's narrow form
   plus `M erf(s/2)`; for `y > M` its mirror, which keeps both terms non-negative where
   the library's form has a sign change for `M < y < e^{μ + s²}`. `y ≤ 0`: `M − y`.

Checked: `quickcheck.py` (5 points against quadrature, ≤ 2e-37); R, 2000 points, scales
1e-6 to 1, scale ratios down to 1 + 1e-12, means from equal to 3 apart: 6.4e-16; L.

### 3.3 Form A

`Σ_i w_i E|X_i − y| − ½ Σ_ij w_i w_j E|X_i − X_j|` with 3.2. Accurate for scales below
about 1 and wrong for wide components (section 1): not adopted.

### 3.4 Form B (recommended): one form per kind of pair

`LN_NARROW = 1` (the switch of `IndependentLogNormal._crps`).

- **Both narrow** (`s_i, s_j < 1`): `B_ij = E|X_i − y| + E|X_j − y| − E|X_i − X_j|`, each
  term by 3.2.
- **Both wide**: `|a − b| = a + b − 2 min(a, b)` makes the means cancel exactly:
  `B_ij = 2 (y − m_i − m_j + m_ij)` with `m_k = E min(X_k, y) = yΦ(−w_k) + M_kΦ(w_k − s_k)`
  and `m_ij = E min(X_i, X_j) = M_iΦ(−v_i) + M_jΦ(−v_j)` (from 3.2.3 and
  `1 − erf(v/√2) = 2Φ(−v)`), each product `exp(log M + log_ndtr(·))`. At `K = 1` this is
  the library's wide form `y erf(w/√2) − 2MΦ(w − s) + 2MΦ(−s/√2)`.
- **Mixed** (`i` narrow, `j` wide). Neither form is centred when the narrow component is
  near `y`: the first has terms of the size of `M_j`, the second of `y`. From the
  expressions of `E|X_j − y|` and `E|X_i − X_j|` in 3.1 and 3.2.3, with
  `w_j = (log y − μ_j)/s_j`:

      B_ij = E|X_i − y| + (y − M_i) erf(w_j/√2) + 2M_i (Φ(w_j) − Φ(v_i))
             + 2M_j (Φ(v_i − τ) − Φ(w_j − s_j)).

  Both cdf differences are masses over widths formed from parameter differences, with
  `τ − s_j = s_i²/(τ + s_j)`:
  `δ_1 = w_j − v_i = (log y − μ_i)/s_j + s_i²((μ_i − μ_j)/(τ + s_j) − s_j)/(s_j τ)` and
  `δ_2 = (v_i − τ) − (w_j − s_j) = −δ_1 − s_i²/(τ + s_j)`. They are small when `y` is near
  `M_i` and `s_i` is small, and then all four terms are of the size of the score. The
  second is `∫ exp(log M_j + log φ(x)) dx` in log space (`M_jφ(w_j − s_j) = yφ(w_j)`);
  `y − M_i = −y expm1(log M_i − log y)` within one unit. The mixed form has terms of the
  size of `M_i`, so it is used while `log M_i − log y < 0.5` (`LN_MIX_SWITCH`); above,
  where the narrow component lies far above `y`, the wide form's terms are of the size of
  `y` and `M_j` and it is used instead. Before this switch, rows with a narrow component
  `e^{28}` above `y` had errors of 100 %.
- **`y ≤ 0`**: `B_ij = 2 (m_ij − y)`.
- **Far targets**: as 2.4, with `2E(X − y)_+ = 2(MΦ(s − w) − yΦ(−w))` and
  `2E(y − X)_+ = 2(yΦ(w) − MΦ(w − s))` (each cancels only in its far tail, where it is
  negligible), and the mean `Σ w_k M_k`. Effect, G: the logits error goes from 5.4e14 to
  2.6e-5 (wide components, targets 10 spreads away, `y` up to `e^{45}`), from 3.5 to
  1.8e-7 (spread 0.01, targets 1000 spreads away) and from 1.4 to 8.7e-7 (coinciding,
  spread 1).

`LN_MIX_SWITCH = 0.5` comes from a size argument (for a narrow component slightly above
`y`, the mixed form loses about `M_i/B_ij` and the wide form `y/B_ij`; they cross near
`log(M_i/y) ≈ 0.3` to 1 for `s_j ≈ 1`); it was not tuned by measurement.

### 3.5 Row for SPEC §9.5

| Head | `crps(p, y)` |
|---|---|
| `IndependentMixtureLogNormal` | `½ Σᵢⱼ wᵢwⱼ Bᵢⱼ`. `E\|Xᵢ − Xⱼ\| = 2M_b·P(\|Z + Δ/τ\| < τ/2) + M_a(1 − e^{−Δ})·erf((τ/2 + Δ/τ)/√2)`, `τ = hypot(scaleᵢ, scaleⱼ)`, `Δ = \|log Mᵢ − log Mⱼ\|` from differences, `a` the component of the larger mean; a target is a component of scale 0. Both scales below 1: `Bᵢⱼ = E\|Xᵢ − y\| + E\|Xⱼ − y\| − E\|Xᵢ − Xⱼ\|`; both at least 1: `2(y − E min(Xᵢ, y) − E min(Xⱼ, y) + E min(Xᵢ, Xⱼ))`, products in log space; `i` narrow, `j` wide, `log Mᵢ − log y < 0.5`: `E\|Xᵢ − y\| + (y − Mᵢ)erf(wⱼ/√2) + 2Mᵢ(Φ(wⱼ) − Φ(vᵢ)) + 2Mⱼ(Φ(vᵢ − τ) − Φ(wⱼ − sⱼ))`, both differences over widths formed from parameter differences. The mass over a width below 2 by Gauss-Legendre around its midpoint. `y <= 0`: `Bᵢⱼ = 2(E min(Xᵢ, Xⱼ) − y)`. Beyond the mixture: as the Laplace row |

## 4. Measurements (copied from `output.txt`)

### R — float64 against mpmath quadrature of the definition

8 rows from each regime of P (88 Laplace, 136 log-normal rows), mpmath at 30 digits,
error relative to `max(score, 1e-3 · smallest spread)`.

| | A | B |
|---|---|---|
| Laplace, all regimes | 1.8e-13 | 8.1e-16 |
| log-normal, all regimes | 4.8e+74 (wide components) | 7.1e-13 |
| log-normal, without raw scales 10, 30 | 4.8e-14 | 2.7e-13 (`loc ~ N(0, 9)`, spread 1e-4: the float64 conditioning) |

The pair terms alone against 40-digit closed forms: 4.2e-16 (Laplace) and 6.4e-16
(log-normal), 2000 points each (above).

### K1 — `K = 1` against the single-component heads, float64

| Rows | Laplace, B | log-normal, B |
|---|---|---|
| raw values of scale 1 | 4.3e-16 | 1.2e-12; on the rows beyond 1e-13, against 50 digits: library 9.1e-13, B 1.8e-15 |
| raw values of scale 3 | 4.3e-16 | 8.5e-12; library 9.5e-12, B 1.1e-12 |
| spread 1e-3 and 1e-6, `loc = 0` | 4.4e-16 | 2.5e-15 |
| spread 1e-3, `loc ~ N(0, 1)` | 4.2e-16 | 4.1e-13; library 5.0e-13, B 2.3e-13 |
| spread 1e-6, `loc ~ N(0, 1)` | 4.3e-16 | 6.1e-10; library 4.0e-10, B 1.0e-10 |

Laplace meets 1e-13 everywhere. The log-normal does not, and the library is the larger
error on every such row: near `scale = 0.5` its `ndtr` difference (`_bounds.mass`) leaves
9e-13; at `scale` 2 to 11 both wide forms are limited by `log_ndtr` of arguments near −8,
whose float64 relative error times its size (about 30 to 60) is 1e-12 in the exponent;
at spread 1e-6 and `loc ~ N(0, 1)` the inputs themselves: `log y` is rounded to
`eps·|log y|`, which is 2e-10 of the spread. At `loc = 0` both agree to 2.5e-15. Form A
differs by up to 100 % at raw scale 3 (section 1).

### L — the cross term tends to the diagonal

`E|X_i − X_j|` with component `j` = `i` moved by `ε` (location by `ε·scale`, scale by
`1 + ε`), relative difference to `E|X − X'|`: linear in `ε` from 1e-1 to 1e-12 and 0 at
`ε = 0`, float64 and float32 (float32 reaches its rounding, 1.1e-7, below `ε = 1e-7`).

### P — float32 against float64 on the same float32-rounded inputs

20000 rows, `K = 3`, error relative to `max(score, 1e-3 · smallest component spread)`;
reference B in float64. "resolved": rows where `2^-24 · max(|y| or |log y|, max|loc|) /
min scale < 1e-6` (rows kept / error of B). "naive": the uncentred expressions (Laplace:
the divided difference of 2.2.2 with its equal-scale limit; log-normal: 3.1 and 3.2.3 as
printed). No value of A or B was negative or non-finite in any regime ("bad" = 0).

**Laplace**

| regime | A | B | naive | B, resolved | `log_prob` |
|---|---|---|---|---|---|
| head, raw scale 1 | 1.2e-06 | 4.8e-07 | 2.5e-04 | 19107 / 4.8e-07 | 3.8e-07 |
| head, raw scale 10 | 1.2e-03 | 8.1e-07 | 9.9e-04 | 2298 / 5.4e-07 | 2.9e-07 |
| head, raw scale 30 | 3.4e-03 | 9.2e-07 | 3.4e-03 | 2028 / 3.4e-07 | 5.1e-07 |
| coinciding (1e-3 of a scale) | 9.8e-07 | 6.5e-07 | 6.0e-02 | 4699 / 6.5e-07 | 2.3e-07 |
| coinciding (1e-6) | 1.0e-06 | 7.5e-07 | 6.5e-01 | 4714 / 4.0e-07 | 2.4e-07 |
| identical components | 9.3e-07 | 5.9e-07 | 9.3e-07 | 4652 / 5.9e-07 | 2.4e-07 |
| far apart (1e3 scales) | 3.5e-06 | 9.4e-07 | 3.5e-06 | 0 / – | 3.7e-07 |
| scales 1e-3 : 1 : 1e3, together | 6.6e-05 | 7.0e-07 | 6.6e-05 | 8 / 2.6e-07 | 4.4e-07 |
| scales 1e-3 : 1 : 1e3, apart | 7.1e-05 | 6.8e-07 | 7.1e-05 | 0 / – | 1.0e-06 |
| location 250000, scale 0.5 | 9.4e-07 | 4.3e-07 | 2.7e-05 | 0 / – | 2.1e-07 |
| weight 1e-3 at 1e3 scales | 1.8e-06 | 3.6e-07 | 1.8e-06 | 0 / – | 2.1e-07 |

Targets in every regime: at a component's mode, in its body, and 10 and 1000 of its
scales away on either side. B is below 9.4e-7 everywhere.

**Log-normal**

| regime | A | B | naive | B, resolved | `log_prob` |
|---|---|---|---|---|---|
| head, raw scale 1 | 3.6e-04 | 1.5e-06 | 3.6e-04 | 19250 / 1.5e-06 | 1.6e-06 |
| head, raw scale 10 (4960 rows with a mean beyond float32 left out) | 2.5e+22 | 1.2 | 6.4e+23 | 1283 / 1.3e-05 | 0.71 |
| head, raw scale 30 (13977 left out) | 8.8e+27 | 1.4 | 8.8e+27 | 55 / 1.1e-05 | 0.66 |
| narrow 1e-2, `loc` ~ spread | 1.0e-06 | 8.2e-07 | 3.6e-04 | 11539 / 8.2e-07 | 4.8e-07 |
| narrow 1e-4, `loc` ~ spread | 9.7e-07 | 8.5e-07 | 2.7e-02 | 11521 / 8.5e-07 | 1.7e-06 |
| narrow 1e-6, `loc` ~ spread | 1.1e-06 | 9.5e-07 | 2.4 (0.15 % negative) | 11515 / 9.5e-07 | 3.3e-06 |
| narrow 1e-4, `loc ~ N(0, 9)` | 4.2e-03 | 4.2e-03 | 2.1e-02 | 2 / 6.8e-07 | 1.5e-02 |
| coinciding, spread 1e-2 | 1.1e-06 | 8.0e-07 | 3.8e-04 | 13379 / 8.0e-07 | 6.7e-07 |
| coinciding, spread 1 | 2.2e-06 | 1.1e-06 | 4.2e-06 | 13301 / 1.1e-06 | 3.9e-07 |
| identical components | 3.8e-06 | 1.1e-06 | 4.5e-05 | 13293 / 1.1e-06 | 3.7e-07 |
| far apart, 1e3 spreads | 2.5e-05 | 2.5e-05 | 2.2e-04 | 0 / – | 2.8e-04 |
| far apart, spread 0.5, means e^0 to e^10 | 9.3e-06 | 7.7e-06 | 9.3e-06 | 463 / 2.5e-06 | 3.9e-07 |
| scales 1e-6 : 1e-3 : 1, together | 5.2e-05 | 2.0e-06 | 5.6e-03 | 6564 / 1.6e-06 | 4.2e-07 |
| scales 1e-6 : 1e-3 : 1, apart | 5.5e-05 | 3.5e-05 | 1.5e-03 | 0 / – | 1.2e-02 |
| wide (spread 3) | 8.7e-04 | 1.4e-06 | 8.7e-04 | 17422 / 1.4e-06 | 7.0e-06 |
| `y <= 0` and `y` in (1e-35, 1) | 1.3e-06 | 9.0e-07 | 3.0e-06 (8004 non-finite) | 10823 / 9.0e-07 | 7.0e-07 |
| weight 1e-3 at 150 times the mean | 2.4e-06 | 1.7e-06 | 2.8e-05 | 0 / – | 5.0e-07 |

Targets `exp(loc + scale·t)`, `t` as for the Laplace, `|log y| ≤ 80`. Reading:

- Where float32 resolves the inputs, B is between 6.8e-7 and 2.5e-6, except the
  raw-scale-10 and -30 rows (1.3e-5, 1.1e-5), whose scores are near 1e13: `exp` of a
  float32 exponent of size 30 to 60 carries `eps` times that exponent.
- The other large numbers are the conditioning of the inputs, which `log_prob` shares:
  "far apart, 1e3 spreads" has log-locations up to 2 with spreads 1e-3 (`log y` rounded
  to 2e-4 of the spread; `log_prob` 2.8e-4), "scales apart" and `loc ~ N(0, 9)` have
  spreads 1e-6 and 1e-4 at log-locations up to 1 and 9.
- The naive form loses up to 2.4 at spread 1e-6 and is negative in 0.15 % of the rows;
  A loses 8.7e-4 on wide components and 5e-5 with scale ratios of 1e6.

### G — gradients of form B

Per row, `max|g32 − g64| / (1 + max|g64|)` over (`loc`, `scale`) and over `logits`;
"A vs B": float64 gradients in (`loc`, `scale`) of A and B, per element; `dy`:
`|dCRPS/dy − (2F(y) − 1)|`. No non-finite gradient, float32 or float64, in any regime.

| regime | loc, scale (all / resolved) | logits | logits, B without the far-target form | A vs B | dy f64 | dy f32 |
|---|---|---|---|---|---|---|
| **Laplace** head, raw scale 1 | 1.5e-07 / 1.5e-07 | 3.8e-07 | 1.2e-06 | 3.3e-16 | 7.8e-16 | 3.2e-07 |
| head, raw scale 30 | 1.4e-07 / 1.4e-07 | 1.5e-05 | 4.1e-05 | 3.8e-16 | 7.8e-16 | 2.8e-07 |
| coinciding (1e-6) | 1.5e-07 / 1.1e-07 | 3.6e-06 | 1.9e-03 | 3.3e-16 | 6.7e-16 | 3.6e-07 |
| scales 1e-3 : 1 : 1e3, together | 1.3e-07 / 4.8e-08 | 3.1e-05 | 3.6e-02 | 3.5e-16 | 6.7e-16 | 3.3e-07 |
| location 250000 | 1.5e-07 / – | 3.2e-04 | 3.2e-04 | 3.2e-16 | 6.7e-16 | 3.8e-07 |
| (largest over all 11 Laplace regimes) | 1.6e-07 | 3.2e-04 | 3.6e-02 | 4.3e-16 | 7.8e-16 | 3.8e-07 |
| **log-normal** head, raw scale 1 | 5.6e-06 / 5.6e-06 | 4.3e-06 | 1.3e-05 | 5.0e-13 | 1.5e-14 | 1.0e-06 |
| head, raw scale 10 | 1.8 / 1.8e-05 | 13 / 3.9 (resolved) | 13 / 3.9 | (A wrong) | 4.2e-09 | 0.90 |
| narrow 1e-2 | 3.1e-07 / 3.1e-07 | 1.8e-07 | 3.5 | 8.6e-16 | 7.8e-16 | 4.1e-07 |
| narrow 1e-6 | 2.9e-07 / 2.9e-07 | 4.8e-10 | 4.8e-10 | 3.6e-16 | 6.7e-16 | 3.9e-07 |
| coinciding, spread 1 | 5.4e-07 / 5.4e-07 | 8.7e-07 | 1.4 | 3.6e-14 | 1.2e-14 | 6.9e-06 |
| identical components | 2.1e-07 / 2.1e-07 | 4.0e-08 | 6.3e+21 | 1.8e-15 | 7.8e-16 | 5.6e-07 |
| far apart, spread 0.5, means e^0 to e^10 | 2.8e-05 / 7.4e-06 | 1.2e-04 | 4.5e-03 | 2.0e-12 | 2.9e-15 | 1.5e-06 |
| scales 1e-6 : 1e-3 : 1, together | 3.2e-07 / 2.7e-07 | 2.7e-07 | 1.8e-02 | 3.4e-15 | 9.8e-15 | 7.2e-07 |
| wide (spread 3) | 6.8e-05 / 6.8e-05 | 2.6e-05 | 5.4e+14 | 5.4e-12 | 1.1e-14 | 4.1e-06 |
| `y <= 0`, tiny `y` | 8.9e-07 / 4.1e-07 | 4.7e-07 | 1.2e-06 | 3.2e-15 | 1.3e-14 | 7.6e-06 |

(The full table, all regimes, is in `output.txt`.) Reading:

- `dCRPS/dy = 2F(y) − 1` to 1e-14 in float64 everywhere except raw scale 10 and 30
  (4e-9, scores near 1e13); in float32 to 1e-6 on resolved inputs, 4e-6 to 8e-6 on wide
  components (the float32 gradient of `log_ndtr`, 1e-5 by its docstring), and up to 0.9
  where the inputs are not resolved (raw scale 10, 30; spreads 1e-6 at log-locations near
  1), where `F(y)` itself is not.
- `loc`, `scale`: 3e-7 to 6e-6 on resolved inputs; 6.8e-5 on wide components (again the
  `log_ndtr` gradient, through products `exp(log M + log_ndtr)`), 1.8e-5 at raw scale 10.
- Logits at raw scale 10 (3.9 on resolved rows): rows with one weight within 1e-6 of 1
  and scores of 1e10 to 1e11. The softmax Jacobian forms `c_k − Σ_j w_j c_j` from terms of
  the size of the score, an absolute error of `eps · score` against a logits gradient
  of 1e3. The far-target form does not apply (the target is inside the dominant
  component) and nothing in this draft removes it.

### C — cost

4000 elements, `K = 3`, the score and its backward pass through the head, float32, one
thread, median of 200 steps, ms. The machine had a load average near 20 from other jobs
during this run; the NLL took 0.64 to 0.73 ms here and 0.35 ms for the normal mixture in
design 0011 C, so the absolute times are inflated, the ratios less so.

| Head | `nll` | A | B | ratio B / NLL |
|---|---|---|---|---|
| `IndependentMixtureNormal` (library score, for scale) | 0.73 | 2.41 | – | 3.3 |
| `IndependentMixtureLaplace` | 0.64 | 5.24 | 14.25 | 22 |
| `IndependentMixtureLogNormal` | 0.71 | 25.10 | 72.60 | 102 |

B evaluates every pair form for every pair and selects with `torch.where` (no branch on
tensor values, SPEC §8.6). For the log-normal the time goes to the Gauss-Legendre masses
(25 or 15 `exp` per term) and `log_ndtr`: in `profile_pieces.py` (4000 × 9 pairs, under
the same load) the pair term took 18 ms, the signed mass 14 ms, the tilted mass 26 ms,
`E min(X_i, X_j)` 7 ms. Not measured: summing over `i ≤ j` only (`K(K + 1)/2` pairs
instead of `K²`), fewer Gauss-Legendre pieces for narrow widths, `torch.compile` fusion.

## 5. Open questions

**Q1 — A or B.** A is the brief's model and the library's normal-mixture form: short,
cheaper (8 and 35 times the NLL here). It fails the measured regimes: Laplace 1e-3 at
raw scale 10 (as the normal mixture does today), log-normal unusable beyond scales of
about 2. B is accurate to 1e-6 on resolved inputs in every regime measured, at 22 and
102 times the NLL, with three pair forms and two switches for the log-normal.
Options: (a) B for both; (b) B for the log-normal, A for the Laplace (consistent with the
normal mixture); (c) A for both, documenting the limits. **Recommendation: (a)**; the
Laplace B is one formula without switches beyond `expm1`, and its error at raw scale 30
is 9e-7 against 3.4e-3.

**Q2 — The far-target form.** It fixes the logits gradient for targets far outside the
mixture (Laplace 3.6e-2 → 3.1e-5; log-normal 5e14 → 2.6e-5) and adds about 10 lines.
Options: keep it; drop it and document `eps·|y − loc|/spread` for the logits. **Keep**:
far targets are where the CRPS is chosen over the NLL (design 0011, appendix B), and for
the log-normal the loss is unbounded.

**Q3 — The same treatment for `IndependentMixtureNormal`.** Its 1.1e-3 and 1.7e-3 at raw
scale 10 and 30 (design 0011 A2) have the cause of section 1. Its `B_ij` would be
`2·max(0, min(loc) − y, y − max(loc))` plus `E|N(m, s²)| − |m| = 2s(φ(z) − |z|Φ(−|z|))`
terms. Not done here. **Recommendation**: a follow-up in the same design, measured as
here.

**Q4 — Thresholds.** `LN_NARROW = 1` (as the library), `LN_MIX_SWITCH = 0.5` (from a size
argument, not tuned), `QUAD_WIDTH = 2` with 5 (float64) or 3 (float32) pieces, the
far-target bounds `G` and `(|y| + |mean|)/8`. Options: keep; tune `LN_MIX_SWITCH` on a
grid of `(s_i, s_j, log M_i − log y)`. **Recommendation**: keep, and add that grid to the
tests.

**Q5 — Cost.** 102 times the NLL for the log-normal mixture. Options: accept (stability
before speed, design 0011); sum `i ≤ j` only; reduce the quadrature. **Recommendation**:
accept and measure `i ≤ j` on an idle machine before implementing.

**Q6 — A finding outside the scope.** `_bounds.integrate_around` over a half-width of
0.25 (one piece, the library's `NARROW = 0.5`) has a relative error up to 2.9e-9 at a
centre of −6 and 3.5e-10 at a half-width of 0.2 (`gl_accuracy.py`); the comment in
`_bounds.py` says "below 1e-12 for these integrands". The log-normal head uses it only
below `scale = 1e-3`, where it is exact enough; other callers were not checked.
**Recommendation**: check the callers that use the full `NARROW` width.

**Q7 — `torch.expm1`'s gradient.** It is `expm1(x) + 1`, which is 0 for `x < −37`
(float64) or `x < −17` (float32) instead of `e^x`. This draft avoids it (3.2.6). Library
code that differentiates `expm1` of large negative arguments was not searched.

## 6. What is not accurate

- **Inputs that float32 does not resolve**: a spread below `eps·|y|` (Laplace) or
  `eps·|log y|` (log-normal) of the location. The score, its gradients and `log_prob`
  lose their digits together (P: `loc ~ N(0, 9)` at spread 1e-4, 4.2e-3 against
  `log_prob` 1.5e-2; raw scales 10 and 30, 1.2 and 1.4 against 0.71 and 0.66).
- **Large exponents** (log-normal): scores of `e^{30}` and more keep `eps` times the
  exponent, 1.1e-5 to 1.3e-5; the wide-form float64 score 1e-12 against 50 digits (the
  library 1e-11).
- **Means beyond float32** (`loc + scale²/2 > 88`): the score is infinite there; such rows
  are left out of P and G (4960 and 13977 of 20000 at raw scales 10 and 30).
- **Logits gradient with one weight near 1 and a large score**: absolute error
  `eps · score` (G, 3.9 relative to the logits gradient at raw scale 10).
- **Log-normal gradients on wide components** in float32: 6.8e-5 (`loc`, `scale`) and
  4e-6 to 8e-6 (`y`), the float32 gradient of `log_ndtr`.
- **K = 1 to 1e-13** holds for the Laplace (4.4e-16); for the log-normal the difference
  to the library reaches 1.2e-12 (scale near 0.5) and 8.5e-12 (scales 2 to 11), where the
  library's own float64 error (9.1e-13, 9.5e-12 against 50 digits) is the larger one.

## References

- E. P. Grimit, T. Gneiting, V. J. Berrocal and N. A. Johnson. The continuous ranked
  probability score for circular variables and its application to mesoscale forecast
  ensemble verification. *Quarterly Journal of the Royal Meteorological Society*
  132(621C), 2925–2942, 2006. doi:10.1256/qj.05.235
- A. Jordan, F. Krüger and S. Lerch. Evaluating probabilistic forecasts with scoringRules.
  *Journal of Statistical Software* 90(12), 2019. doi:10.18637/jss.v090.i12
- S. Baran and S. Lerch. Log-normal distribution based ensemble model output statistics
  models for probabilistic wind-speed forecasting. *Quarterly Journal of the Royal
  Meteorological Society* 141(691), 2289–2299, 2015. doi:10.1002/qj.2521
