# 0027 — Entropy, expected excess and conditional value at risk

- **Status**: accepted; implemented for a first group of heads (2026-12-16); the tails of
  the Weibull and gamma heads, the entropies of the beta, Dirichlet and multivariate
  normal heads, the marginal tails of the multivariate heads, and the entropy and tails of
  the multivariate Student's t, learned-df Student's t and regression last layers, and
  those of the truncated, censored and skew Student's t heads, and the tails of the
  beta, Dirichlet and zero-one-inflated beta heads, added (2026-12-20)
- **Source**: the conditional value at risk of Rockafellar and Uryasev (2002); the
  differential entropies of the families are textbook forms, centred here
- **Amends**: `SPEC.md` §9 (the table of methods; new rules §9.15 to §9.17), §14.3, §14.5
  and §14.10 (serving), `AGENTS.md` ("Adding a layer", step 6)

A quantile says where a tail begins and not how far it reaches; risk management needs the
mean of the tail, and active learning or the comparison of predictions on targets without
a standard deviation needs a single measure of spread. This design adds three methods to
every head, in closed form where the family has one and `NotImplementedError` elsewhere,
and records which heads still owe a closed form, so that later changes complete them.

## Decisions

- **D1. Names and tails.** `upper_cvar(p, level)` and `lower_cvar(p, level)`, two methods
  rather than `cvar(p, level, tail=...)`: the tail is written wherever the value is used,
  and a forgotten argument cannot silently pick one. In both, `level` is the level of the
  quantile where the tail starts (`upper_cvar(p, 0.95)`, `lower_cvar(p, 0.05)` for the
  worst 5 % of a loss and of a gain). `expected_excess(p, threshold)` is
  `E[(Y − k)⁺]`; its mirror `E[(k − Y)⁺]` stays a private hook (`_expected_deficit`),
  since nothing asked for it.
- **D2. One flag per group.** `has_entropy`, and `has_cvar` for the three tail methods,
  which share their hooks. Without the flag each method raises `NotImplementedError` with
  the estimate from samples, as `crps` does (design 0010).
- **D3. Definition at atoms.** `upper_cvar = (1/(1 − α)) ∫_α^1 Q(u) du`, computed as
  `Q(α) + E[(Y − Q(α))⁺]/(1 − α)`; this holds for counts and labels, where
  `E[Y | Y ≥ Q(α)]` would weigh the atom at the quantile wrongly. The default
  `_tail_means` is this formula at `_quantiles`, so a head that has a closed-form excess,
  its mirror and its quantiles has both tails. The mean is
  `α·lower_cvar + (1 − α)·upper_cvar`, the identity the contract test checks.
- **D4. Each tail directly.** A tail is never computed as the mean minus the other tail:
  in float32 that leaves no correct digit of `lower_cvar(p, 1e-4)`. Each head implements
  the excess and, through `_tail_means` or `_expected_deficit`, the lower tail itself.
- **D5. Location-scale constants in Python.** For `loc + scale·Z`, both tails are
  `loc + scale·c(α)` with `c` the tail mean of the standard distribution. `c` is computed
  once in Python from the closed form (normal: `φ(z)/(1 − α)`; Laplace: `z + 1` beyond the
  median; logistic: `z − log(α)/(1 − α)`; Gumbel: `Ein` and `E₁` at `−log α`; Student's t:
  `(ν + z²)/(ν − 1)·f(z)/(1 − α)`), so the served graph is a multiply and an add per level,
  as for a quantile, and as accurate. The Laplace constant takes its quantile from the
  smaller tail, `log(2α)`, since the head's quantile formula `−log(1 − 2|α − ½|)` loses
  2e-12 of it at `α = 1e-6`.
- **D6. Entropy is a summary.** It takes only `p`, so it is served like `mean`: a head
  with `has_entropy` lists `"entropy"` in `supported_summaries()`, and only then. Every
  override appends `_entropy_summary()`; heads that copy the summaries of a member, a
  component or a marginal (mixtures, copulas, `EnsembleAverageDistribution`) drop theirs,
  since the entropy of a mixture or of a joint law is not that of its parts. The sparse
  GP classifier, which already served the entropy of its mean-field probabilities, the
  distribution of its `log_prob`, gets the flag.
- **D7. Served, so ONNX-safe.** The entropy of the gamma head needs `ψ(k)`, which ONNX
  lacks: `_math.digamma` (shifts to 10, then the asymptotic series) and
  `_math.stirling_rem_derivative_safe` (in float32 the derivative of the five shifts of
  `stirling_rem`, terms of one sign) replace `torch.digamma`. Both are rows of the
  "Special functions" table of `CATALOG.md`, measured in `tests/test_accuracy_claims.py`.
  `export_onnx(upper_cvar=..., lower_cvar=...)` serves the tails at levels the caller
  chooses, named as quantiles (`upper_cvar95`, `lower_cvar2_5`) with their exact levels
  in the metadata. `expected_excess` takes a tensor threshold and is not served.
- **D8. Scope of the first group.** Every head whose forms need only the functions the
  library has: entropy for 13 heads, the tail methods for 8 (`SPEC.md` §9.15, §9.16). The
  others are listed in §9.17 in three groups: a closed form not written yet, no closed form,
  and no meaning (labels without order, directions, matrices). `AGENTS.md` ("Adding a
  layer", step 6) makes a new head implement them or join the lists, and
  `tests/layers/heads/test_risk.py` checks that the tables of §9.15 and §9.16 name exactly
  the heads with the flags and that §9.17 names every other head.

## Numerics

The standard of design 0011, D3: every term of the size of the result.

- **Normal excess.** `φ(z) − z Q(z)` cancels as `1/z²` in the upper tail. With the Mills
  ratio `M` and `T₁ = 1/M − z` (the helper of the truncated normal head, a continued
  fraction from 3 or 4 and a Chebyshev series or `erfcx` below), `1 − zM = T₁M`, so
  `φ(z) − zQ(z) = φ(z)·T₁/(z + T₁)`, a product. Measured against mpmath on `z ∈ [−12, 12]`:
  5e-15 (float64), 2.8e-6 (float32).
- **Log-normal excess.** `M_Y Φ(s − w) − k Φ(−w)`, `w = (log k − loc)/s`, `M_Y` the mean.
  Since `M_Y φ(w − s) = k φ(w)`, for `w ≥ s` it is
  `k φ(w) (M(w − s) − M(w))`, and `M(w − s) − M(w)` is `(s + T₁(w) − T₁(w − s))` over the
  product of the inverse Mills ratios. That difference is the integral of
  `inv(x)·T₁(x) = 1 + T₁′(x) > 0` over `[w − s, w]`, taken by 5-point Gauss–Legendre below
  `s = ½`, where two close values of `T₁` would cancel (7e-4 at `s = 1e-4` before). For
  `w ≤ 0` the excess is `(M_Y − k) + E[(k − Y)⁺]` with the deficit in the same form and
  `M_Y − k = M_Y (1 − e^{−x})`, `x = s(s/2 − w)`, which never overflows. Between, below
  `s = 1`, `k (expm1(x) Φ(s − w) + Φ(s − w) − Φ(−w))` with the normal mass by quadrature
  for a narrow distribution; from `s = 1` the plain difference, whose second term is at
  most 0.53 of the first there (the ratio `M(w)/M(w − s)`), where the centred form above
  cancels (3e-2 at `s = 5`). Measured over `w ∈ [−9, 9]` and the band, for `s` from 1e-4
  to 20: 4e-13 (float64), 1.1e-5 (float32). Both tails are one form on `[lo, lo + s]`
  (`lo = w − s` above, `−w` below), so the Mills ratios and the integral are evaluated
  once, and the mass of the band is `1 − Φ(−w) − Φ(w − s)`, the form `_bounds.mass` takes
  there: 36 ms instead of 72 ms for 65 536 elements and their gradient, about 30 times the
  likelihood. The quadrature and the forms that are not selected are still evaluated, as
  `torch.where` requires (`SPEC.md` §8.6).
- **Log-normal tails.** `exp(loc + s²/2 + log Φ(s − z_α) − log(1 − α))` and its mirror,
  in log space with `log_ndtr_safe`, so a tail of mass 1e-6 at `loc = −30` keeps its
  relative accuracy in float32.
- **Student's t excess.** `(ν + a²)/(ν − 1)·f(a) − a P(T > a)`: the two terms cancel by a
  factor of at most `ν` far in the tail. The first is `c ν/(ν − 1)·(1 + a²/ν)^(−(ν − 1)/2)`,
  so that no `a²` multiplies an underflowed density (nan in float32 from `a = 2e19`), and
  below `a = 1e-3` the tail is its series `½ − c a (1 − (ν + 1) a²/(6ν))`, as in the CRPS:
  the incomplete beta function has no finite gradient at 0, where a threshold equal to
  `loc` sits. Measured in float32: 4.9e-7 at `ν = 1.5`, 3.1e-6 at `ν = 4`, 9.1e-5 at
  `ν = 30`, 5.9e-4 at `ν = 1000`, below `3e-6·ν`. `P(T > a)` comes from
  `student_t.standard_tail`, which now takes the Chebyshev form of design 0023 (D2) wherever
  it has coefficients, as `standard_log_tail` already did: 4.5 ms instead of 241 ms for
  65 536 elements and their gradient (about 4 times the likelihood), the same accuracy,
  and finite gradients beyond `a = 1e20` in float32. Its other callers gain the same: the
  CRPS of the Student's t head (10 ms to 0.65 ms for 4000 elements with the gradient)
  and the cdf of the skew Student's t head above `loc` (9.6 ms to 0.41 ms), whose
  docstring already described the Chebyshev form. The CRPS of the skew Student's t head
  took `standard_log_tail` before, and is unchanged. Not centred
  further in this design; the tails served by `upper_cvar` and `lower_cvar` come from
  Python constants and are exact.
- **Student's t entropy constant.** `H(ν) = (ν + 1)/2·(ψ((ν + 1)/2) − ψ(ν/2)) +
  log(√ν B(ν/2, ½))`: the difference of digammas as upward shifts of positive terms
  `½/((x + j)(x + j + ½))` and the difference of the asymptotic series from 10; the beta
  term from `lgamma` below `ν = 40` and from Stirling's formula above,
  `log √(2π) + x (u − log1p u) + rem(x) − rem(x + ½)`, `x = ν/2`, `u = 1/(2x)`. Error
  against mpmath at most 5e-15 for `ν` from 0.05 to 1e10 (it was 3e-13 at `ν = 20` with
  the switch there, where the four-term series of `rem` is short).
- **Gamma entropy.** `k + log θ + log Γ(k) + (1 − k)ψ(k)` subtracts terms of size
  `k log k`. With Stirling's formula for both, it is
  `log θ + ½(1 + log 2πk) + rem(k) − 1/(2k) + (1 − k) rem′(k)`, every term of the size of
  the result. Measured against mpmath for `k` from 1e-6 to 1e8: 1.8e-7 of `max(1, |h|)` in
  float32 (2e-6 near `k = 10` with `ψ(k) − log k` taken directly, before the shift form
  of D7), 1e-12 in float64.

- **Beta and Dirichlet entropy** (2026-12-20).
  `log B(α) + (α₀ − K)ψ(α₀) − Σ(αᵢ − 1)ψ(αᵢ)` subtracts terms of size `α log α`, as the
  gamma entropy does; `torch.distributions.Beta` in float32 is off by 5.7e-4 nats at
  `Beta(1e3, 2e3)`, 1.2 at `Beta(1e6, 2e6)` and returns 0 for −9.3 at `Beta(1e8, 3e8)`.
  Stirling's formula for every `lgamma` and `ψ` cancels them by hand and leaves
  `½Σ log αᵢ + (½ − K) log α₀ + (K − 1)(½ + log √2π) + K/(2α₀) − Σ 1/(2αᵢ)` plus the
  remainders `Σ rem(αᵢ) − rem(α₀) + (α₀ − K) rem′(α₀) − Σ(αᵢ − 1) rem′(αᵢ)`; the terms
  in `1/α` grow as a shape value goes to 0, but with the sign of the result, which goes to
  −∞ there. One function serves both heads, the beta head with `α₀ = φ`. Against mpmath,
  for shape values from 1e-6 to 1e9 and `K` from 2 to 10: 3.6e-7 of `max(1, |h|)` in
  float32, 6.6e-13 in float64.
- **Low-rank normal entropy** (2026-12-20). `½ log det Σ = Σ log dᵢ + ½ log det C` with
  `C = I + W̃′W̃`, `W̃ = D⁻¹W`. `log_prob` takes the factor of `C` from `torch.linalg.qr`
  of `[I; W̃]`, which ONNX lacks; the served entropy takes the diagonal of that factor
  from classical Gram–Schmidt with one reorthogonalisation, unrolled over the rank, which
  never forms `C`. With `d` at 1e-6 of `W` and two nearly parallel columns of `W`
  (`E = 6`, `R = 3`), against an mpmath determinant: 4.9e-6 of `max(1, |h|)` in float32,
  1.1e-14 in float64, where `torch.distributions.LowRankMultivariateNormal` fails in
  float32 from `d` at 1e-3 (its Cholesky factor of `C`, which squares the condition
  number) and loses to 7e-10 in float64.
- **Marginal and predictive tails** (2026-12-20). The multivariate normal and Student's
  t heads take the tails of each element's marginal, and the regression last layers those
  of their predictive normal or Student's t, from the constants of the univariate head
  (`_MarginalRisk`): `loc + σ·c`, with `σ` the norm of a row of the scale factor or the
  predictive scale. Their accuracy is that of the univariate heads.
- **Multivariate Student's t entropy** (2026-12-20). `log det` of the scale factor plus
  `H_E(ν)`, a constant in Python: `(ν + E)/2·(ψ((ν + E)/2) − ψ(ν/2))` as `E/2` positive
  steps `1/(x + j)` (with the half step of the univariate constant for odd `E`), and
  `E/2·log(νπ) + log Γ(ν/2) − log Γ((ν + E)/2)`, which subtracts terms of size
  `E log ν`, from Stirling's formula from `ν = 40`:
  `E/2·(log 2π + 1) − (x + E/2 − ½) log1p(E/(2x)) + rem(x) − rem(x + E/2)`. Against
  mpmath for `ν` from 0.3 to 1e7 and `E` from 1 to 31: 1.7e-15 of `max(1, |h|)`.
- **Learned-df Student's t entropy** (2026-12-20). `ν` is a tensor, so `H(ν)` is computed
  in torch from ONNX-safe functions (`log_norm` of the density uses `torch.lgamma`, which
  ONNX lacks): `log √2π + x·φ((x + ½)/x) + rem(x) − rem(x + ½)` and
  `(x + ½)(log1p(1/(2x)) + 1/(2x) − 1/(2x + 1) + rem′(x + ½) − rem′(x))`, `x = ν/2`.
  Against mpmath over `(2, 1000)`: 1.4e-7 in float32, 4.3e-13 in float64.
- **Truncated normal** (2026-12-20). The entropy
  `log(σ√(2πe) Z) + (αφ(α) − βφ(β))/(2Z)` adds `log Z ≈ −α²/2` to `αφ(α)/(2Z) ≈ α²/2`
  when the interval lies above the median: at `α ≈ 8` float32 lost 4e-5 nats. In
  `s = z − a` from the bound `a` nearest the median, with `h(s) = e^{−s(a + s/2)}` the
  density over `φ(a)`, `d = ∫h/M(a)` and `m = ∫s h/M(a)`, `log Z = log φ(a) + log(M(a)d)`
  and the entropy is `½ + (a·m − w h(w)/M(a))/(2d) + log d − log(1/M(a))`: the `a²` terms
  are gone. `d` and `m` are the pieces of the CRPS (`1 − r` and `T₁(a) − r(w + T₁(b))`,
  Gauss–Legendre on short pieces). The excess is `∫_c^β (z − c)φ/Z` in the same pieces,
  with the piece's share of `Q` in place of `Z`. Two more sources of error showed against
  mpmath: `α` and `β` are rounded to a sizeable share of a narrow interval far from `loc`
  (20 ± 0.001 in float32), and so is the distance of a threshold to a bound; both are
  taken from original units (`(high − low)/σ`, `(k − low)/σ`), and narrow intervals are
  integrated in `s = t − α`. Float32 against mpmath, over ten intervals from `1e-4·σ` wide
  to 30σ in a tail: entropy within 5e-7 of `max(1, |h|)`, excess within 5e-5 of its value
  (the bounds of `test_risk.py`).
- **Censored normal** (2026-12-20). The excess is `σ∫_c^β Q(t)dt` plus `low − k` below
  `low`; above the median `Q(c)·(U + L·Q(β)/Q(c))`, `U` the truncated normal's piece, two
  positive terms; below it `L − ∫Φ`, at least `L/2`. The entropy does not exist (atoms).
- **Skew Student's t** (2026-12-20). Each half is a Student's t half stretched by `γ` or
  `1/γ`, so `H = log σ + log((1 + γ²)/(2γ)) + H(ν)`. The excess above `loc` is
  `cγ²e(z/γ)`; below it, writing it as `mean − k + deficit` would lose `log₁₀ γ⁴` digits
  for `γ` far from 1, so it is `c(γ²M₁/2 + w/2 + A(w)/γ²)` with
  `A(w) = w P(0 < T < w) − (M₁/2)(1 − (1 + w²/ν)^{−(ν−1)/2})`, whose two terms are
  `w²f(0)` and `w²f(0)/2` near 0: they cancel by half, and `P(0 < T < w)` comes from
  `½ − P(T > w)`. That was enough at moderate `γ`, but `A(w)/γ²` dominates the excess
  for `γ` of 1e-3 (raw outputs of 40 in the export test), where the ONNX graph was off
  by 6e-4. Below `w = ½`, `A` comes from its power series `f(0)w²Σ bₙw²ⁿ/((2n + 1)(2n + 2))`,
  `(1 + v²/ν)^{−(ν+1)/2} = Σ bₙv²ⁿ`, whose term ratios are at most `w² ≤ ¼` for `ν ≥ 1`
  (30 terms). Accuracy is that of the Student's t excess, 3e-6·ν in float32, for `γ`
  from 1e-3 to 1e3 (`test_risk.py`).
- **Beta tails** (2026-12-20). `E[(X − k)⁺] = (μ − k)S + g/φ` with `g` the centred
  prefactor (`log_beta_prefactor`): positive terms below the mean, a difference above it,
  replaced next to 1 by the positive series of the CRPS. That series converges while its
  term ratio, which moves monotonically from `(1 − k)φ/(b + 1)` to `1 − k`, stays below
  1; the CRPS stops at ratios of ½, the excess goes to ¾ (80 and 150 terms), since the
  difference lost 2e-4 of an upper tail mean in the ONNX graph at `a = 0.14, b = 4.3`,
  `1 − k = 0.62`. The upper tail mean is
  Rockafellar–Uryasev at the quantile, a sum. The lower one subtracts: with `a = 0.006`
  the 5 % quantile is 3e-216 and its tail mean 2e-218, so where the quantile `y ≤ ½` it
  is `μ I_y(a + 1, b)/α − y·expm1(log I_y(a, b) − log α)`, algebraically the same value
  (`μ I_y(a + 1, b) = μ I_y(a, b) − g/φ`), from the series of the incomplete beta function
  without its symmetry. Above ½ that form loses to the symmetry (`I = 1 − v`, against
  the cdf's own error, which Rockafellar–Uryasev cancels because the quantile solved
  that very cdf), so the subtraction stays there. In float32 the excess at a threshold
  far beyond the mean of a concentrated beta inherits the incomplete beta function's
  error amplified by the cancellation: 1.3e-3 at `φ = 500`, level 0.99. Making
  `_math.betainc` choose its symmetry by the mean rather than by ½ would remove that
  floor; it is shared by the Student's t, binomial and negative binomial heads, so it is left
  for a change of its own. The Dirichlet head serves the tails of each beta marginal, the
  zero-one-inflated head adds the distances of its atoms.
- **Histogram, spline quantile and ordinal heads** (2026-12-20). Their pieces are
  uniform, so the excess of a piece is `w((o − r)⁺ + g(1 − t)²/2)`, non-negative terms in
  bin or knot units; the spline's exponential tails add `b s_r e^{−x}` above and
  `a s_l E(x)` below, `E(x) = e^{−x} − 1 + x` from its series below ½. The histogram and
  spline entropies are sums over the pieces. The ordinal head gets its entropy but no
  tails: its classes have no metric, and it serves no mean. §9.17 names it with the
  heads where CVaR has no meaning (decided 2026-12-20).
- **Poisson tails** (2026-12-20). The cdf is the gamma function of the dual,
  `P(Y ≥ n + 1) = P(n + 1, λ)`, and so is the excess: with `n = ⌊k⌋`,
  `E[(Y − n)⁺] = E[(λ − G)⁺] + P(Y ≥ n + 1)` for `G ~ Gamma(n + 1, 1)`, linear between
  counts. `E[(λ − G)⁺]`, the gamma deficit, is `Σ_{i≥1} i·sᵢ` below the mean of `G` (its
  terms decay at least as fast as `λ/(n + 1 + i)`), within 80 terms in float32 and 150
  in float64; elsewhere `(λ − a)P + λf`, two positive terms at or above the mean of `G`,
  and within a few standard deviations below it a difference whose terms are about `z²`
  times the result. Against mpmath for rates from 1e-3 to 1e3, thresholds from 8
  standard deviations below to 15 above: 6.4e-11 in float64, below 1e-4 in float32; at
  a rate of 1e5, 4 standard deviations above, 1.3e-3 in float32, the cdf's error times
  `z²`. The deficit is the gamma head's excess of `Gamma(m, 1)` plus `(k − m)·P(Y ≤ m)`.
- **Discrete Laplace** (2026-12-20). Above `−1` the excess is one geometric tail.
  Below, the outcomes between `k` and 0 add `B = Σ_{m=1}^{M}(d − m)p₋ᵐ`, whose plain
  closed form is a difference of terms of size `s₋²` when `d ≪ s₋`; written as
  `−Mf − (M + 1)δ(f + s₋) + (1 + s₋)(f + s₋)E(x)`, with `δ` and `E` from their series, it
  is not: the terms of size `s₋²` cancel by hand. Below 32 terms the sum is direct.
  Against mpmath for rates from 1e-3 to 1e4 on both sides and thresholds from −3e4 to
  3e4: 7.1e-15 in float64, 3.6e-6 in float32.
- **Mixtures, hurdles and delegation** (2026-12-20). A mixture's excess is the weighted
  sum of its components' closed forms; its tails apply Rockafellar–Uryasev at the bisected
  quantile, whose error `δ` moves them by about `f δ²/(1 − α)`. The log-normal head gains
  `_expected_deficit` from the pieces of its excess (`k Φ(w) − M Φ(w − s)`; below the
  median the product that the excess adds to `M − k`): against mpmath for scales from
  0.05 to 5, 3.4e-12 in float64 and below 1e-4 in float32. At a scale of 1e-4 the
  rounding of `log k` in float32, `ε/s`, bounds any form to about 7e-4. The gamma head
  gains it from `gamma_deficit`: 2.4e-11 in float64 for shapes from 1e-3 to 1e3, 7.5e-4
  in float32 at a shape of 1e5 eight standard deviations below the mean. The hurdle and
  zero-inflated Poisson heads add the gate's atom, `π(−k)⁺`, to the base's excess; the
  zero-inflated negative binomial waits for its base. The right-censored heads serve the
  entropy and tails of their latent time; the copulas those of their marginal head, and
  set `has_cvar` per instance to the marginal's.
- **Directional, matrix and classification entropies** (2026-12-20). The von Mises
  entropy is `log 2π + (log I₀(κ) − κ) + κ(1 − A)`, from `log_bessel_iv_scaled` and
  `_math.expm1` of `log A`: `torch.special.i0e` has no ONNX function, and ONNX writes
  `torch.expm1` as `exp − 1`, which loses `κ(1 − A)` at large `κ`; for the same reason the
  spherical heads' `KL(p ‖ uniform)` now uses `_math.expm1` and `_math.log1p`, and the
  power spherical entropy the ONNX-safe digamma gap. Tested against scipy's `i0e` and
  `i1e` for `κ` from 1e-4 to 1e6. The spherical heads already serve
  `KL(p ‖ uniform) = log|S^{E−1}| − H`, so the entropy is that difference. The Wishart
  entropy is `(p + 1)Σ log diag L` plus a constant of `ν` and `p` computed in Python, and
  the inverse Wishart's follows from `H(X⁻¹) = H(X) − (p + 1)E[log|X|]`; both against
  torch and that identity to 1e-10. The variational classification heads give the entropy
  of the predictive probabilities that `log_prob` uses.
- **Logistic excess** (2026-12-20). `F.softplus` returns its argument from 20 on, which
  dropped `e^{−20}` scales from the excess far below the location and broke
  `E − D = mean − k` by 2e-9 in a mixture; `relu(−z) + log1p(e^{−|z|})` is exact.
- **Weibull tails** (2026-12-20). With `a = 1/c`, `u = (k/λ)^c`, the excess is the
  integral of `exp(−(x/λ)^c)` above `k`, which the substitution `w = (x/λ)^c` turns into
  `λ Γ(1 + a) Q(a, u)`: one positive term, no subtraction in either tail. Below
  `log u = −60`, where `u` underflows float32 from −87, `log Q = log1mexp(a log u −
  log Γ(1 + a))`, exact to rounding there, so that the slope `−P(Y > k)` survives. The tail
  means at level `α` are the integrals of `y f(y)`, `λ Γ(1 + a) Q(1 + a, u_α)/(1 − α)` and
  `λ Γ(1 + a) P(1 + a, u_α)/α` with `u_α = −log(1 − α)` in Python, formed in log space.
  `log Γ(1 + a)` takes the zeta series below `a = ½` and `_math.lgamma` above, since ONNX
  has no `lgamma`. Against mpmath, for concentrations from 0.05 to 1e6, thresholds at
  `u` from 1e-6 to 200 and levels from 1e-6 to `1 − 1e-6`: excess 8.2e-13 and tails 1.5e-12
  in float64, 1.1e-5 and 1.1e-5 in float32 (the float32 tails reach that at
  `concentration = 0.05`, from `log Γ(21)` = 42 in the exponent).
- **Gamma excess** (2026-12-20). With `x = k/θ` and `f` the standard density,
  `E/θ = a Q(a + 1, x) − x Q(a, x) = x f(x) + (a − x) Q(a, x)`: two positive terms at or
  below the mean. Above it they cancel, by a factor near `x/a` far in the tail. Legendre's
  continued fraction `Γ(a, x) = x^a e^{−x}/D₀`, `D_i = x + 2i + 1 − a − (i + 1)(i + 1 − a)/
  D_{i+1}`, gives `Γ(a + 1, x) − xΓ(a, x) = Γ(a, x)(1 − δ)` with `δ = (1 − a)/D₁`, a factor
  near 1, so beyond the split the excess is `θ Q(a, x)(1 − δ)`, with `D₁` evaluated from the
  bottom in the steps of `log_gammainc_pair` (16 in float32, 48 in float64). Below
  `a = 300` the split is that of `log_gammainc_pair`, `a + √a + 1`, where the band form
  cancels by a factor of about 3. From `a = 300` the fraction behaves like the Mills ratio
  of the normal at `z = (x − a)/√a` and needs `z` beyond about 2 to converge in its steps:
  at the split `a + √a + 1`, float64 lost 1e-6 at `a = 1e5`, at `a + 2√a + 1` still 1e-10
  at `a = 1e7`, and at `a + 2.5√a + 1` 1.8e-13, so 2.5 there. Against mpmath, for `a` from
  1e-3 to 1e7 and `x` from `a − 30√a` to `a + 1000√a`: 2.6e-12 in float64; in float32
  2.3e-5 below `a = 300` and 1.6e-4 at `a = 1e5`, where `log Q` from Temme's expansion
  carries 3e-5 of `|log Q|`.
- **Gamma tails** (2026-12-20). The plain Rockafellar–Uryasev form `q + E(q)/(1 − α)` at
  the root-found quantile inherits its error to second order only, but the gamma
  quantiles meet `|F(Q(q)) − q| ≤ 1e-4`, an absolute bound: in float32 at `a = 299` the
  quantile at `1 − 1e-6` was 445 instead of 388.5, a tail mass 7e-8 instead of 1e-6, and
  the tail mean 13 % off. So the quantile first takes two Newton steps in `log x` on the
  log of the smaller tail mass (`log Q` above level ½, `log P` below, whose logs keep
  their digits; one step left 1.7 %), each step at most 8 standard deviations of `log X`,
  `8/√a`, or 1. Below `a = 300` the tail mean is then `θ a Q(a + 1, x)/(1 − α)` plus the
  correction `−θ x (Q(a, x)/(1 − α) − 1)`, which vanishes at the exact quantile; the
  correction is written from the smaller tail on either side (`P − α = (1 − α) − Q`), since
  `P` near 1 has only an absolute accuracy (7.7e-4 at `a = 1e-3`, level 0.999, before).
  From `a = 300`, where float32 rounds `a + 1` to `a` from 1.7e7 and loses the shift of the
  tail, of relative size `1/√a`, the plain form, with the deficit
  `θ(x f(x) + (x − a) P(a, x))`, whose terms cancel by about `z²` at `z` standard
  deviations below the mean. Against mpmath, for `a` from 1e-3 to 1e7 and levels from
  1e-6 to `1 − 1e-6`: 2.7e-14 in float64, 7.5e-5 in float32. In float32 beyond
  `a ≈ 1e12` one ulp of the mean is a sizeable part of the spread `√a θ`, and the tail
  means, like the other methods, no longer resolve the distribution; the contract test
  excludes those elements (`float32_valid`).
- **Cost** (Apple M2, torch 2.15.0, 65 536 elements, forward and backward, against the
  likelihood): Weibull, the excess 68 times, each tail about 60 times (the NLL is 1.7 ms);
  gamma, the excess 9 times, each tail about 63 times (the NLL is 12.5 ms). The tails
  evaluate the quantile, two Newton steps and both forms, each with `log_gammainc_pair`.
  ONNX nodes of an export with `summaries=("mean",)` and `quantiles=(0.95,)`: Weibull
  123, with `upper_cvar=(0.95,)` 1517, with `lower_cvar=(0.05,)` too 2226; gamma 2314,
  7707 and 14 096 (2266, 7658 and 13 998 before the incomplete functions guarded their
  ends against nan gradients).

- **Finite gradients below the smallest normal float** (2026-12-21). A quantile of a beta
  or gamma head can underflow below the smallest normal float (shapes near 0, levels near
  0), and a term of the incomplete beta or gamma series can too; `1/x`, the derivative of
  `log x`, then overflows and `inf·0` made the gradients nan: the beta quantile in 9 to 29 %
  of a grid of proportions 1e-3 to 0.999 and concentrations 0.05 to 1000, in float32 and
  float64, and the gamma quantile in float32 up to a concentration of 0.05.
  `_math.no_grad_below_normal` drops the gradient of such a value, which is at most the
  smallest normal float relative to the first term; `x = 0` and `x = 1` take stand-ins
  selected at the end; the series is capped through its exponent, not its result; and
  `implicit_gradient` treats a slope below the smallest normal float as 0. Values are
  unchanged. Splitting `log(x r)` into `log x + log r` instead lost float32 accuracy
  (rounding of terms of size 5 over 256 terms), and taking the split only for small `x`
  cost 50 % more without gradients. The guard is skipped without gradients, except in the
  forward-mode slope of `implicit_gradient`. Cost against the code before (Apple M2,
  torch 2.15.0, 65 536 elements): without gradients `betainc`, `gammainc` and the beta
  quantile within 1.5 %; forward and backward, the CRPS 2.4 % (beta) and 5.8 % (gamma)
  longer, `lower_cvar` 5.9 % and 3.4 %, the beta quantile 3.8 %; the NLL unchanged.
  ONNX nodes with one quantile and one upper tail: beta 6082 to 6202, gamma 7658 to 7707.

## Tests

- `tests/layers/heads/test_contract.py`: for every head, `"entropy"` in the summaries if
  and only if `has_entropy`; `NotImplementedError` without the flags; the entropy against
  `torch.distributions` where it has one and against `−E[log p(Y)]` from 20 000 samples
  (six standard errors); the excess against the integral of the survival function of the
  scipy reference at three quantiles (`rtol = 1e-6`); both tails against
  Rockafellar–Uryasev and the mean identity; float32 against float64 on the same
  distribution parameters; the ONNX and `.pt2` round trips serve `upper_cvar` and
  `lower_cvar` for every head with them. The Monte Carlo check skips the elements that a
  case marks with `mc_valid`: a beta head with a small `β` puts mass within `2⁻⁵²` of 1,
  where float64 rounds the draws and `log_prob` misses the peak of the density.
- `tests/layers/heads/test_risk.py`: the measurements above against mpmath, the tail
  constants against the integral of the quantile function, the serving names and levels,
  the error messages, and the lists of `SPEC.md` against the flags.

## Not done here

The closed forms listed in `SPEC.md` §9.17: the entropies of the binomial and
beta-binomial heads; the tails of the binomial, beta-binomial and negative binomial
heads (positive forms of the incomplete beta function, with `total_count` varying by
element), of the zero-inflated negative binomial head (its base's) and of the average of
an ensemble (a weighted sum of excesses, the quantile by bisection). A gallery example that
compares the tail means of two heads with equal quantiles is left for the user guide.
