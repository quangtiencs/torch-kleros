# Draft 0026 — the CRPS of `IndependentBinomial` and `IndependentBetaBinomial`

Prototype: `proto.py` in this folder (`python proto.py` runs everything, about two
minutes; `python proto.py R P G bound B C` selects parts). Outputs copied below are in
`results_accuracy.txt`, `results_cost.txt` and `results_sweep_params.txt`
(`sweep_params.py`). Nothing in the repository was changed.

## The score for integer support

For a distribution on the integers the integral definition is a finite sum. For an
integer target `m`, `CRPS(m) = Σ_k (F(k) − 1{m ≤ k})²`, the ranked probability score
[1, 2]. For a real target `y = m + t`, `0 ≤ t < 1`, `F` is constant on `[m, m + 1)`, so the
integral over that interval splits at `y`:

    CRPS(y) = Σ_{k<m} F(k)² + t·F(m)² + (1 − t)·S(m)² + Σ_{k>m} S(k)²
            = (1 − t)·CRPS(m) + t·CRPS(m + 1),          S = 1 − F,

the linear interpolation between the integers. Two identities are used below:
`CRPS(m + 1) − CRPS(m) = F(m)² − S(m)² = 2F(m) − 1`, so the derivative in `y` between
integers is `2F(⌊y⌋) − 1`; and below 0 or above `n`, where `F` is 0 or 1, the score is the
score at the bound plus the distance to it, exactly.

## 1. `IndependentBinomial`

Distribution parameters (head file): `logits` (`p = sigmoid(logits)`, computed as
`exp(−softplus(−logits))`) and `total_count = n`, known, per row or from the
constructor, with no bound known at construction.

### 1.1 Published forms

- The RPS as the sum above [1, 2], and the kernel form `E|X − y| − ½E|X − X'|` [3].
- The sum form over the support, `2 Σ_{x=0}^{n} f(x)(1{y < x} − F(x) + f(x)/2)(x − y)`.
  This is, as I recall it, the formula that the R package scoringRules documents for
  `crps_binom` [4]; I quote it from memory and do not claim it is printed in [4]. It
  was checked here numerically: in float64 it equals the mpmath reference to 1.5e-13
  relative to `max(score, 1e-3 sd)` (table R). It costs `n + 1` terms per element and
  needs a dense table up to the largest `n`.
- No closed form of `E|X − X'|` for the binomial was found in the literature I know. One
  follows from the integral below:
  `E|X − X'| = (n a / 2)·₂F₁(1 − n, ½; 2; a)`, `a = 4pq` (derived here; checked at
  `n = 1`, where it gives `2pq`). The terminating series alternates and cancels for
  large `na`; it is not used.

### 1.2 Derivation of the centred form

1. **Parseval.** For an integer `m`, `g(k) = F(k) − 1{k ≥ m}` is zero outside
   `[min(m, 0), max(m, n) − 1]`. Its Fourier series `Ĝ(θ) = Σ_k g(k) e^{ikθ}` satisfies
   `(1 − e^{iθ}) Ĝ(θ) = Σ_k (g(k) − g(k − 1)) e^{ikθ} = φ(θ) − e^{imθ}`, since
   `g(k) − g(k − 1) = P(X = k) − 1{k = m}`; `φ` is the characteristic function. With
   `|1 − e^{iθ}|² = 4 sin²(θ/2)` and Parseval's identity,

       CRPS(m) = Σ_k g(k)² = (1/π) ∫₀^π |φ(θ) − e^{imθ}|² / (4 sin²(θ/2)) dθ.

   This is the lattice form of the energy-distance identity
   `E|X − y| − ½E|X − X'| = (1/π) ∫ |φ(t) − e^{ity}|²/t² dt` for real variables [5]; the
   integrand is the squared modulus of a trigonometric polynomial, so it is non-negative.

2. **Polar form.** `φ(θ) = (q + p e^{iθ})ⁿ = ρ e^{iα}` with
   `ρ² = (1 − 4pq sin²(θ/2))ⁿ` and `α = n·arg(q + p e^{iθ})`. Then
   `|φ − e^{imθ}|² = ρ² + 1 − 2ρ cos(α − mθ) = (1 − ρ)² + 4ρ sin²(ψ/2)`,
   `ψ = α − mθ`: two non-negative terms. Nothing cancels if each is computed to
   relative accuracy:
   - `1 − ρ = −expm1((n/2)·log1p(−a sin²(θ/2)))`, `a = 4pq = 4 exp(log p + log q)`.
   - `ψ`: `arg(q + p e^{iθ}) = pθ + β(θ)` with
     `β = arg(e^{−ipθ}(q + p e^{iθ})) = atan2(p sin(qθ) − q sin(pθ), q cos(pθ) + p cos(qθ))`.
     The imaginary part cancels at first order (both terms are `pqθ`); written as
     `p·s(qθ) − q·s(pθ)` with `s(x) = sin x − x` (its series below `|x| = 1`) it keeps
     relative accuracy, `≈ −pq(q − p)θ³/6`. So `ψ = (np − m)θ + nβ(θ)`, and
     `np − m = (n − m)p − mq`, which is exact at both ends of the support, where `p` or
     `q` is tiny (with `np − m` formed directly, `q = 2.8e-11` and `m = n` lost 2.7e-6
     in float64).

3. **A real target** interpolates: the integrand is `(1 − t)·N_m + t·N_{m+1}`,
   `N_m = (1 − ρ)² + 4ρ sin²(ψ_m/2)`, `ψ_{m+1} = ψ_m − θ`: one more sine per node.

4. **Distant targets.** The phase `ψ` turns `|m − np|` times over the bulk; a fixed rule
   cannot follow it for a target 1000 spreads away. From `CRPS(k + 1) − CRPS(k) = 2F(k) − 1`,
   for `m` above an edge `m_hi`:
   `CRPS(m) = CRPS(m_hi) + (m − m_hi) − 2 Σ_{k=m_hi}^{m−1} S(k)`. The last sum is
   dropped. With `m_hi = ⌊np + h⌋` and Bernstein's inequality for a sum of independent
   variables bounded by 1 [6], `P(X − np ≥ s) ≤ exp(−s²/(2(npq + s/3)))`, the dropped
   sum is at most `2 Σ_{i≥0} exp(−g(h + i))`, `g(s) = s²/(2(npq + s/3))`; choosing
   `g(h) = L`, i.e. `h = L/3 + √(L²/9 + 2L·npq)`, makes it negligible. The lower edge
   is the mirror image (the bound is two-sided). So `y` is clamped into
   `[np − h, np + h] ∩ [0, n]` and the distance moved is added. Below 0 and above `n`
   this is exact. Measured (B4): with `L = 20` the bound on the dropped terms is at most
   7.1e-9 of `max(1, 0.2 sd)` for every `sd` in `[1e-4, 1e4]`; a score beyond the
   window is at least the distance moved, so this bounds the relative error. The
   half-width is 13 at `sd → 0`, 15.9 sd at `sd = 1` and 6.3 sd at `sd = 1000`.

5. **Quadrature.** The substitution `tan(θ/2) = c·tan ω` maps `θ ∈ [0, π]` onto
   `ω ∈ [0, π/2]` and the unit circle onto itself analytically, so the integrand stays
   periodic and analytic in `ω` and the midpoint rule converges geometrically, the
   standard device for a periodic integrand with a narrow peak [7]. With
   `dθ/(4 sin²(θ/2)) = dω/(2c sin²ω)`:

       CRPS(m) ≈ (1/(4Nc)) Σ_{j=1}^{N} N_m(θ_j) / sin²ω_j,
       ω_j = (j − ½)π/(2N),  tan(θ_j/2) = c tan ω_j,  sin²(θ_j/2) = t_j²/(1 + t_j²).

   `c = min(1, γ/sd)`, `γ = 2`, puts the nodes where the integrand lives: for large
   `sd` it is concentrated at `θ ~ 1/sd`. `tan ω_j` and `1/sin²ω_j` are constants. With
   `c = 1` this is the midpoint rule in `θ`, which integrates `cos(kθ)` exactly for
   `0 < k < 2N`; `|Ĝ|²` is a trigonometric polynomial of degree `n − 1` when `m ∈ [0, n]`,
   so for `n ≤ 2N` and `sd ≤ γ` the rule returns the sum itself up to rounding (R3:
   3.6e-15). Elsewhere it converges geometrically (R2: 16, 20, 24, 28, 32 nodes give
   1.6e-5, 7.7e-7, 3.7e-8, 2.6e-9, 4.5e-10, the last being the error of the scipy
   reference, not of the form). The slowest regime is `sd` of 3 to 6 with a
   Poisson-like right tail (`p` near 1e-3), at the edge of the window, where `ψ` turns
   most.

6. **Training path.** All operations are differentiable; the window edges, `c` and the
   nodes are computed without gradient (they are integers or fix the rule: the result
   is the rule's value at fixed nodes, whose gradient is the rule applied to the
   gradient). No Python branch on a tensor value; the series of `s(x)` and the
   degenerate `sd = 0` are `torch.where` with safe arguments in both branches.
   `torch.compile(binomial_crps, fullgraph=True)` compiles and runs forward and backward
   (checked on 100 rows with `n = 50`; largest difference to eager 3.8e-6, absolute).
   The node count and the window are Python constants chosen by dtype: 24 nodes and
   `L = 20` in float32, 40 nodes and `L = 37` in float64 (`results_sweep_params.txt`:
   with `L = 37`, 40 nodes are needed for 4.5e-10; at 24 nodes and `L = 20`, `γ` = 1.5,
   2, 2.5, 3 give 3.3e-7, 3.7e-8, 1.3e-8, 1.4e-8, so 2.5 would do slightly better).

### 1.3 The formula, as a row of `SPEC.md` §9.5

| Head | `crps(p, y)` |
|---|---|
| `IndependentBinomial` | Parseval's identity for `Σ_k (F(k) − 1{y ≤ k})²`: `(1/(4Nc))·Σ_j ((1 − t)·N_m + t·N_{m+1})(θ_j)/sin²ω_j` plus the distance by which `y` was moved into `[np − h, np + h] ∩ [0, n]` (`h = L/3 + √(L²/9 + 2L·npq)`, Bernstein's inequality, `L = 20`, 37 in float64), `m = ⌊y⌋`, `t = y − m` after the move. `N_m = (1 − ρ)² + 4ρ·sin²(ψ_m/2)`, `1 − ρ = −expm1((n/2)·log1p(−4pq·sin²(θ/2)))`, `ψ_m = ((n − m)p − mq)·θ + n·atan2(p·s(qθ) − q·s(pθ), q·cos(pθ) + p·cos(qθ))`, `s(x) = sin x − x` from its series below 1; nodes `tan(θ_j/2) = c·tan ω_j`, `ω_j = (j − ½)π/(2N)`, `c = min(1, 2/√(npq))`, `N = 24` (40 in float64). Exact for `n ≤ 2N` and `√(npq) ≤ 2` |

### 1.4 Measurements

**R — float64 against exact sums** (`results_accuracy.txt`). 1500 random rows, `n`
log-uniform on `[1, 1e7]`, logits uniform on `[−25, 25]` (a third on `[−4, 4]`), targets
at the mean, within 3 sd, 5 to 12 sd away, at 0 and `n`, non-integer, outside
`[0, n]` and 1000 sd away. Reference: exact masses in mpmath (40 digits) for the 723
rows with `n ≤ 2000`; above, scipy's cdf and sf, mirrored so that `p ≤ ½`, summed over
`np ± (60 sd + 100)`. The scipy sums agree with an independent mpmath evaluation of
`E|X − y| − ½E|X − X'|` to 3.1e-15 (260 rows, `n ≤ 60`).

| Form | largest relative error |
|---|---|
| centred, 24 / 32 / 40 nodes (`L = 20`) | 3.2e-8 / 1.7e-10 / 1.7e-10 |
| centred, float64 defaults, against mpmath (260 rows, `n ≤ 60`) | 4.1e-15 |
| R2 sweep, 8850 rows: 36 values of `n`, 44 of logits, targets at the window edges | 24 nodes 3.7e-8; 32 nodes 4.5e-10 (scipy's error: the worst row agrees with mpmath to 3e-16) |
| R3: `n ≤ 60`, `sd ≤ 2` (404 rows) | 3.6e-15 |
| published sum form, float64 (260 rows) | 7.0e-7 relative to the score; 1.5e-13 relative to `max(score, 1e-3 sd)` |
| variant A (`E|X − y|` by de Moivre's identity with `_math.betainc`, `G/2` by the same rule), float64 | 1.8e-5 relative to `max(score, 1e-3 sd)` (Paulson's approximation of `betainc` above `ab/(a + b) = 1000`); 1.0 relative to the score where `np ≪ 1` and `y = 0` (`np − G/2` cancels) |

**P — float32 against float64 on the same float32 inputs** (logits and targets
rounded to float32 first). Error relative to `max(score, 1e-3 sd)`; "pure" relative
to the score. Targets per row: the mode, ±1, ±3, ±10 and ±1000 sd, 0, `n`, −3, `n + 4`
and one non-integer. "p near 0" is logits −30, −16, −9, −5 (and the mirror for "near
1"), "moderate" six draws of N(0, 1.5²). "offset in f64": the same float32 form with
only `np − m` formed in float64 (a diagnostic). "1-ulp": the change of the float64
score for a change of the logits by `2⁻²⁴·max(1, |logits|)`, relative like the error.
`log_prob`: float32 against float64, relative to `max(|log_prob|, 1)`, rows in the
support with `log_prob > −80`.

| regime | rows | centred | centred, pure | offset in f64 | 1-ulp | variant A | published | log_prob | negative / non-finite (centred) | negative (published) |
|---|---|---|---|---|---|---|---|---|---|---|
| n=1, p near 0 | 56 | 1.1e-07 | 1.2e-06 | 1.1e-07 | 3.3e-07 | 2.2e-05 | 1.1e-07 | 4.8e-07 | 0 | 0 |
| n=1, moderate p | 84 | 3.6e-07 | 3.6e-07 | 1.4e-07 | 4.3e-07 | 6.8e-06 | 3.3e-07 | 2.4e-07 | 0 | 0 |
| n=1, p near 1 | 56 | 9.5e-08 | 1.2e-06 | 9.5e-08 | 3.3e-07 | 2.0e-02 | 7.1e-07 | 4.8e-07 | 0 | 0 |
| n=10, p near 0 | 56 | 1.6e-07 | 1.2e-06 | 1.3e-07 | 5.7e-07 | 2.1e-05 | 1.3e-05 | 6.5e-07 | 0 | 0 |
| n=10, moderate p | 84 | 3.6e-07 | 3.6e-07 | 2.3e-07 | 1.6e-07 | 6.6e-06 | 2.0e-06 | 2.4e-07 | 0 | 0 |
| n=10, p near 1 | 56 | 1.6e-07 | 1.2e-06 | 1.3e-07 | 5.7e-07 | 3.1e-03 | 3.8e-06 | 6.5e-07 | 0 | 0 |
| n=100, p near 0 | 56 | 1.1e-06 | 1.1e-06 | 6.4e-07 | 1.1e-06 | 7.3e-06 | 1.8e-03 | 4.8e-07 | 0 | 6 |
| n=100, moderate p | 84 | 8.4e-07 | 8.4e-07 | 2.6e-07 | 3.7e-07 | 8.5e-06 | 2.7e-05 | 2.9e-07 | 0 | 0 |
| n=100, p near 1 | 56 | 1.1e-06 | 1.1e-06 | 6.4e-07 | 1.1e-06 | 1.2e+00 | 2.2e-05 | 4.8e-07 | 0 | 0 |
| n=1e4, p near 0 | 56 | 6.0e-07 | 6.0e-07 | 5.4e-07 | 2.8e-06 | 4.7e-06 | 7.6e-02 | 1.0e-06 | 0 | 6 |
| n=1e4, moderate p | 84 | 6.1e-06 | 6.1e-06 | 2.2e-07 | 3.7e-06 | 3.0e-05 | 1.2e-02 | 2.1e-06 | 0 | 0 |
| n=1e4, p near 1 | 56 | 6.0e-07 | 6.0e-07 | 5.4e-07 | 2.8e-06 | 3.8e-02 | 6.9e-03 | 1.0e-06 | 0 | 0 |
| n=1e7, p near 0 | 56 | 1.7e-05 | 1.7e-05 | 3.5e-07 | 8.7e-05 | 5.1e-05 | not run | 2.1e-06 | 0 | – |
| n=1e7, moderate p | 84 | 1.2e-04 | 1.2e-04 | 1.9e-07 | 1.4e-04 | 8.5e-04 | not run | 6.3e-05 | 0 | – |
| n=1e7, p near 1 | 56 | 1.7e-05 | 1.7e-05 | 3.0e-07 | 8.7e-05 | 2.2e-01 | not run | 2.1e-06 | 0 | – |

Readings:

- Up to `n = 100` the centred form is within 1.1e-6 in every regime, including `p` at
  1e-13 from 0 or 1, targets at 0 and `n` (scores down to 1e-26), outside `[0, n]` and
  1000 sd away; pure relative error at most 1.2e-6 on the smallest scores.
- At `n = 1e4` and `1e7` the error grows as `eps·sd` (6.1e-6 and 1.2e-4 at moderate
  `p`). It is the rounding of `np − m`, not the form: forming only that difference in
  float64 brings every regime to 6.4e-7 or below. It is of the size of the change of
  the score under one rounding of the logits (the "1-ulp" column, 3.7e-6 and 1.4e-4):
  the float32 logits do not resolve the mean `np` better than `eps·np`, and a float32
  number near `np = 5e6` has a spacing of 0.5. `log_prob` loses 6.3e-5 relative on the
  same rows. See 1.6.
- The published sum form is negative in 6 rows (n = 100 and 1e4, p near 0) and wrong by
  up to 7.6e-2 at `n = 1e4`; variant A is wrong by up to 1.2 (relative to
  `max(score, 1e-3 sd)`, n = 100, p near 1): `betainc` has an absolute error up to 1e-4
  in float32 (CATALOG), multiplied by `|y − np|`, and `np − G/2` cancels where
  `np ≪ 1`.

**G — gradients.**

- Non-finite gradients: 0 of 1960 (float32 and float64), and none on 75 degenerate rows
  (`n = 0`, logits ±88 and ±100 where `p` underflows float32, targets at and beyond the
  bounds); no negative or non-finite values there either.
- `d CRPS / d logits`, float32 against float64, relative to `max(|g|, npq)`
  (`g = (∂CRPS/∂mean)·npq + (∂CRPS/∂sd)·∂sd/∂logits`, and the first factor crosses 0 at
  the median, so `npq` is its scale): median 7.5e-8; largest 4.5e-7 (n = 1),
  8.0e-7 (10), 6.8e-7 (100), 2.6e-6 (1e4), 8.5e-5 (1e7), the last at the median of
  `n = 1e7`, the same `np − m` floor.
- Float64 autograd agrees with central differences (`h = 1e-6`) to 7.4e-5 relative to
  `max(|g|, 1e-3 npq)` on the 849 rows where differences resolve the gradient (on the
  others the score is up to 1e7 and its derivative 2e-6).
- `d CRPS / d y` at 65 non-integer targets against `2F(⌊y⌋) − 1` (scipy): float64
  1.8e-10; float32 1.1e-7 (n = 1), 1.5e-7 (10), 6.5e-7 (100), 3.5e-6 (1e4), 1.1e-4
  (1e7), absolute.

**C — cost** (`results_cost.txt`): the score of 4000 elements and its backward pass
through the head's `forward`, float32, one thread, median of 30 runs (5 for the slowest
column). The machine was shared: load average 21 to 22 during the run, so absolute
times carry about ±50 %; the columns of one row were timed back to back.

| head | n | `head.nll` | bare `−_log_prob` | **centred CRPS** | variant A | published (dense to `n`) |
|---|---|---|---|---|---|---|
| `IndependentBinomial` | 10 | 1.28 ms | 1.27 ms | **6.21 ms** | 17.31 ms | 1.32 ms |
| `IndependentBinomial` | 100 | 1.19 ms | 1.17 ms | **5.61 ms** | 19.77 ms | 14.51 ms |
| `IndependentBinomial` | 1e4 | 1.76 ms | 1.94 ms | **8.41 ms** | 23.28 ms | 1657 ms |

The centred score costs 4.7 to 4.9 times the NLL, independent of `n` (24 nodes, about
a dozen transcendental functions per node); variant A 13 to 17 times (its `betainc`
series alone is 512 terms). The dense sum is cheaper only for `n` near 10 and needs a
Python bound on `n`. An earlier run with 32 nodes gave 6.9 to 8.6 ms against 1.2 to
1.3 ms.

### 1.5 Choices that need a decision

- **Q1 — The form.** (a) Parseval with the mapped midpoint rule (recommended): one code
  path for every `n`, exact for small `n`, a positive integrand, no special function,
  cost independent of `n`. (b) Variant A, `E|X − y| − ½E|X − X'|` with de Moivre's
  identity `Σ_{k≤m} (k − np) b(k) = −(n − m) p b(m)` (checked numerically) and the cdf
  from `betainc`: three times the cost, limited by `betainc` (1e-4 in float32, Paulson
  above `ab/(a + b) = 1000`, 6e-6 even in float64) and cancelling where `np ≪ 1`. (c) The
  dense sum: needs a Python bound on `n`, which a per-row `total_count` does not give.
- **Q2 — Nodes and window by dtype.** Recommended: 24 nodes and `L = 20` in float32, 40
  and `L = 37` in float64 (a Python branch on the dtype). Alternative: one setting, 32
  nodes and `L = 20` (float64 then keeps the window's 7e-9 bound).
- **Q3 — Non-integer targets and targets outside `[0, n]`.** They are outside the
  support (`log_prob = −inf`; `CRPSLoss(validate=True)` rejects them, design 0011 D7).
  Recommended: return the value of the definition (interpolation, distance to the
  bound), at the cost of one sine per node. Alternative: drop the `t` term and floor the
  target (saves that sine; not timed).
- **Q4 — The floor at large `n`.** Recommended: document it as the floor of the
  inputs, like §8.4 and the `log_prob` limit (design 0003): float32 relative error about
  `eps·sd`, 6e-6 at `n = 1e4`, 1.2e-4 at `n = 1e7`. Alternative: form `np − m` in float64
  (measured: restores 6.4e-7) — not available on MPS, and it treats the rounding of the
  logits as exact.
- **Q5 — A cheaper path for a small constructor `total_count`.** When the constructor
  gives every row the same small `n` (say `≤ 24`), a dense RPS from centred masses would
  cost about what the NLL costs. Not recommended now: a second code path for a factor
  of 5 on a cheap head.

### 1.6 What is not accurate, plainly

- In float32, for `n` above about 1e4 the score has the relative error of `eps·sd`
  (table P), because the mean `np` is not resolved by float32 logits; at `n = 1e7` this
  is 1.2e-4 of the score and 8.5e-5 of the gradient's scale. The form is not the cause
  (6.4e-7 with the offset in float64).
- `d CRPS / d y` in float32 loses the same: 1.1e-4 absolute at `n = 1e7`. It is not used
  in training.
- The dropped terms beyond the window are bounded (7.1e-9 relative, B4), not zero; the
  derivative of the dropped terms is not computed.

## 2. `IndependentBetaBinomial`

Distribution parameters: `proportion` π, `concentration` c (`α = πc`, `β = (1 − π)c`),
`total_count = n`, and the constructor's `max_total_count = M`, a static bound on `n`
(the cdf already sums a table of `M + 1` masses and is NaN above it).

### 2.1 Published form

None specific to the beta-binomial that I know. The RPS definition [1, 2] and the sum
form of 1.1 apply to any distribution on `0..n`.

### 2.2 Derivation

`E|X − X'|` of the beta-binomial needs `F` at every count (its cdf is a ₃F₂ with no
closed form, and its characteristic function is ₂F₁(−n, α; α + β; 1 − e^{iθ})); when
the concentration is small the mass spreads over all of `[0, n]` (uniform at
`α = β = 1`), so any exact form costs `O(n)` per element. The bound `M` makes a static
table possible, the one the cdf builds:

1. Masses at `j = 0..M` from the head's centred log mass (`log_pmf` of design 0003 P2d,
   with the Lanczos remainder as `_cumulative`), zero above `n`.
2. `F(k)` = the cumulative sum from 0, `S(k) = Σ_{i>k}` = the cumulative sum from the
   top, shifted by one, each divided by the total mass. Each tail is a sum of small
   terms from its own end, so both keep relative accuracy; dividing by the total makes
   `F + S = 1` although the float32 masses do not sum to 1 exactly (the not-normalised
   column of table P is up to 18 times worse, 4.7e-6 at most).
3. The score: `Σ_{k<m} F(k)² + t·F(m)² + (1 − t)·S(m)² + Σ_{m<k<n} S(k)²` over the table,
   `y` clamped into `[0, n]` and the distance added: a sum of non-negative terms, no
   cancellation, exact up to the masses' rounding.

### 2.3 The formula, as a row of `SPEC.md` §9.5

| Head | `crps(p, y)` |
|---|---|
| `IndependentBetaBinomial` | `Σ_{k<m} F(k)² + t·F(m)² + (1 − t)·S(m)² + Σ_{m<k<n} S(k)²` plus `|y − y_c|`, `y_c` = `y` clamped into `[0, n]`, `m = ⌊y_c⌋`, `t = y_c − m`; `F` and `S` from the table of `max_total_count + 1` centred masses that the cdf sums, `F` cumulated from 0 and `S` from `n`, both divided by the total mass. NaN where `n > max_total_count`, as the cdf. Cost proportional to `max_total_count` |

### 2.4 Measurements

**R.** 160 random rows, `n` in {1, 3, 10, 40, 100, 300}, π uniform on [0.01, 0.99] or
`1e-6`, `1 − 1e-6`, c log-uniform on [0.1, 1e6], targets at 0, `n`, the mean, a
non-integer, outside and at random. Reference: mpmath (50 digits), masses by the ratio
recurrence from `B(α, n + β)/B(α, β)`. Centred table, float64: 9.4e-13. Published sum
form with `lgamma` masses, float64: 2.4e-5.

**P — float32 against float64**, same float32 inputs; `n` in {1, 10, 100, 1e3, 1e4},
π in {1e-6, 1e-3} / {0.3, 0.5, 0.77} / {0.999, 1 − 1e-6}, c in {0.1, 1, 100, 1e4, 1e7},
targets at the mode, ±1 and ±3 sd, 0, `n`, −3, `n + 4`, one non-integer; error relative
to `max(score, 1e-3 sd)`. "Blocked" is variant 2.5(b).

| regime | rows | centred (table) | centred, pure | not normalised | blocked table | blocked, float64 | published | log_prob | negative / non-finite (centred) | negative (published) |
|---|---|---|---|---|---|---|---|---|---|---|
| n=1, π near 0 | 50 | 1.0e-07 | 3.9e-06 | 1.8e-06 | 1.0e-07 | 3.0e-14 | 3.2e+04 | 1.8e-06 | 0 | 7 |
| n=1, moderate π | 95 | 1.2e-06 | 1.2e-06 | 2.1e-06 | 2.1e-07 | 3.1e-15 | 1.8e+01 | 1.1e-06 | 0 | 11 |
| n=1, π near 1 | 50 | 1.7e-07 | 4.4e-06 | 2.0e-06 | 1.7e-07 | 2.3e-14 | 3.2e+04 | 1.3e-06 | 0 | 3 |
| n=10, π near 0 | 50 | 3.2e-06 | 4.2e-06 | 3.9e-06 | 8.8e-07 | 1.8e-12 | 7.0e+04 | 1.4e-06 | 0 | 6 |
| n=10, moderate π | 148 | 1.1e-06 | 1.1e-06 | 3.6e-06 | 4.4e-07 | 4.2e-13 | 5.4e+02 | 6.9e-07 | 0 | 14 |
| n=10, π near 1 | 50 | 9.9e-07 | 4.8e-06 | 2.7e-06 | 7.2e-06 | 9.1e-13 | 1.0e+04 | 1.8e-06 | 0 | 3 |
| n=100, π near 0 | 62 | 1.4e-06 | 3.6e-06 | 3.1e-06 | 2.7e-07 | 8.8e-13 | 2.4e+03 | 1.6e-06 | 0 | 8 |
| n=100, moderate π | 150 | 5.3e-07 | 5.3e-07 | 1.4e-06 | 3.0e-06 | 1.3e-14 | 7.0e+00 | 7.8e-07 | 0 | 6 |
| n=100, π near 1 | 62 | 2.3e-06 | 2.6e-06 | 3.2e-06 | 1.1e-06 | 6.3e-13 | 1.5e+03 | 7.3e-07 | 0 | 2 |
| n=1000, π near 0 | 76 | 1.2e-06 | 1.6e-06 | 2.3e-06 | 5.0e-07 | 4.8e-13 | 1.0e+00 | 1.7e-06 | 0 | 3 |
| n=1000, moderate π | 150 | 6.0e-07 | 6.0e-07 | 2.2e-06 | 1.2e-06 | 5.5e-15 | 4.1e+00 | 1.0e-06 | 0 | 5 |
| n=1000, π near 1 | 76 | 1.2e-06 | 2.6e-06 | 3.6e-06 | 5.9e-07 | 2.3e-13 | 1.0e+00 | 1.0e-06 | 0 | 0 |
| n=1e4, π near 0 | 85 | 1.4e-06 | 3.6e-06 | 2.7e-06 | 5.8e-07 | 6.9e-13 | 1.0e+04 | 1.5e-06 | 0 | 12 |
| n=1e4, moderate π | 150 | 7.0e-07 | 7.0e-07 | 2.5e-06 | 1.1e-06 | 4.2e-15 | 9.0e+05 | 1.3e-06 | 0 | 19 |
| n=1e4, π near 1 | 86 | 1.3e-06 | 4.2e-06 | 4.7e-06 | 2.8e-05 | 6.0e-13 | 9.8e+03 | 1.0e-06 | 0 | 9 |

The centred table stays within 3.2e-6, the error of its masses (`log_prob` 1.8e-6); the
published form with `lgamma` masses is useless in float32 (errors up to 9e5, negative in
up to 19 rows of a regime).

**G — gradients in the distribution parameters**, `n ≤ 1000` (1019 rows),
`d/dπ` relative to `max(|g|, n)`, `d/d log c` relative to `max(|g|, sd)`. Non-finite: 0.

| `phi_ratio` | `d/dπ`, largest (median) | `d/d log c`, largest (median) |
|---|---|---|
| the library's | 9.7e-5 (1.1e-7) | 6.7e-5 (8.2e-9) |
| with `where` instead of `clamp` (side finding S1) | 3.5e-5 (1.1e-7) | 2.8e-6 (7.3e-9) |

`d CRPS / d y` at 140 non-integer targets against `2F(⌊y⌋) − 1` (scipy's `betabinom`):
9.3e-8 (float64), 7.4e-7 (float32), absolute.

**C — cost**, same protocol (`n = max_total_count`; the two table columns at `n = 1e4`
timed on 400 rows and multiplied by 10; the NLL always on 4000 rows):

| n = `max_total_count` | `head.nll` | bare `−_log_prob` | **centred (table)** | blocked table | published (table, lgamma) | cdf, forward only |
|---|---|---|---|---|---|---|
| 10 | 10.74 ms | 10.65 ms | **23.4 ms** | 9.1 ms | 4.9 ms | 11.1 ms |
| 100 | 10.31 ms | 10.70 ms | **149.0 ms** | 29.6 ms | 28.6 ms | 65.7 ms |
| 1e4 | 4.27 ms | 4.08 ms | **17.4 s** | 2.1 s | 3.3 s | 8.8 s |

The score costs about two cdf evaluations (forward and backward through the same
table): 2 times the NLL at `M = 10`, 14 times at 100, about 4000 times at `1e4`. Under
the load the NLL itself varied from 4.1 to 10.7 ms between rows, so these ratios are
rough. Memory grows the same way (`rows × (M + 1)` per intermediate); not measured.

### 2.5 Choices that need a decision

- **Q6 — The table.** (a) The centred table as the cdf builds it (recommended: the
  accuracy of `log_prob`, one code path with the cdf). (b) Blocked: the centred log mass
  at every 16th count and the ratio recurrence
  `log P(j) − log P(j − 1) = log((n − j + 1)(j − 1 + α)/(j(n − j + β)))` between, one log
  per count, summed only within a block: 2.5 to 8 times cheaper, float64 within 2e-12
  of (a), float32 within 7.2e-6 except 2.8e-5 at `n = 1e4`, π near 1 (the recurrence
  steps there are large). It would serve the cdf and quantiles as well; a performance
  change of its own. (c) A window around the mean whose size depends on the spread:
  not exact for small concentrations, and its size is not static.
- **Q7 — `n > max_total_count`.** NaN, as the cdf, with the same warnings
  (`_table_warning`); `CRPSLoss` would then see NaN. Recommended: the same behaviour
  and message as the cdf, so the user raises `max_total_count`.
- **Q8 — Cost at large `max_total_count`.** Document that the cost is proportional to
  `max_total_count` (17 s per 4000 elements at `1e4` on one thread) and that the NLL
  remains the cheap loss; no exact form below `O(n)` is known for this head.

### 2.6 What is not accurate, plainly

Nothing beyond the masses' own float32 error (3.2e-6 here, the `log_prob` limit). The
limit is cost, not accuracy.

## 3. Side findings (outside the CRPS)

- **S1 — `_math.phi_ratio` has the wrong gradient at `num/den = 0.5` exactly.**
  `centred = u − log1p(u.clamp(min=−0.5))` is used for `r ≥ 0.5`; at `r = 0.5` the clamp
  passes no gradient, so `d/dnum` is `+1/den` instead of `−1/den` (float32 and float64;
  checked against `1 − 1/r` at 0.4999999, 0.5, 0.5000001, 0.7). It reaches `log_prob`
  wherever a ratio rounds to exactly ½: in the beta-binomial `p̃/π = c/(n + c)` at
  `k = 0` is ½ when `c = n`, and the table hits `(j + α)/(π(n + c)) = ½` for integer
  `j` with round parameters. Measured: `d log P(0)/d log c` at `n = 100`, π = 0.001,
  `c = 100` is −0.0692 in float32 against −0.0192 (mpmath and float64). Seventeen files
  use `phi_ratio` (heads, last-layer, Bayesian base). Fix: select the safe argument
  with `torch.where`, as design 0011 did for `stirling_rem` (`phi_ratio_where` in
  `proto.py`). A fix of its own.
- **S2 — `F.softplus` in float64.** Its default threshold returns `x` above 20, so
  `exp(−softplus(−x))` (`binomial.prob`, and `-F.softplus(±eta)` in its `_log_prob`) has
  a relative error up to `e^{−20} = 2e-9` for `|logits| > 20` in float64; below
  float32's resolution. Found because the float64 reference disagreed by 4e-9 at
  `logits = −20.015`. Fix if float64 matters: a threshold by dtype (`proto.softplus`).

## References

1. E. S. Epstein. A scoring system for probability forecasts of ranked categories.
   *Journal of Applied Meteorology* 8(6), 985–987, 1969.
2. C. Czado, T. Gneiting and L. Held. Predictive model assessment for count data.
   *Biometrics* 65(4), 1254–1261, 2009.
3. T. Gneiting and A. E. Raftery. Strictly proper scoring rules, prediction, and
   estimation. *Journal of the American Statistical Association* 102(477), 359–378, 2007.
   doi:10.1198/016214506000001437
4. A. Jordan, F. Krüger and S. Lerch. Evaluating probabilistic forecasts with
   scoringRules. *Journal of Statistical Software* 90(12), 2019.
   doi:10.18637/jss.v090.i12
5. G. J. Székely and M. L. Rizzo. Energy statistics: a class of statistics based on
   distances. *Journal of Statistical Planning and Inference* 143(8), 1249–1272, 2013.
6. S. Boucheron, G. Lugosi and P. Massart. *Concentration Inequalities: A Nonasymptotic
   Theory of Independence*. Oxford University Press, 2013 (Bernstein's inequality).
7. L. N. Trefethen and J. A. C. Weideman. The exponentially convergent trapezoidal rule.
   *SIAM Review* 56(3), 385–458, 2014.

The DOIs of [3] and [4] are the ones design 0011 already cites; the others are given
without DOI because I am not certain of them.
