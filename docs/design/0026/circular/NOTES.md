# Draft 0026 — the circular CRPS of `IndependentVonMises`

Research for a design record, not library code. Files in this folder:

- `proto.py`: the proposed form `crps_centred(loc, kappa, y)`, the uncentred Fourier
  series `crps_direct`, the mpmath references and the measurement
  (`python proto.py`, about 1 minute);
- `results.txt`: its output, from which every number below is copied;
- `derive.py`: the exact rational coefficients of the large-concentration expansion of
  `E d(X, X')` (sympy).

Notation: `X, X'` independent von Mises with mean direction `m` (`loc`) and concentration
`κ`; `Θ = X − m` centred on `(−π, π]`; `δ = wrap(y − m) ∈ [−π, π)`, `a = |δ| ∈ [0, π]`;
`A_n = I_n(κ)/I_0(κ)`; `σ_c = sqrt(−2 log A_1)` the circular standard deviation (the
head's `circular_stddev`); `d(x, y) = |wrap(x − y)| ∈ [0, π]` the arc distance.

## 1. The score and its published form

**Source.** E. P. Grimit, T. Gneiting, V. J. Berrocal and N. A. Johnson, The continuous
ranked probability score for circular variables and its application to mesoscale forecast
ensemble verification, *Quarterly Journal of the Royal Meteorological Society* 132(621C),
2925–2942, 2006, doi:10.1256/qj.05.235 (the DOI as design 0011 cites it). The score is

    CRPS_c(F, y) = E d(X, y) − ½ E d(X, X'),

the kernel form of the linear CRPS with `|x − y|` replaced by the arc distance. I had no
access to the paper here (no network), so nothing below is attributed to it beyond this
definition; in particular I do not know whether it prints a closed form for the von Mises
distribution. The integral form `∫ (F − 1{x ≥ y})²` of the linear score has no analogue:
on the circle a cdf depends on where the circle is cut, and the score does not.

**The direct form**, derived here from the definition and the Fourier series of the arc
distance (a standard series), is what "the published form" means in the tables:

    CRPS_c = π/4 − (4/π) Σ_{n odd} (A_n cos(nδ) − A_n²/2) / n².          (D)

It subtracts terms of size 1 to leave a score of size `σ_c` for concentrated
distributions, and needs a number of terms that grows like `√κ` (section 2.1).

## 2. Derivation

### 2.1 Fourier form

For `θ ∈ [−π, π]`, `|θ| = π/2 − (4/π) Σ_{n odd} cos(nθ)/n²`; the even coefficients vanish.
The series is `2π`-periodic, so it is `d(θ, 0)` for every real `θ`. With
`E cos(n(X − y)) = A_n cos(nδ)` (the von Mises distribution is symmetric about `m`) and
`E cos(n(X − X')) = |E e^{inX}|² = A_n²`:

    E d(X, y)  = π/2 − (4/π) Σ_odd A_n cos(nδ)/n²,
    E d(X, X') = π/2 − (4/π) Σ_odd A_n²/n²,

whose difference is (D).

### 2.2 Centred Fourier form (κ < 50)

Write `π/4 = (4/π)·½·Σ_odd 1/n²` (since `Σ_odd 1/n² = π²/8`) and `cos(nδ) = 1 − 2 sin²(nδ/2)`:

    CRPS_c = (4/π) Σ_{n odd} [ ½ (1 − A_n)² + 2 A_n sin²(nδ/2) ] / n².      (F)

Every term is non-negative: no subtraction, the sum has the size of the result for every
`κ` and `δ`, and the score is visibly `> 0` (the `n = 1` term alone is positive for
`κ < ∞`). Truncation: `A_n` is negligible for `n > 52` when `κ < 50` (the library's cdf
uses the same 52 ratios, `_math.VONMISES_TERMS`), so the terms beyond are `½/n²`, summed
once as the constant `T = π²/8 − Σ_{odd n ≤ 51} 1/n²`:

    CRPS_c = (4/π) [ Σ_{odd n ≤ 51} (½(1 − A_n)² + 2 A_n sin²(n a/2))/n² + T/2 ].

`A_n = exp(Σ_{k ≤ n} log r_k)` with `r_k = I_k/I_{k−1} = 1/(2k/κ + r_{k+1})`, the backward
recurrence of `_math._bessel_ratios` started at `r_53 = 0`. Three choices, each measured:

- `1 − A_n` is `1 − exp(L_n)` for `L_n < −½` and `−expm1(L_n)` above. torch's `expm1`
  backward forms `exp(L)` as `expm1(L) + 1`, which cancels in float32 when `exp(L)` is
  small: at `L = −14.5` it returns 4.77e-7 for 5.04e-7. The gradient in `κ` at
  `κ = 1e-6` was 5 % off before this change (now 6e-7, table G).
- The recurrence in the form `1/(2n/κ + r)`, not `κ/(2n + κr)`: in the second, autograd
  forms `dr/dκ` as `u − κu²r_{n+1}` (`u = 1/(2n + κ r_{n+1})`), which cancels where `r`
  is near 1, 3e-6 of the gradient at `κ = 50` in float32; the first gives `2n r²/κ²`
  directly. Its derivative `−2/κ²` overflows float32 below `κ = 1e-19`: `κ` is floored at
  `TINY = 1e-18` with `where` on that branch only, where the score is `π/4` to every float
  digit and its gradient in `log κ` is below 1e-18. (The head floors `κ` at
  `min_positive = 1e-6` by default.)
- A second recurrence for `s_n = 1 − r_n` (as `_math.log_bessel_ratio` has), so that
  `log r_n` keeps relative accuracy near 1, was measured and dropped
  (`GAP_RECURRENCE = True` in `proto.py`; not in `results.txt`): the float32 errors
  were the same within a factor of 2 on every row of tables P and G for `κ ≤ 50` (for
  example 3.5e-7 against 6.3e-7 for the gradient in `log κ` at `κ = 20`, and 4.1e-7
  against 5.5e-7 for the score at `κ = 49`), at twice the cost (6.1 against 3.4 ms in one
  run, not saved). In (F), `1 − A_n` matters only squared.

Why (F) cannot serve every `κ`: `A_n ≈ exp(−n²/(2κ))`, so the sum needs about `8√κ`
terms (8000 at `κ = 1e6`), and its terms are largest near `n ≈ √κ`.

### 2.3 Large concentration (κ ≥ 50): E d(X, y)

**Reduction to a quarter circle.** `d(θ, y) + d(θ, y + π) = π` for every `θ` (the arc
distances to a point and to its antipode add to a half turn). With `b = min(a, π − a) ∈
[0, π/2]`:

    E d(X, y) = G(b)        for a ≤ π/2,
    E d(X, y) = π − G(b)    for a > π/2,     G(b) = E d(Θ, b).

For `b ≤ π/2`, `d(θ, b) = |θ − b|` except for `θ < b − π ≤ −π/2`, a mass below
`exp(−κ)` (2e-22 at `κ = 50`): `G(b) = E|Θ − b|` to that accuracy. Then, with `E Θ = 0`,

    E|Θ − b| = b (1 − 2Q(b)) + 2 M₁(b),   Q(b) = P(Θ > b),  M₁(b) = E[Θ 1{Θ > b}].

Near the mean both terms are of size `σ_c`; beyond, `b(1 − 2Q) + 2M₁ = b + 2E(Θ − b)₊`, a
positive term added to `b`, whose absolute error is `ε·M₁ ≪ ε·b`.

**The substitution `s = sin(θ/2)`.** The density is
`f(θ) = exp(−2κ sin²(θ/2)) / (2π i0e(κ))` (as `_log_prob` writes it), and on `[0, π]`

    f(θ) dθ = e^{−2κs²} ds / (π i0e(κ) √(1 − s²)),
    θ dθ    = 4 asin(s) ds / √(1 − s²) = 2 d[asin² s].

The two series `(1 − s²)^{−½} = Σ_j β_j s^{2j}`, `β_j = C(2j, j)/4^j`, and
`asin²(s) = ½ Σ_{k≥1} (2s)^{2k} / (k² C(2k, k))` turn both integrals from `s_b = sin(b/2)`
into incomplete gamma functions of `x = 2κ s_b²`, at half-integer and integer orders, so
in closed form. Extending the upper limit from `s = 1` to infinity changes them by
`O(e^{−2κ})`; truncating the series after `J` terms is an asymptotic expansion in `1/κ`
whose next term is `O(J!/(2κ)^J)`. With `C(κ) = Σ_{m<J} c_m (8κ)^{−m}`,
`c_m = ((2m−1)!!)²/m!` (the large-`κ` series of `i0e(κ)√(2πκ)`, `_math._I0E_ASYMPTOTIC`),
`u = sin²(b/2) = x/(2κ)` and `z = 2√κ sin(b/2) = √(2x)`:

    Q(b)  = Φ(−z) + e^{−x} (z/√2) / (2√π C) · Σ_{j=1}^{J−1} β_j Σ_{i=0}^{j−1} [Γ(j + ½)/Γ(i + 3/2)] u^i (2κ)^{i−j},
    M₁(b) = e^{−x} √(κ/2π) / C · Σ_{k=1}^{J} m_k Σ_{j=0}^{k−1} (u^j / j!) (2κ)^{j−k},
            m_k = 4^k (k − 1)! / (k C(2k, k)) = 2, 4/3, 32/15, 192/35, ...

The `Φ(−z)` in `Q` is exact once the same `C` normalises both: the half-integer recursion
`Γ(j + ½, x) = (j − ½)Γ(j − ½, x) + x^{j−½}e^{−x}` leaves `Γ(½, x)·Σ_j β_j(2j−1)!!/(4κ)^j`
and that sum is `C`; so `Q(0) = ½` exactly. The leading terms are the normal ones:
`Q ≈ Φ(−z)`, `M₁ ≈ σφ(z)` with `σ = 1/√κ`. No power of `x` or `κ` is formed: every term
is `u^i` with `u ≤ ½` times a power of `1/(2κ)`, so nothing overflows for `κ` up to
3e38 (table "Extreme concentrations"). `z/√2` replaces `√x`, whose derivative is
infinite at `b = 0`. `b = π − a` is formed as `(π_hi − a) + π_lo` with `π_hi` the
float32 `π`: `π_hi − a` is exact for `a ∈ [π/2, π]`, so `b` keeps its relative accuracy at
the antipode (the float32 `π` is 8.7e-8 off, which is 9e-5 of `σ_c` at `κ = 1e6`).

### 2.4 Large concentration: E d(X, X')

The difference `Ψ = X − X'` of two independent von Mises variables has the density
(the convolution, with `cos θ + cos(θ − ψ) = 2 cos(ψ/2) cos(θ − ψ/2)`)

    f_Ψ(ψ) = I_0(2κ cos(ψ/2)) / (2π I_0(κ)²),

checked in `results.txt` against the Fourier series at `κ` = 0.3, 2, 30 and against a
nested quadrature of the double integral at `κ = 2` (20 digits). With `s = sin(ψ/4)`,
`2κ cos(ψ/2) = 2κ − 4κs²`, the large-`κ` series of `I_0` and the same `asin²` series,
`E d(X, X') = 2∫_0^π ψ f_Ψ` becomes a double series in `s²` and `1/κ` of Gaussian moments.
`derive.py` collects it with exact rationals:

    D(κ) = ½ E d(X, X') = R(1/κ) / √(πκ),
    R(e) = 1 + 11/48 e + 509/2560 e² + 16277/57344 e³ + 865969/1572864 e⁴
             + 123474557/92274688 e⁵ + 13603962985/3489660928 e⁶
             + 56838845067/4294967296 e⁷ + 479571447557699/9345848836096 e⁸.

The leading term `1/√(πκ)` is the normal `σ/√π`. Then

    CRPS_c = G(b) − D(κ)  (a ≤ π/2),     π − G(b) − D(κ)  (a > π/2).        (L)

At the mean, `G(0) = 2M₁(0) ≈ 0.80σ` and `D ≈ 0.56σ`: one subtraction that loses a factor
of 3.4, the same as the library's normal score `A(y − loc, scale) − scale/√π`.

**Number of terms.** `J = 8` in `Q`, `M₁` and `C`, and 9 coefficients in `R`. Largest
float64 error of (L) against quadrature over `κ` = 50 to 100 and the targets of
section 4: 7.6e-10 with `J = 6`, 3.6e-12 with `J = 8`, 3.0e-14 with `J = 10` (with 11
coefficients in `R`). At `κ = 30` with `J = 8`: 2.2e-10 (the switch table).

### 2.5 Derivatives

**In `y`.** `∂d(x, y)/∂y = +1` if `x` lies on the half circle `(y − π, y)` behind `y`
and `−1` on the half circle ahead, so

    ∂CRPS_c/∂y = 2 P(X ∈ (y − π, y)) − 1 = (4/π) Σ_{n odd} A_n sin(nδ)/n
               = sign(δ) · (2F(|δ|) + 2F(π − |δ|) − 3),

with `F(t) = P(m − π < X ≤ m + t)` the head's cdf in the frame of its mean (the head cuts
the circle opposite the mean, `F(0) = ½`). It lies in `[−1, 1]`, vanishes at the mean
and at the antipode, and is not `2F(y) − 1` for any cut: it is the difference of the
masses of the two half circles on either side of `y`. For a concentrated distribution
and a target near the mean, `F(π − |δ|) ≈ 1` and it reduces to `2F(δ) − 1`, the linear
score's. `∂CRPS_c/∂loc = −∂CRPS_c/∂y`.

**In `κ`.** From (F), with `A_n' = (A_{n−1} + A_{n+1})/2 − A_1 A_n` (from
`I_n' = (I_{n−1} + I_{n+1})/2`):

    ∂CRPS_c/∂κ = (4/π) Σ_{n odd} (A_n − cos(nδ)) A_n' / n².

Negative near the mean (a sharper forecast scores better there), positive beyond: it
crosses 0 at 0.86, 0.82 and 0.83 `σ_c` from the mean at `κ` = 1, 5 and 1e4 (measured
with the prototype, not in `results.txt`). Both formulas agree with autograd
of the prototype to 1e-15 (`results.txt`); autograd is what the library would use.

### 2.6 Propriety

For forecasts `P`, `Q` and `ν = P − Q`, the expected score difference is

    E_Q CRPS_c(P, Y) − E_Q CRPS_c(Q, Y) = −½ ∫∫ d(x − y) dν(x) dν(y)
                                         = (2/π) Σ_{n odd} |ν̂_n|² / n²  ≥ 0,

with `ν̂_n = ∫ e^{inx} dν` (the constant `π/2` of the series integrates to 0 against `ν`).
So the score is **proper**, and the difference vanishes exactly when all **odd** Fourier
coefficients of `P` and `Q` agree: it is **not strictly proper** over all distributions
on the circle. It cannot tell the uniform distribution from an axial one
(`½VM(μ, κ) + ½VM(μ + π, κ)`), both of whose odd coefficients vanish: measured expected
scores 0.7853981634 for both (`results.txt`). Within the von Mises family it is strictly
proper for `κ > 0`: the first coefficient `A_1(κ) e^{iμ}` determines `μ` (as `A_1 > 0`)
and `κ`, because `A_1' = d E cos Θ / dκ = Var(cos Θ) > 0`. Measured: the expected score
over `Y ~ VM(μ₀, κ₀)`, by the trapezoid rule on 4096 points, on a grid of `61 × 61`
forecasts with steps of 0.05 `σ_c` in `μ` and 0.02 in `log κ`, is smallest at the true
parameters for `(μ₀, κ₀)` = (0.4, 0.5), (0.4, 5), (−2.9, 200), (3.0, 1e4).

For the head this means: trained with the score on data that are not von Mises, the
fitted distribution is the von Mises closest in odd harmonics. The NLL fits the first
moment `A_1 e^{iμ}` (the moment match of the family); the two differ, as the linear CRPS
and the NLL do for the normal head.

## 3. The formula for SPEC §9.5

| Head | `crps(p, y)` |
|---|---|
| `IndependentVonMises` | the circular score `E d(X, y) − ½E d(X, X')` with `d` the arc distance in `[0, π]` (Grimit et al.); its derivative in `y` is `2P(X ∈ (y − π, y)) − 1`. With `a = |wrap(y − loc)|` and `A_n = I_n(κ)/I_0(κ)`: below `κ = 50`, `(4/π)[Σ_{odd n ≤ 51} (½(1 − A_n)² + 2A_n sin²(na/2))/n² + T/2]`, `T = Σ_{odd n ≥ 53} 1/n²`, `A_n` from the 52 ratios of `_math._bessel_ratios`; above, with `b = min(a, π − a)`, `G(b) − D(κ)` for `a ≤ π/2` and `π − G(b) − D(κ)` beyond, `G(b) = b(1 − 2Q) + 2E[Θ1{Θ > b}]` from the expansion in `sin(θ/2)` (8 terms) and `D(κ) = ½E d(X, X') = R(1/κ)/√(πκ)` |

## 4. Measurements

All from `results.txt`. "Error" is relative to `max(score, 1e-3·σ_c)`, as design 0011
uses `1e-3·scale`.

### R — float64 against mpmath quadrature

Reference: `E d(Θ, δ)` by tanh-sinh quadrature (40 digits) of the density on `(−π, π]`,
split at the kinks `δ`, `δ ∓ π` and at multiples of `1/√κ`; `E d(X, X')` by quadrature of
`f_Ψ` (section 2.4), itself checked against the Fourier series and the double integral.
Grid: 15 concentrations (`1e-6, 1e-3, 0.1, 1, 5, 20, 49, 49.99, 50, 51, 200, 1e3, 1e4,
1e5, 1e6`), targets at the mean, 0.1, 1, 3, 10 and 1000 `σ_c` (where below `π`), `π/2`,
`π − min(σ_c, 1)` and the antipode, both signs.

| | largest relative error |
|---|---|
| all rows | 3.6e-12 (at `κ = 50`, the expansion's truncation) |
| `κ < 50` (Fourier) | 7.4e-14 |
| `κ ≥ 200` | 7.4e-16 |
| targets across the cut and 2 or 3 turns away, `loc` = 2.5, −3.1, 40 | 1.0e-14 |

Both branches at the switch (float64, against quadrature): Fourier at 49.9 up to 7.1e-14,
expansion at 50 up to 3.6e-12; Fourier at 100 (not used there) 4.3e-8.

### P — float32 against float64, same rounded inputs

Per `κ`, 2168 rows: the named targets above at `loc ∈ {0, 1, −3, π − 1e-4}`, on both
sides, 0 and ±1 turn away; and 2000 random rows (`loc` uniform, `y − loc` normal with 0.1
to 10 `σ_c` or uniform). Groups: **mean** `|y − loc| ≤ π/2`, **anti** `π/2 < |y − loc| ≤ π`,
**turn** a turn away (112 rows). `lp turn`: absolute error, in nats, of the head's
`log_prob` on the turn rows. **Direct**: (D) with `8√κ + 60` terms.

| κ | σ_c | proposed: mean | anti | turn | `log_prob` turn | direct float32: mean | anti | turn | direct terms |
|---|---|---|---|---|---|---|---|---|---|
| 1e-6 | 5.39 | 1.6e-7 | 1.3e-7 | 1.2e-7 | 4.2e-8 | 6.6e-8 | 6.6e-8 | 5.2e-8 | 60 |
| 1e-3 | 3.90 | 1.8e-7 | 2.0e-7 | 1.5e-7 | 1.2e-7 | 6.6e-8 | 6.6e-8 | 5.3e-8 | 60 |
| 0.1 | 2.45 | 1.4e-7 | 1.4e-7 | 1.8e-7 | 6.2e-8 | 8.6e-8 | 7.0e-8 | 8.3e-8 | 62 |
| 1 | 1.27 | 3.3e-7 | 4.0e-7 | 4.2e-7 | 4.7e-7 | 2.6e-7 | 1.6e-7 | 2.3e-7 | 68 |
| 5 | 0.475 | 2.8e-7 | 2.6e-7 | 1.1e-6 | 1.6e-6 | 2.0e-6 | 1.9e-7 | 1.8e-6 | 76 |
| 20 | 0.227 | 2.9e-7 | 2.9e-7 | 2.2e-6 | 1.0e-5 | 4.6e-6 | 2.4e-7 | 2.6e-6 | 94 |
| 49 | 0.144 | 3.4e-7 | 5.5e-7 | 3.3e-6 | 1.7e-5 | 8.2e-6 | 2.9e-7 | 5.7e-6 | 116 |
| 49.99 | 0.142 | 3.5e-7 | 3.2e-7 | 3.4e-6 | 1.8e-5 | 9.9e-6 | 2.7e-7 | 8.1e-6 | 116 |
| 50 | 0.142 | 6.4e-7 | 1.8e-7 | 3.4e-6 | 1.9e-5 | 9.3e-6 | 2.2e-7 | 6.3e-6 | 116 |
| 51 | 0.141 | 7.3e-7 | 1.5e-7 | 3.5e-6 | 1.8e-5 | 9.2e-6 | 2.3e-7 | 7.0e-6 | 116 |
| 200 | 0.0708 | 7.9e-7 | 1.7e-7 | 6.8e-6 | 6.6e-5 | 1.6e-5 | 2.5e-7 | 8.1e-6 | 172 |
| 1e3 | 0.0316 | 6.7e-7 | 1.5e-7 | 1.5e-5 | 3.5e-4 | 4.2e-5 | 4.3e-7 | 2.0e-5 | 312 |
| 1e4 | 0.0100 | 9.2e-7 | 2.0e-7 | 4.7e-5 | 3.6e-3 | 1.2e-4 | 3.6e-7 | 4.6e-5 | 860 |
| 1e5 | 0.00316 | 6.7e-7 | 1.8e-7 | 1.5e-4 | 3.9e-2 | 5.8e-4 | 2.6e-7 | 2.0e-4 | 2588 |
| 1e6 | 0.00100 | 7.7e-7 | 2.0e-7 | 4.7e-4 | 0.33 | — | — | — | > 8000 |

No value is negative or non-finite in any group, for either form (the proposed form has
no clamp; none is needed). The direct form in float64 is accurate (largest 3.6e-12, from
the reference's own expansion at `κ = 50`); in float32 it loses digits in proportion to
`1/σ_c` near the mean (5.8e-4 at `κ = 1e5`) and its cost grows like `√κ`.

Per named target (float32, the proposed form): every position from the mean to the
antipode is between 2.4e-9 and 5.2e-7 at `κ` = 1e-6, 1, 49, 50, 1e3, 1e6.

**The turn rows** are the conditioning of the inputs, not of the formula: a target a turn
away gives `y − loc ≈ ±2π`, whose float32 rounding and that of the float32 `2π` in
`wrap_angle` leave the angle uncertain by about 4e-7 rad, which is 4e-4 of `σ_c` at
`κ = 1e6`. `log_prob` loses more on the same rows (0.33 nats at `κ = 1e6`). Section 5, Q5.

### G — gradients

float64 autograd against mpmath, `κ` = 1e-3, 1, 20, 49, 51, 1e3, 1e6 and every target
position: `|∂S/∂y − (2P(X ∈ (y − π, y)) − 1)| ≤ 2.0e-13`, with `P` by quadrature;
`∂S/∂κ` against a central difference of the quadrature, relative error ≤ 1.4e-10.
`∂S/∂loc = −∂S/∂y` to 1e-12.

float32 against float64 on the P grid (1000 random rows), in `loc` (absolute error; the
gradient is at most 1) and in `log κ` (the raw variable of `positive_exp`; absolute error
divided by the largest `|∂S/∂log κ|` at that `κ`, since it crosses 0):

| κ | ∂/∂loc mean | anti | turn | ∂/∂log κ mean | anti | turn | largest ∂/∂log κ |
|---|---|---|---|---|---|---|---|
| 1e-6 | 4.6e-13 | 4.4e-13 | 4.2e-13 | 5.8e-7 | 9.4e-7 | 8.9e-7 | 6.4e-7 |
| 1e-3 | 1.6e-10 | 1.5e-10 | 3.7e-10 | 2.8e-7 | 6.2e-7 | 5.0e-7 | 6.4e-4 |
| 0.1 | 2.5e-8 | 2.3e-8 | 3.7e-8 | 2.8e-7 | 4.1e-7 | 6.4e-7 | 0.067 |
| 1 | 1.3e-7 | 1.4e-7 | 3.5e-7 | 2.0e-7 | 6.0e-7 | 3.3e-7 | 0.66 |
| 5 | 2.3e-7 | 3.6e-7 | 1.0e-6 | 2.2e-7 | 5.4e-7 | 4.0e-7 | 0.37 |
| 20 | 2.6e-7 | 6.1e-7 | 2.1e-6 | 6.3e-7 | 1.5e-6 | 1.0e-6 | 0.16 |
| 49 | 4.2e-7 | 1.0e-6 | 3.2e-6 | 3.7e-7 | 7.0e-7 | 2.1e-6 | 0.099 |
| 49.99 | 3.6e-7 | 1.0e-6 | 3.2e-6 | 4.8e-7 | 8.9e-7 | 1.3e-6 | 0.098 |
| 50 | 4.2e-7 | 8.5e-7 | 3.1e-6 | 4.2e-7 | 5.2e-7 | 1.2e-6 | 0.098 |
| 51 | 4.6e-7 | 8.6e-7 | 3.4e-6 | 2.9e-7 | 3.7e-7 | 1.6e-6 | 0.097 |
| 200 | 4.3e-7 | 1.7e-6 | 6.7e-6 | 4.2e-7 | 9.5e-7 | 2.3e-6 | 0.048 |
| 1e3 | 4.4e-7 | 4.1e-6 | 1.5e-5 | 3.4e-7 | 1.3e-6 | 4.8e-6 | 0.022 |
| 1e4 | 4.1e-7 | 1.4e-5 | 4.7e-5 | 4.2e-7 | 3.6e-6 | 1.5e-5 | 0.0068 |
| 1e5 | 4.2e-7 | 4.4e-5 | 1.5e-4 | 4.0e-7 | 4.2e-6 | 4.7e-5 | 0.0022 |
| 1e6 | 4.0e-7 | 1.4e-4 | 4.7e-4 | 2.0e-7 | 2.7e-5 | 1.5e-4 | 0.00068 |

No non-finite gradient in float32 or float64, on the grid, at `y = loc` (the
`safe_value`), or at `κ` from 1e-30 to 3e38 (table "Extreme concentrations").
`|∂S/∂y| ≤ 1` everywhere.

**The anti and turn rows**: the gradient in `loc` steps from about +1 to −1 across the
antipode over a width of about `σ_c` (slope `2f` there), so an angle error of `ulp(π)/2 =
1.2e-7` rad in `y − loc` (or about 4e-7 a turn away) becomes `1.2e-7 · 0.8/σ_c`: 1.4e-4 at
`κ = 1e6`. With the angle given exactly in float32 (no subtraction `y − loc`), the
float32 gradient error is at most 4.2e-7 at the antipode and the mean, for `κ` = 1, 49,
50, 1e3, 1e6 (`results.txt`). `log_prob`'s gradient, `−κ sin δ`, has no such step, and its
error relative to its largest value stays below 4.8e-7 on the same rows.

### C — cost

4000 elements, float32, one thread, forward and backward, median of 200 runs; `κ`
log-uniform on `[1e-3, 1e5]` so that both branches run (every row evaluates both, as
`torch.where` does). The machine was shared with other jobs; the four runs at the end of
`results.txt`:

| | run 1 | run 2 | run 3 | run 4 |
|---|---|---|---|---|
| `head.nll` | 0.160 ms | 0.145 ms | 0.160 ms | 0.180 ms |
| `crps_centred` | 6.99 ms | 6.21 ms | 6.40 ms | 6.57 ms |
| ratio | 44 | 43 | 40 | 36 |
| of which the Fourier branch | 4.71 ms | 4.37 ms | 4.42 ms | 4.41 ms |
| of which the expansion branch | 1.84 ms | 1.72 ms | 1.77 ms | 1.71 ms |

In an earlier run on a quieter machine (not saved) the same code took 3.35 ms against
0.092 ms for the NLL, a ratio of 36.

36 to 44 times the NLL: between the log-normal (18) and the Student's t (75) of design
0011. The Fourier branch is the 52-step recurrence: three elementwise operations per step,
sequential, so the cost is the number of kernels, not arithmetic. The variant with the
second (gap) recurrence cost 6.1 ms in the run where this one cost 3.4 ms (not saved).

## 5. Open issues and choices

**Q1 — The CRPS of an angle in SPEC §9.5.** §9.5 says the score is one of a real variable
with derivative `2F(y) − 1`, and that "directional heads have none by definition". The
circular score is a different score with the same name and role: arc distance instead of
`|x − y|`, derivative `2P(half circle behind y) − 1`.
- A: `IndependentVonMises.crps` returns the circular score, `has_crps = True`; §9.5 states
  the exception, its derivative, and its source; `CRPSLoss` trains with it unchanged.
- B: a separate method (`crps_circular`) and no `CRPSLoss` support.
- C: no score for this head.
Recommendation: A. It is the score for the head's variable, `CRPSLoss` needs no change,
and a linear CRPS of a wrapped angle would be wrong at the cut.

**Q2 — The unit of `CRPSLoss`.** The head has no standardisation buffers, so
`_crps_unit` returns `None` and the loss is in radians, at most `π`. Recommendation: keep
that; state it in the docstring.

**Q3 — Not strictly proper beyond the family.** The score ignores even harmonics
(section 2.6). Options: document it in the head's Notes and the user guide; or not.
Recommendation: one sentence in the Notes and the user guide, with the axial example; the
von Mises family itself is identified (strictly proper within it).

**Q4 — Cost.** 36 to 44 times the NLL. Options: accept; lower the switch (fewer
recurrence steps, but the expansion needs more terms below `κ = 50`: its error at
`κ = 30` is already 2.2e-10 with 8 terms; not measured further); rely on
`torch.compile` to fuse the recurrence (not measured). Recommendation: accept, as design
0011 accepted the Student's t (numerical stability before speed).

**Q5 — Angle resolution of the inputs.** A target a turn away from `loc`, or near the
antipode, is resolved in float32 to the rounding of `y − loc` and of the float32 `2π` in
`_math.wrap_angle`; table P (turn) and table G (anti, turn). The same holds for
`log_prob` and `cdf`. Options: a compensated difference (TwoSum) and a two-part `2π`
(Cody–Waite) in `_math.wrap_angle`, for every method; or document the floor. A
two-part `π` for `π − a` costs one addition and is in the prototype.
Recommendation: document the floor (as SPEC §8.4 does for large locations); a better
`wrap_angle` is a change of its own that touches the serving path.

**Q6 — Where it lives and what it reuses.** Proposed: `_math.vonmises_crps(k, a)`, with
`VONMISES_SWITCH` (50), `VONMISES_TERMS` (52) and `_bessel_ratios` reused as they are; the
`c_m` of `C(κ)` are those of `_I0E_ASYMPTOTIC`, `((2m−1)!!)²/m!`, which has 6 of the 8
needed here (`c_6 = 108056025/720` and `c_7 = 18261468225/5040` to add). The order of the expansion:
`J = 6` gives 7.6e-10 in float64 at the switch, `J = 8` 3.6e-12, `J = 10` 3.0e-14; float32
cannot tell them apart. Recommendation: `J = 8`, the `R` coefficients as exact rationals
in the code with `derive.py` in the design folder.

**Q7 — The `κ` floor `TINY = 1e-18`** on the Fourier branch (section 2.2). With the
default `min_positive = 1e-6` it never acts. Recommendation: keep it; no user-visible
effect (the score is `π/4` to every digit there).

**Q8 — Tests** (for the implementation, if adopted): against mpmath quadrature of the
definition at `rtol = 1e-6` in float64 (the brief's standard); `∂S/∂y` against `2P − 1`;
propriety within the family on a small grid; float32 against float64 on the mean and anti
groups; the identity `S(δ) + S(δ + π) = π − E d(X, X')` (from section 2.3), which holds
for every target (float64 against the quadrature of `E d(X, X')`: 2.1e-14 at `κ` = 0.5,
20, 50, 1e3, 1e6 on 101 targets; measured with the prototype, not in `results.txt`).

## 6. What is not accurate

- Targets a turn or more away from `loc`, and the gradient in `loc` within a few `σ_c`
  of the antipode, at large concentrations in float32: limited by the float32 angle
  `y − loc` (Q5), not by the formula. Up to 4.7e-4 (value, turn rows) and 1.4e-4
  (gradient, anti rows; absolute, against a gradient of size 1) at `κ = 1e6`; below 1e-6
  for `κ ≤ 50` on the mean and anti rows.
- float64 at the switch: 3.6e-12, the truncation of the 8-term expansion (Q6).
- The angle `π_32`: the float32 `π` is beyond `π`, so `wrap_angle` maps it to `−π_32`,
  the other side of the antipode. The gradient in `y` there has the opposite sign of the
  float64 one, both of size `0.8·8.7e-8/σ_c` (7e-5 at `κ = 1e6`). One float32 value.
- Below `κ = TINY = 1e-18` (and at `κ = 0`, which the head never produces) the score is
  `π/4` and its gradient in `κ` is 0 instead of `−(2/π) cos δ`: the floor of Q7.
