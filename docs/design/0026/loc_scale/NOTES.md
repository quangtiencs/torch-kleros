# Draft 0026, location-scale heads: IndependentTruncatedNormal and IndependentSkewStudentT

Prototype and measurements for the centred closed-form CRPS of two heads, to the standard of
design 0011 D3 (centred terms, training path, at least float32, non-negative, finite where
the mean is). Nothing in the repository was changed.

Files (all in this folder):

| File | Content |
|---|---|
| `proto.py` | runs both measurements: `.venv/bin/python proto.py [rows]` |
| `tn_forms.py` | truncated normal: the centred form `centred`, the published form `published` |
| `tn_ref.py` | truncated normal reference in mpmath (80 digits), and quadrature of the definition |
| `measure_tn.py` | R, P, G, C for the truncated normal; writes `results/truncated_normal.json` |
| `skt_forms.py` | two-piece Student's t: `centred`, `naive`, and `check_df` with the proposed error |
| `skt_ref.py` | two-piece Student's t reference: mpmath quadrature of the definition (30 digits) |
| `measure_skt.py` | R, I, P, G, C for the two-piece t; writes `results/skew_student_t.json` |
| `results/*.txt`, `results/tn_tables.md` | the console output that the tables below are copied from |
| `explore/` | the measurements behind the switch points (loss factors, first grids), the extremes of 1.4 (`extremes.py`) and the Student's t tail comparison of 2.2 (`tail_accuracy.py`) |

Error measures, as in the brief: R is the largest relative error of the float64 form against
an independent high-precision reference; P is the largest error of float32 against float64 (or
the reference) on the same float32 inputs, relative to `max(score, 1e-3 * spread)`; G compares
gradients; C is the median time of the score plus its backward pass for 4000 elements on one
thread. "nf" counts non-finite values, "neg" negative ones.

---

## 1. IndependentTruncatedNormal

### 1.1 Published form

For a normal with location `mu`, scale `sigma`, truncated to `[l, u]` (either side may be
infinite), `alpha = (l - mu) / sigma`, `beta = (u - mu) / sigma`, `Z = Phi(beta) - Phi(alpha)`,
and a target `y` clamped to `[l, u]` with `z = (y_c - mu) / sigma`:

    CRPS = |y - y_c| + sigma [ z (2 Phi(z) - Phi(alpha) - Phi(beta)) / Z
                               + 2 phi(z) / Z
                               - (Phi(sqrt2 beta) - Phi(sqrt2 alpha)) / (sqrt(pi) Z^2) ]

This is `crps_tnorm` of the R package scoringRules as printed in Jordan, Krueger and Lerch,
"Evaluating probabilistic forecasts with scoringRules", Journal of Statistical Software 90(12),
2019, doi:10.18637/jss.v090.i12. The form goes back to Gneiting and Thorarinsdottir's work on
truncated normal predictive distributions; I do not give a DOI for it because I am not certain
of it.

Its loss: every term is divided by `Z` or `Z^2`. When the interval lies in a tail, the three
terms, each of size `1 / Z`, cancel to a result of size `1 / alpha`. `Z` formed as `Phi(beta) -
Phi(alpha)` is 0 once `1 - Phi(alpha)` is below half an ulp of 1, from `alpha ~ 5.4` in float32
and `~ 8.3` in float64; with tail probabilities it would still underflow near `alpha ~ 14`
(float32) and `~ 38` (float64). In float32 the cancellation starts long before
the underflow: with a two-sided interval across the bulk the three terms are about 17 times the
result (measured, `explore/loss_mid.py`), and for a narrow interval the factor grows without
bound as the width shrinks.

### 1.2 Derivation

Work in standard units `t = (x - mu) / sigma`. With `phi` the parent density on `[alpha,
beta]`, the score in standard units is

    CRPS / sigma = N / D - W / D^2,
    D = int phi,   N = int |t - z| phi(t) dt,   W = int int_{s < r} (r - s) phi(s) phi(r),

that is `E|X - y| - E|X - X'| / 2` written with the unnormalised density (`E|X - X'| / 2 = W /
D^2`). A target outside `[l, u]` adds its distance to the nearest bound, which is exact for
any distribution supported on `[l, u]`.

**Step 1, orientation.** Mirror the problem (`t -> -t`) so that the interval lies above the
parent median or straddles it. Three regions: `alpha >= 0` (upper), `beta <= 0` (lower,
mirrored to upper), and `alpha < 0 < beta` (middle).

**Step 2, pieces that only decrease.** A piece starts at a point `c >= 0` and runs away from
the median for a width `w` (possibly infinite). In `s = t - c` the parent density is
`phi(c) h(s)` with

    h(s) = exp(-s (a + s / 2)),   a = c >= 0,

so `h` decreases from 1. An upper interval is one piece from `a = alpha`. A middle interval is
split at the median into two pieces from `a = 0`: piece A holds the target, piece B the other
side. With the integrals of a piece

    d = int_0^w h,   m = int_0^w s h(s) ds,   n = int_0^w |s - v| h(s) ds,
    W = int int_{0 < s < r < w} (r - s) h(s) h(r),

(`v` the target's distance from the start of piece A) the middle interval gives, with
non-negative weights only,

    D = d_A + d_B,   N = n_A + v d_B + m_B,   W = W_A + W_B + d_A m_B + d_B m_A.

The common factor `phi(c)` cancels between `N / D` and `W / D^2`.

**Step 3, closed forms divided by M(a).** With the Mills ratio `M(x) = Phibar(x) / phi(x)`,
`T1(x) = 1 / M(x) - x` (positive, `T1(x) ~ 1/x`), and

    r(c, L) = exp(-L (c + L/2)) M(c + L) / M(c)   in (0, 1],

the integrals over `[0, L]` from rate `c` (endpoint `b = c + L`), divided by `M(c)`, are

    d / M(a)       = 1 - r(a, w)
    m / M(a)       = T1(a) - r(a, w) (w + T1(b))
    below / M(a)   = int_0^v (v - s) h = v - T1(a) + r_v T1(z)        (z = a + v)
    above / M(a)   = r_v int_0^u t e^{-t (z + t/2)} dt / M(z)
                   = r_v (T1(z) - r_u (u + T1(b)))                    (u = w - v)
    n = below + above
    W / M(a)^2     = delta(a) sigma2(a) - r_w^2 delta(b) sigma2(b)
                     - r_w (w - (T1(a) - T1(b)))

with `delta(x) sigma2(x) = (T1(x) - T1(sqrt2 x) / sqrt2) sqrt2 M(sqrt2 x) / M(x)`, the
infinite-width pair integral `(sqrt2 M(sqrt2 x) - M(x)) / M(x)^2` written so that its
difference keeps at least 0.29 of its first term (0.234 of 0.798 at 0, `1/(2x)` of `1/x` for
large `x`). Nothing here underflows: `r` is a ratio of two Mills ratios times one
exponential, and `T1` comes from the continued fraction `1 / (x + 2 / (x + 3 / (x + ...)))`,
whose terms are all positive. This is what keeps relative accuracy for `Z` of 1e-30 or far
smaller: `Z` itself is never formed.

**Step 4, short pieces by quadrature.** The closed forms subtract terms of size `T1(a)` to
leave a result of size `w`; where `q = w (a + w/2)` is small they cancel. The loss factor of
`W` was measured against `q` (`explore/loss.py`): at most 1.9 for `q >= 3`, 3.5 for `q >= 2`.
So each integral switches at `Q_SWITCH = 3` (`q_w` for `d, m, W`; `q_v` for `below`; `q_u`
for `above`) to composite 5-point Gauss-Legendre on `[0, L]` (2 panels in float32, 8 in
float64), where the log-derivative of the integrand times the interval is at most `2 q < 6`.
`W` by quadrature uses the change of variables `p = s + r`, `m = r - s`:

    W = int_0^{2w} exp(-p (a + p/4)) (1 - exp(-min(p, 2w - p)^2 / 4)) dp,

whose integrand is non-negative (no cancellation at any width).

**Step 5, T1 in float32.** `T1` from `torch.special.erfcx` loses up to 1.5e-6 in float32 near
`x = 1.8` (the subtraction `1/M - x`). Below `x = 3` float32 uses a Chebyshev series of `T1` of
degree 10 (coefficients from `math.erfc` at 64 nodes); from 3 on the continued fraction with 20
terms. float64 uses `erfcx` below 4 and 40 terms of the fraction above.

**Step 6, targets far from the bulk.** When the target is far past the bulk (closed form
below it), `N / D` is `v` plus a remainder of the size of the spread. Writing it as

    CRPS = dist + sigma rest,   rest = (excess + k m_B) / D - W / D^2,
    excess = n - v d = -T1(a) + r_v (T1(z) + above) + v r_w,

with `dist` the target's distance to the start of the piece in original units, keeps both the
value and the gradient in `sigma` free of a subtraction of terms of size `v` (without it the
float32 gradient in `sigma` of a far target was 0.125 instead of -2.6e-6).

**Step 7, training path.** Every branch is a `torch.where` with both arguments finite; the
target is clamped to the support with `torch.where` (not `clamp`, which passes no gradient at
the bound, so that `dCRPS/dy = -1` at `y = l`); an absent bound is a constant infinite tensor
with no gradient path; `|z|` is a `where` on the side so that the gradient at `y = mu` is that
of one side. The score is clamped at 0 (only rounding can make it negative).

### 1.3 Final formula (for the SPEC §9.5 table)

| Head | Closed form | Centred as |
|---|---|---|
| IndependentTruncatedNormal | `|y - y_c| + sigma (N/D - W/D^2)` over pieces that start at `a >= 0` and decrease (`h = exp(-s(a + s/2))`), the interval split at the parent median when it straddles it; per piece the closed forms in `T1 = 1/M - x` and `r(c, L) = e^{-L(c+L/2)} M(c+L)/M(c)`, divided by `M(a)`, where `q = w(a + w/2) >= 3`, Gauss-Legendre below | no `Z` or `Z^2` is formed; `W` by quadrature as `int e^{-p(a+p/4)}(1 - e^{-min(p,2w-p)^2/4})`; far targets as distance + `sigma` times a remainder of the spread's size |

### 1.4 Measurements

From `results/tn_run.txt` (`measure_tn.py 400`: 400 rows per regime, 10 targets per row for
one-sided bounds, 11 for `[0, 1]`). Targets: a sample, the mode, the quantiles 0.001, 0.5 and
0.999, each bound, and 10 and 1000 standard deviations past each bound (and inside, for a
one-sided bound). "Relative spread" draws `loc ~ N(0, 1)` and `scale = width U(0.5, 1.5)`;
"far tail" puts the bound `|alpha|` scales past `loc`; "narrow interval" gives `[0, 1]` a
`scale` of `1 / width`. The reference is the published form at 80 digits in mpmath with tail
probabilities (`tn_ref.ref`), itself equal to quadrature of the definition on a check grid
("reference vs quadrature: 0.0e+00"). The published float32 error is over its finite values
only. The last column is the head's own `log_prob` in float32 against float64, relative to
`1 + |log_prob|`, for comparison.

| Bounds | Regime | R float64 | P float32 (nf, neg) | published float32 (nf, neg) | log_prob float32 |
|---|---|---|---|---|---|
| `low=0` | inside, scale ~ 1 | 4.3e-14 | 1.1e-06 (0, 0) | 4.9e-01 (20, 0) | 1.1e-06 |
| `low=0` | relative spread 0.01 | 1.3e-14 | 1.1e-06 (0, 0) | 1.1e+02 (2000, 0) | 5.7e-03 |
| `low=0` | relative spread 0.0001 | 2.3e-15 | 1.2e-06 (0, 0) | 5.5e-07 (1940, 0) | 2.5e+00 |
| `low=0` | relative spread 1e-06 | 2.1e-15 | 7.5e-07 (0, 0) | 5.3e-07 (1970, 0) | 2.2e+00 |
| `low=0` | far tail, |alpha| = 3 | 4.5e-14 | 1.1e-06 (0, 0) | 2.4e-01 (0, 0) | 1.8e-06 |
| `low=0` | far tail, |alpha| = 10 | 2.1e-15 | 1.1e-06 (0, 0) | nan (4000, 0) | 1.4e-05 |
| `low=0` | far tail, |alpha| = 30 | 2.6e-15 | 8.9e-07 (0, 0) | nan (4000, 0) | 8.4e-05 |
| `low=0` | far tail, |alpha| = 100 | 2.4e-15 | 9.1e-07 (0, 0) | nan (4000, 0) | 1.1e-03 |
| `low=0` | far tail, |alpha| = 1000 | 2.4e-15 | 1.1e-06 (0, 0) | nan (4000, 0) | 7.0e-02 |
| `low=0` | far tail, |alpha| = 10000 | 2.7e-15 | 9.2e-07 (0, 0) | nan (4000, 0) | 1.1e+01 |
| `high=0` | inside, scale ~ 1 | 3.2e-14 | 1.5e-06 (0, 0) | 1.9e+02 (20, 8) | 1.4e-06 |
| `high=0` | relative spread 0.01 | 2.7e-14 | 1.3e-06 (0, 0) | 5.5e-02 (1830, 0) | 1.1e-02 |
| `high=0` | relative spread 0.0001 | 2.3e-15 | 9.1e-07 (0, 0) | 6.6e-07 (2060, 0) | 2.4e+00 |
| `high=0` | relative spread 1e-06 | 2.4e-15 | 6.3e-07 (0, 0) | 4.7e-07 (2030, 0) | 1.3e+00 |
| `high=0` | far tail, |alpha| = 3 | 4.5e-14 | 1.1e-06 (0, 0) | 6.6e-02 (0, 0) | 1.8e-06 |
| `high=0` | far tail, |alpha| = 10 | 2.1e-15 | 1.4e-06 (0, 0) | nan (4000, 0) | 1.6e-05 |
| `high=0` | far tail, |alpha| = 30 | 2.6e-15 | 8.9e-07 (0, 0) | nan (4000, 0) | 7.2e-05 |
| `high=0` | far tail, |alpha| = 100 | 2.2e-15 | 1.0e-06 (0, 0) | nan (4000, 0) | 1.1e-03 |
| `high=0` | far tail, |alpha| = 1000 | 2.4e-15 | 8.7e-07 (0, 0) | nan (4000, 0) | 7.0e-02 |
| `high=0` | far tail, |alpha| = 10000 | 2.7e-15 | 7.8e-07 (0, 0) | nan (4000, 0) | 1.1e+01 |
| `[0, 1]` | inside, scale ~ 1 | 2.5e-14 | 9.9e-07 (0, 0) | 1.5e+02 (11, 0) | 1.6e-06 |
| `[0, 1]` | relative spread 0.01 | 1.6e-14 | 1.1e-06 (0, 0) | 1.3e+02 (2783, 0) | 3.3e-03 |
| `[0, 1]` | relative spread 0.0001 | 2.3e-15 | 1.2e-06 (0, 0) | 5.5e-07 (2772, 0) | 1.6e+00 |
| `[0, 1]` | relative spread 1e-06 | 2.1e-15 | 7.5e-07 (0, 0) | 5.3e-07 (2849, 0) | 9.7e-01 |
| `[0, 1]` | far tail, |alpha| = 3 | 4.8e-14 | 1.5e-06 (0, 0) | 1.3e+02 (0, 98) | 4.3e-06 |
| `[0, 1]` | far tail, |alpha| = 10 | 2.7e-15 | 1.2e-06 (0, 0) | nan (4400, 0) | 1.6e-05 |
| `[0, 1]` | far tail, |alpha| = 30 | 2.6e-15 | 1.1e-06 (0, 0) | nan (4400, 0) | 6.9e-05 |
| `[0, 1]` | far tail, |alpha| = 100 | 1.9e-15 | 9.2e-07 (0, 0) | nan (4400, 0) | 8.3e-04 |
| `[0, 1]` | far tail, |alpha| = 1000 | 2.1e-15 | 9.3e-07 (0, 0) | nan (4400, 0) | 7.2e-02 |
| `[0, 1]` | far tail, |alpha| = 10000 | 2.7e-15 | 9.1e-07 (0, 0) | nan (4400, 0) | 8.9e+00 |
| `[0, 1]` | narrow interval, width/scale 0.01 | 2.0e-15 | 9.6e-07 (0, 0) | 9.7e+05 (33, 1269) | 5.9e-05 |
| `[0, 1]` | narrow interval, width/scale 0.0001 | 1.5e-15 | 9.2e-07 (0, 0) | 3.8e+10 (308, 1868) | 9.8e-03 |
| `[0, 1]` | narrow interval, width/scale 1e-06 | 1.8e-15 | 9.2e-07 (0, 0) | 2.3e+14 (1111, 1452) | 6.1e-01 |

| Bounds | Regime | grads nf f32/f64 | grads f32 vs f64 | dy f64 vs 2F-1 | dy f32 vs 2F-1 |
|---|---|---|---|---|---|
| `low=0` | inside, scale ~ 1 | 0/0 | 1.7e-04 | 4.0e-15 | 3.2e-07 |
| `low=0` | relative spread 0.01 | 0/0 | 1.9e-04 | 3.3e-15 | 4.4e-07 |
| `low=0` | relative spread 0.0001 | 0/0 | 2.2e-04 | 4.1e-15 | 2.4e-07 |
| `low=0` | relative spread 1e-06 | 0/0 | 1.5e-04 | 4.0e-15 | 2.1e-07 |
| `low=0` | far tail, |alpha| = 3 | 0/0 | 2.3e-04 | 3.6e-15 | 3.8e-07 |
| `low=0` | far tail, |alpha| = 10 | 0/0 | 2.0e-04 | 7.8e-16 | 3.8e-07 |
| `low=0` | far tail, |alpha| = 30 | 0/0 | 2.5e-04 | 1.0e-15 | 3.8e-07 |
| `low=0` | far tail, |alpha| = 100 | 0/0 | 2.3e-04 | 8.9e-16 | 3.3e-07 |
| `low=0` | far tail, |alpha| = 1000 | 0/0 | 2.1e-04 | 8.9e-16 | 3.2e-07 |
| `low=0` | far tail, |alpha| = 10000 | 0/0 | 1.9e-04 | 8.9e-16 | 2.3e-07 |
| `high=0` | inside, scale ~ 1 | 0/0 | 1.7e-04 | 4.0e-15 | 2.7e-07 |
| `high=0` | relative spread 0.01 | 0/0 | 2.0e-04 | 4.6e-15 | 3.2e-07 |
| `high=0` | relative spread 0.0001 | 0/0 | 1.6e-04 | 3.3e-15 | 3.1e-07 |
| `high=0` | relative spread 1e-06 | 0/0 | 1.7e-04 | 3.7e-15 | 2.6e-07 |
| `high=0` | far tail, |alpha| = 3 | 0/0 | 2.3e-04 | 3.6e-15 | 3.8e-07 |
| `high=0` | far tail, |alpha| = 10 | 0/0 | 2.0e-04 | 5.6e-16 | 3.8e-07 |
| `high=0` | far tail, |alpha| = 30 | 0/0 | 2.5e-04 | 5.6e-16 | 3.8e-07 |
| `high=0` | far tail, |alpha| = 100 | 0/0 | 2.3e-04 | 7.8e-16 | 3.3e-07 |
| `high=0` | far tail, |alpha| = 1000 | 0/0 | 2.1e-04 | 8.9e-16 | 2.8e-07 |
| `high=0` | far tail, |alpha| = 10000 | 0/0 | 1.9e-04 | 6.7e-16 | 2.1e-07 |
| `[0, 1]` | inside, scale ~ 1 | 0/0 | 1.8e-04 | 4.9e-15 | 3.6e-07 |
| `[0, 1]` | relative spread 0.01 | 0/0 | 1.9e-04 | 3.3e-15 | 4.4e-07 |
| `[0, 1]` | relative spread 0.0001 | 0/0 | 2.2e-04 | 2.6e-15 | 2.4e-07 |
| `[0, 1]` | relative spread 1e-06 | 0/0 | 1.5e-04 | 4.0e-15 | 2.1e-07 |
| `[0, 1]` | far tail, |alpha| = 3 | 0/0 | 2.4e-04 | 3.3e-15 | 3.6e-07 |
| `[0, 1]` | far tail, |alpha| = 10 | 0/0 | 2.1e-04 | 6.7e-16 | 3.8e-07 |
| `[0, 1]` | far tail, |alpha| = 30 | 0/0 | 1.8e-04 | 7.8e-16 | 3.5e-07 |
| `[0, 1]` | far tail, |alpha| = 100 | 0/0 | 2.7e-04 | 7.8e-16 | 3.8e-07 |
| `[0, 1]` | far tail, |alpha| = 1000 | 0/0 | 2.1e-04 | 1.0e-15 | 2.6e-07 |
| `[0, 1]` | far tail, |alpha| = 10000 | 0/0 | 1.8e-04 | 1.0e-15 | 1.8e-07 |
| `[0, 1]` | narrow interval, width/scale 0.01 | 0/0 | 1.7e-04 | 6.7e-16 | 3.2e-07 |
| `[0, 1]` | narrow interval, width/scale 0.0001 | 0/0 | 2.1e-04 | 6.7e-16 | 3.6e-07 |
| `[0, 1]` | narrow interval, width/scale 1e-06 | 0/0 | 2.5e-04 | 5.6e-16 | 3.8e-07 |

Gradient columns: rows with a non-finite gradient in float32 / float64; the largest error of
the float32 gradients (in `loc`, `scale`, `y`) against float64, relative to `max(|g|, 1e-3)`;
`dCRPS/dy` against `2F(y) - 1` from mpmath, absolute.

T1 alone (the one special function of the form), against mpmath on a grid of 15000 points in
`[0, 19.5]` and 1000 points to `1.8e14`: float32 relative error 1.3e-7 (largest at
`x = 2.909`, the Chebyshev range), float64 7.5e-15 (largest at `x = 3.554`, `erfcx` range;
2.2e-16 from 4 on).

Extremes beyond the regimes (`explore/extremes.py`, float32 and float64, targets at the
bound, just inside, and inside the bulk; relative error against `tn_ref.ref`):

| Case | float32 | float64 |
|---|---|---|
| far tail `low=0`, `alpha` = 1e4 to 1e18 | at most 6.8e-7, gradients finite | at most 1.1e-15 to 1e15; 6.6e-10 at 1e18 |
| `[0, 1]`, width/scale 1e-6 to 1e-12, across or above the median | at most 3.5e-7, gradients finite | at most 5.6e-16 |
| `[0, 1]`, width/scale 1e-14 | 3.1e-2, gradients non-finite | 3.4e-16 |
| standard distances of 1e30 (`loc = -1e30`, or `scale = 1e-30`; a one-off check, not in the script) | non-finite gradients, errors to 1 | not measured |

Cost (`C`, float32, 4000 elements, one thread, median of 50). The machine was not idle;
two runs of the same script gave different absolute times but the same ratios, so both are
shown (the second is the one in `results/tn_run.txt`):

| Bounds | nll | crps | ratio | first run: nll, crps, ratio |
|---|---|---|---|---|
| `low=0` | 0.468 ms | 5.219 ms | 11.1 | 0.633 ms, 8.252 ms, 13.0 |
| `high=0` | 0.456 ms | 4.801 ms | 10.5 | 0.699 ms, 8.536 ms, 12.2 |
| `[0, 1]` | 2.212 ms | 4.804 ms | 2.2 | 3.947 ms, 8.590 ms, 2.2 |

The time goes to the quadrature tensors (`[4000, K]`, `K` = 10 nodes per integral in float32,
for `d`, `m`, below, above and two halves of `W`, in both pieces), evaluated for every element
because the switch is a `where`, not a gather.

Summary: R at most 4.8e-14; P at most 1.5e-6 in every regime, with no non-finite or negative
value; the published form in float32 is off by 0.24 to 190 inside the bulk and at `alpha = 3`,
NaN for every row from `alpha = 10` on, and off by up to 2.3e14 with 1452 negative scores for
narrow intervals.

### 1.5 Open issues

**Q1. Cost, 10.5 to 13 times `nll` for one bound, 2.2 times for two.**
(A) accept it: 5 to 8.5 ms for 4000 elements on one thread, in a training path where the
network usually costs more; (B) fewer panels in float64 (8 now; 2 already in float32,
measured with no loss of accuracy), not measured; (C) evaluate the quadrature only for the
elements that need it, which needs boolean indexing whose output shape depends on the
data; not measured and not proposed. Recommendation: A, and B measured before the implementation.

**Q2. Where T1 and its float32 Chebyshev table live.** (A) `_math.py`, as a special function
with its row in the "Special functions" table of `CATALOG.md` (float32 1.3e-7, float64
7.5e-15, measured above) and its test in `tests/test_accuracy_claims.py`; (B) private to
`truncated_normal.py`. Recommendation: A.

**Q3. Switch points.** `Q_SWITCH = 3` comes from the loss factor of the closed `W` (1.9 at
`q = 3`, 3.5 at `q = 2`, `explore/loss.py`); the quadrature with 2 panels in float32 holds the
P column above at `q < 3`. A lower switch saves no time (the quadrature runs everywhere).
Recommendation: keep 3 and 2/8 panels.

**Q4. The head's `log_prob` in float32.** Measured alongside: 2.5 at relative spread 1e-4 and
11 at `alpha = 1e4`, against 1.5e-6 for the new CRPS. Out of scope of this record; the same
pieces give, above the median, `log Z = log phi(a) + log M(a) + log1p(-r(a, w))` without
forming `Z`. Recommendation: a separate fix, after this one.

**Q5. Narrow intervals below width/scale 1e-12 in float32.** `W ~ w^3` underflows. (A)
document the limit; (B) compute every short piece in units of its width (`d / w`,
`m / w^2`, `n / w^2`, `W / w^3`), not prototyped. Recommendation: A; such an interval is a point mass to float32
precision.

### 1.6 What could not be made accurate

- float32 with width/scale below about 1e-12 (error 3e-2 and non-finite gradients at
  1e-14; Q5).
- Standardised distances near 1e30 (`|loc - bound| / scale` or `|y - loc| / scale`): the
  value is not accurate (relative errors of 1 and more in a one-off float32 check) and
  gradients are not finite in float32. Distances up to 1e18
  (float32) were measured accurate.
- The published form cannot be made accurate in float32 by rewriting its terms alone: its
  terms are of size `1 / Z` and `1 / Z^2`; the centred form replaces it entirely.

---

## 2. IndependentSkewStudentT

### 2.1 Published form

The head is the two-piece (Fernandez and Steel) Student's t with fixed `df = nu`: with
`gamma` = `asymmetry`, `S = gamma + 1/gamma` and `t_nu` the standard Student's t density,
the standardised density is `(2 / S) t_nu(z / gamma)` for `z >= 0` and `(2 / S) t_nu(gamma z)`
for `z < 0`; `p = P(Z < 0) = 1 / (1 + gamma^2)`.

I know of no published closed-form CRPS of this distribution. scoringRules has the two-piece
normal (`crps_2pnorm`) and the generalised truncated/censored t (`crps_gtct`), whose
composition gives the "naive" form of 2.2 below; I report it as the analogue to compare with,
not as a published formula. The Student's t score it uses is that of Jordan, Krueger and Lerch
(2019), doi:10.18637/jss.v090.i12:

    CRPS_t(x) = x (2 T(x) - 1) + 2 t(x) (nu + x^2) / (nu - 1)
                - 2 sqrt(nu) B(1/2, nu - 1/2) / ((nu - 1) B(1/2, nu/2)^2),

finite for `nu > 1`.

### 2.2 Derivation

**Step 1, representation.** `Z = -|T| / gamma` with probability `p` and `Z = gamma |T|` with
probability `1 - p`, `T` a standard Student's t. Write `m = E|T| = K1` and `g = E|T - T'| / 2`;
`K0 = CRPS_t(0) = m - g`, so `g = K1 - K0`. Both are `crps_constants(df)` of `student_t.py`.

**Step 2, the folded t.** For `H = |T|` and `x >= 0`, splitting on the sign of `T` and using the
symmetry of `T`: `E|H - x| = 2 E|T - x| - x - m` and `E|H - H'| = 4 g - 2 m`.

**Step 3, the two pieces.** For `z >= 0` (target on the right; mirror for `z < 0`):

    E|Z - z| = p (m / gamma + z) + (1 - p) gamma E|H - z / gamma|,
    E|Z - Z'| = p^2 E|H - H'| / gamma + (1 - p)^2 gamma E|H - H'|
                + 2 p (1 - p) (gamma + 1/gamma) m.

With `CRPS = E|Z - z| - E|Z - Z'| / 2`, Steps 1 and 2 and the identities `(1 - p) gamma =
gamma^2 / S`, `p / gamma = 1 / (gamma^2 S)` and `p (1 - p) S = gamma p` simplify to

    CRPS(z) = (2p - 1) z + (2 gamma^2 / S) CRPS_t(z / gamma) + 2 (1/gamma^2 - 1) K0 / S

for `z >= 0`, and `gamma -> 1/gamma`, `2p - 1 -> 1 - 2p`, `z -> -z` for `z < 0`. This is the
"naive" form (`skt_forms.naive`), measured to 6.8e-14 in float64 against quadrature.

**Step 4, centring (design 0011 D4).** The Student's t score is centred as in `student_t.py`:
`CRPS_t(x) = x (2T(x) - 1) + K1 expm1(-(nu - 1)/2 log1p(x^2 / nu)) + K0` (the middle term is
`2 t(x) (nu + x^2) / (nu - 1) - K1`, of the size of the result). Substituting, and with `F` the
cdf of `Z`, `2F(z) - 1 = (2p - 1) + 2 (1 - p) (2T(z/gamma) - 1)` for `z >= 0`, the terms in
`z` collect into `z (2F(z) - 1)` and the constants into the score at the mode:

    CRPS = (y - mu) (2F(y) - 1)
           + sigma [ 2 s w K1 expm1(-(nu - 1)/2 log1p(x^2 / nu))
                     + 2 K0 (p^2 / gamma + (1 - p)^2 gamma) ],

where, on the target's side, `s = gamma`, `w = 1 - p`, `x = z / gamma` (right) or `s = 1/gamma`,
`w = p`, `x = gamma z` (left). `C0 = 2 K0 (p^2/gamma + (1 - p)^2 gamma)` is the score at
`y = mu`, a sum of positive terms; the `expm1` term is at most 0 and bounded by `2 s w K1`; the
first term grows like `|y - mu|` and is the only one that does. At `gamma = 1` (`p = 1/2`,
`s = 1`, `w = 1/2`) it is the `IndependentStudentT` form term by term.

**Step 5, numerics.** `p` and `1 - p` from `softplus` of `2 log gamma`; `s w` and the weights
of `C0` as exponentials of sums of logs; `2p - 1 = -tanh(log gamma)`; `2T(|x|) - 1` from the
series `2 c |x| (1 - (nu+1) x^2 / (6 nu))` below `|x| = 1e-3` (as in `student_t.py`) and from
`1 - 2 exp(standard_log_tail(|x|))` above. `standard_log_tail` (the Chebyshev form of design
0021) is used instead of `standard_tail` because, below `df = 10`, `standard_tail` takes the
betainc series, which is 20 times slower here and up to three times less accurate in float32
(largest absolute error of the tail on 200000 points, `explore/tail_accuracy.py`: 1.8e-7 against 1.0e-7 at `df = 1.5`, 3.8e-7 against 1.0e-7 at `df = 3`, equal at `df = 30`). The
first term is `(y - mu)` times `2F - 1` with its sign, not `|y - mu| |2F - 1|`, so that
`dCRPS/dy = 2F - 1` also at `y = mu`. The result is clamped at 0.

**Step 6, `df <= 1`.** `K1 = E|T|` is infinite for `nu <= 1`, and so is the score of the
two-piece t, whatever `gamma`. `IndependentStudentT` (which keeps `gamma = 1`) has a finite
score for `nu > 1/2` through the continuation of `crps_constants`; the two-piece form needs
`K1` on its own (the weight `2 s w` of the `expm1` term is not the symmetric `1`), so the
continuation does not carry over without a new derivation (see 2.5). Proposed check, in
`crps` before any tensor work, worded like the one in `student_t.py`:

    ValueError: the CRPS of IndependentSkewStudentT needs df > 1, where the mean exists;
    got df=1.0. Use df > 1, or train with kleros.losses.NLLLoss(head)

### 2.3 Final formula (for the SPEC §9.5 table)

| Head | Closed form | Centred as |
|---|---|---|
| IndependentSkewStudentT (`df > 1`) | `(y - mu)(2F(y) - 1) + sigma [2 s w K1 expm1(-(nu-1)/2 log1p(x^2/nu)) + 2 K0 (p^2/gamma + (1-p)^2 gamma)]`, `p = 1/(1+gamma^2)`; on the target's side `s, w, x` = `gamma, 1-p, z/gamma` (right) or `1/gamma, p, gamma z` (left) | as `IndependentStudentT`: `expm1`/`log1p` for the density term, the constants collected into the positive score at the mode; `2T(|x|) - 1` from its series below `1e-3` |

### 2.4 Measurements

From `results/skt_run.txt` (`measure_skt.py 2000 25`: 2000 rows per regime, 9 targets per
row: a sample, `loc` (the mode), the quantiles 0.001, 0.5 and 0.999, and `loc` plus or minus
10 and 1000 spreads, the spread being `scale (gamma + 1/gamma) / 2`). `gamma` is log-uniform
on `[0.1, 10]` except in the two fixed rows. P is float32 against float64 of the same form on
the same float32 inputs (R shows float64 itself is at most 5e-14 from the reference). R uses
the first 25 rows (225 points) of the first three regimes, against mpmath quadrature of the
definition at 30 digits.

**I, `asymmetry = 1` against `IndependentStudentT.crps`, float64** (4001 points, `z` on
`[-50, 50]` and logarithmically from 1e-8 to 1e6 on both sides, random `loc` and `scale`):
largest relative difference 2.7e-15 (df 1.5), 4.8e-15 (df 3), 0.0 (df 30). Before the switch
to `standard_log_tail` (Step 5) the two were bit-identical; the difference is that of the two
tail functions.

**Error for `df <= 1`**, as raised by `check_df(1.0)`:
`the CRPS of IndependentSkewStudentT needs df > 1, where the mean exists; got df=1.0. Use df > 1, or train with kleros.losses.NLLLoss(head)`.

| df | Regime | R float64 (points) | P float32 (nf, neg) | naive float32 (nf, neg) | log_prob float32 |
|---|---|---|---|---|---|
| 1.5 | gamma in [0.1, 10], scale ~ 1 | 1.6e-14 (225) | 1.3e-06 (0, 0) | 3.4e-06 (0, 0) | 1.6e-07 |
| 1.5 | gamma = 0.1, scale ~ 1 | 1.7e-14 (225) | 9.3e-07 (0, 0) | 3.2e-06 (0, 0) | 1.2e-07 |
| 1.5 | gamma = 10, scale ~ 1 | 1.8e-14 (225) | 9.2e-07 (0, 0) | 3.0e-06 (0, 0) | 1.5e-07 |
| 1.5 | relative spread 0.01 | - | 1.2e-06 (0, 0) | 3.8e-06 (0, 0) | 6.7e-07 |
| 1.5 | relative spread 0.0001 | - | 1.1e-06 (0, 0) | 3.7e-06 (0, 0) | 1.3e-06 |
| 1.5 | relative spread 1e-06 | - | 1.4e-06 (0, 0) | 3.6e-06 (0, 0) | 1.5e-06 |
| 1.5 | loc 250000, scale ~ 0.5 | - | 1.2e-06 (0, 0) | 3.3e-06 (0, 0) | 2.1e-07 |
| 3.0 | gamma in [0.1, 10], scale ~ 1 | 2.1e-14 (225) | 1.4e-06 (0, 0) | 3.0e-06 (0, 0) | 1.5e-07 |
| 3.0 | gamma = 0.1, scale ~ 1 | 2.2e-14 (225) | 1.3e-06 (0, 0) | 3.1e-06 (0, 0) | 1.2e-07 |
| 3.0 | gamma = 10, scale ~ 1 | 2.3e-14 (225) | 1.6e-06 (0, 0) | 3.3e-06 (0, 0) | 1.5e-07 |
| 3.0 | relative spread 0.01 | - | 1.4e-06 (0, 0) | 3.1e-06 (0, 0) | 5.8e-07 |
| 3.0 | relative spread 0.0001 | - | 1.6e-06 (0, 0) | 3.8e-06 (0, 0) | 1.3e-06 |
| 3.0 | relative spread 1e-06 | - | 1.4e-06 (0, 0) | 3.6e-06 (0, 0) | 1.1e-06 |
| 3.0 | loc 250000, scale ~ 0.5 | - | 1.4e-06 (0, 0) | 3.5e-06 (0, 0) | 2.0e-07 |
| 30.0 | gamma in [0.1, 10], scale ~ 1 | 3.6e-14 (225) | 1.7e-06 (0, 0) | 1.0e-05 (0, 0) | 2.4e-07 |
| 30.0 | gamma = 0.1, scale ~ 1 | 5.0e-14 (225) | 1.8e-06 (0, 0) | 8.9e-06 (0, 0) | 1.8e-07 |
| 30.0 | gamma = 10, scale ~ 1 | 5.0e-14 (225) | 1.9e-06 (0, 0) | 9.5e-06 (0, 0) | 1.6e-07 |
| 30.0 | relative spread 0.01 | - | 1.5e-06 (0, 0) | 1.0e-05 (0, 0) | 1.1e-06 |
| 30.0 | relative spread 0.0001 | - | 1.6e-06 (0, 0) | 9.8e-06 (0, 0) | 7.8e-07 |
| 30.0 | relative spread 1e-06 | - | 2.0e-06 (0, 0) | 1.0e-05 (0, 0) | 2.1e-06 |
| 30.0 | loc 250000, scale ~ 0.5 | - | 1.8e-06 (0, 0) | 9.4e-06 (0, 0) | 2.4e-07 |

| df | Regime | grads nf f32/f64 | grads f32 vs f64 (loc, scale, asymmetry, y) | dy f64 vs 2F-1 | dy f32 vs 2F-1 |
|---|---|---|---|---|---|
| 1.5 | gamma in [0.1, 10], scale ~ 1 | 0/0 | 4.1e-04, 6.7e-04, 3.0e-04, 4.1e-04 | 5.0e-14 | 4.1e-07 |
| 1.5 | gamma = 0.1, scale ~ 1 | 0/0 | 2.7e-04, 1.2e-04, 1.0e-03, 2.7e-04 | 5.0e-14 | 3.0e-07 |
| 1.5 | gamma = 10, scale ~ 1 | 0/0 | 2.3e-04, 2.7e-04, 9.5e-05, 2.3e-04 | 5.0e-14 | 3.4e-07 |
| 1.5 | relative spread 0.01 | 0/0 | 3.0e-04, 3.7e-04, 1.1e-04, 3.0e-04 | 5.0e-14 | 4.0e-07 |
| 1.5 | relative spread 0.0001 | 0/0 | 3.5e-04, 1.1e-03, 7.6e-05, 3.5e-04 | 4.9e-14 | 4.0e-07 |
| 1.5 | relative spread 1e-06 | 0/0 | 3.9e-04, 2.6e-04, 5.0e-06, 3.9e-04 | 4.9e-14 | 4.3e-07 |
| 1.5 | loc 250000, scale ~ 0.5 | 0/0 | 3.6e-04, 9.8e-05, 6.8e-04, 3.6e-04 | 4.9e-14 | 3.6e-07 |
| 3.0 | gamma in [0.1, 10], scale ~ 1 | 0/0 | 3.6e-04, 5.3e-04, 1.4e-04, 3.6e-04 | 5.2e-14 | 3.8e-07 |
| 3.0 | gamma = 0.1, scale ~ 1 | 0/0 | 2.7e-04, 7.8e-04, 1.7e-03, 2.7e-04 | 5.2e-14 | 3.8e-07 |
| 3.0 | gamma = 10, scale ~ 1 | 0/0 | 2.7e-04, 8.4e-04, 1.1e-04, 2.7e-04 | 5.3e-14 | 3.2e-07 |
| 3.0 | relative spread 0.01 | 0/0 | 3.8e-04, 1.2e-04, 1.6e-04, 3.8e-04 | 5.3e-14 | 4.1e-07 |
| 3.0 | relative spread 0.0001 | 0/0 | 3.6e-04, 5.2e-05, 7.6e-05, 3.6e-04 | 5.2e-14 | 4.0e-07 |
| 3.0 | relative spread 1e-06 | 0/0 | 3.7e-04, 1.1e-04, 5.0e-06, 3.7e-04 | 5.2e-14 | 4.3e-07 |
| 3.0 | loc 250000, scale ~ 0.5 | 0/0 | 3.1e-04, 7.4e-05, 2.2e-04, 3.1e-04 | 5.3e-14 | 3.7e-07 |
| 30.0 | gamma in [0.1, 10], scale ~ 1 | 0/0 | 4.0e-04, 4.1e-05, 2.4e-04, 4.0e-04 | 4.4e-14 | 5.1e-07 |
| 30.0 | gamma = 0.1, scale ~ 1 | 0/0 | 3.2e-04, 1.3e-03, 5.2e-05, 3.2e-04 | 4.4e-14 | 4.6e-07 |
| 30.0 | gamma = 10, scale ~ 1 | 0/0 | 3.1e-04, 3.4e-04, 1.2e-04, 3.1e-04 | 4.5e-14 | 4.7e-07 |
| 30.0 | relative spread 0.01 | 0/0 | 4.3e-04, 3.4e-04, 2.1e-04, 4.3e-04 | 4.4e-14 | 5.7e-07 |
| 30.0 | relative spread 0.0001 | 0/0 | 3.3e-04, 6.7e-05, 9.1e-05, 3.3e-04 | 4.4e-14 | 4.7e-07 |
| 30.0 | relative spread 1e-06 | 0/0 | 4.4e-04, 9.3e-05, 4.8e-06, 4.4e-04 | 4.4e-14 | 5.2e-07 |
| 30.0 | loc 250000, scale ~ 0.5 | 0/0 | 3.8e-04, 2.8e-04, 1.8e-04, 3.8e-04 | 4.4e-14 | 4.2e-07 |

Gradient columns: rows with a non-finite gradient in float32 / float64; the float32 gradient
against float64 relative to `max(|g|, 1e-3)` (so the largest values, 1e-3 to 1.7e-3, are
absolute errors of about 1.7e-6 where the gradient is near 1e-3); `dCRPS/dy` against
`2F(y) - 1` from the head's float64 `cdf`, absolute.

Cost (`C`, float32, 4000 elements, one thread, median of 50):

| df | nll | crps (this form) | ratio | `IndependentStudentT.crps` |
|---|---|---|---|---|
| 1.5 | 0.190 ms | 0.671 ms | 3.5 | 12.638 ms |
| 3 | 0.184 ms | 0.661 ms | 3.6 | 12.279 ms |
| 30 | 0.188 ms | 0.697 ms | 3.7 | 0.494 ms |

Summary: R at most 5.0e-14; P at most 2.0e-6 over every regime and df, with no non-finite or
negative value; the naive two-piece form in float32 is at most 1.0e-5 off (no regime here
makes it fail; the centred form gains a factor 2 to 6), and no gradient is non-finite.

### 2.5 Open issues

**Q1. `df` in `(1/2, 1]`.** `IndependentStudentT` has a finite score down to `df > 1/2`. The
two-piece score with the same `crps_constants` continuation matched quadrature at `df = 0.8`
(2.8e-15, one-off check) and to 1.5e-7 at `df = 0.6`, which may be the quadrature near the
pole at 1/2; not derived. With `df <= 1`, `K1 = E|T|` is infinite; `IndependentStudentT` uses an analytic
continuation of `K1` and `K0` there, and whether that continuation carries over to the
two-piece form (where `K1` is weighted by `2 s w`, not 1) is not derived here. (A) `df > 1` as decided, with the error
of 2.2; (B) derive the continuation for `gamma != 1` in a later record. Recommendation: A now.

**Q2. `standard_log_tail` instead of `standard_tail`.** This form takes the tail from the
Chebyshev form of design 0021, about 19 times faster than `IndependentStudentT.crps` at `df` 1.5
and 3 (0.67 against 12.6 ms) and more accurate in float32. It moves the `gamma = 1` identity from
bit-identical to 4.8e-15. (A) keep it here; (B) use `standard_tail` for an identical score;
(C) also switch `IndependentStudentT.crps` (outside this record; it would need its own
measurement). Recommendation: A, and C noted for a separate change.

**Q3. Where `crps_constants` comes from.** The form needs `K1` and `K0` of the Student's t
exactly as `student_t.py` computes them; importing them keeps one definition. Recommendation:
import them, as the prototype does.

### 2.6 What could not be made accurate

Nothing measured here. Not measured: `asymmetry` outside `[0.1, 10]` (a one-off check at 1e-6
and 1e6 gave finite values, but non-finite gradients for targets at 1e30 standard units and
for `asymmetry` 1e-30 or 1e30), and `df` above 30 (the Chebyshev tail covers df up to about
1900 in float32 and 270 in float64; above, `standard_log_tail` falls back to Hill's transform in float32 and the incomplete beta function in float64).
