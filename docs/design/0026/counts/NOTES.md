# CRPS of the Poisson and negative binomial heads (draft for design 0026)

Research notes for `IndependentPoisson` and `IndependentNegativeBinomial` (NB2: mean
`rate` = mu, shape `concentration` = r, variance mu + mu^2 / r). Nothing in the repository
was changed.

Files in this folder:

- `forms.py`: the centred forms as plain functions of the distribution parameters and `y`
  (`crps_poisson`, `crps_nb`, and their pieces `poisson_pieces`, `nb_pieces`,
  `poisson_spread`, `nb_spread`), the published forms (`crps_poisson_published`,
  `crps_nb_published`), the two zero-inflated compositions (`crps_zi_brief`,
  `crps_zi_centred`), and a where-based `phi_ratio` used to isolate a library bug (section 6).
- `ref.py`: references at 30 to 60 digits (mpmath): the definition summed term by term,
  the closed forms with high-precision special functions, D and S0.
- `proto.py`: the measurements R, P, G, C, Z. Run
  `python proto.py` (all parts, about 50 s;
  or name parts: `proto.py P G`). Output: `output.txt` (the tables below are copied from
  it), `results.json` (worst rows).
- `t12.py` / `out_finite.txt`: finiteness of value and gradients on 480 extreme inputs
  (mu up to 1e8, y up to 3e9, both dtypes): 0 non-finite.
- `t*.py`, `probe_*.py`: scratch probes cited where used.

Notation: `n = floor(y)`, `F(n)` the cdf, `Q(n) = 1 - F(n)`, `f(n)` the mass function,
`mu = E X`, `D = E|X - X'| / 2` (half the mean difference), `S0 = E min(X, X') = mu - D`
(the score at `y = 0`), `eps` the unit roundoff.

## 1. Shared derivation

**E|X - y| for a distribution on the non-negative integers.** For real `y >= 0`, with
`M(n) = sum_{k <= n} k f(k)`,

    E|X - y| = E(y - X) 1{X <= n} + E(X - y) 1{X > n}
             = y (2F(n) - 1) + mu - 2 M(n).

Both families have `k f(k) = mu g(k - 1)` for a related mass function `g`:

- Poisson: `k f(k) = lam f(k - 1)`, so `M(n) = lam F(n - 1) = lam (F(n) - f(n))`.
- NB2 with `p = r / (r + mu)`, `q = 1 - p`: `k f(k) = mu f_{r+1}(k - 1)`, where `f_{r+1}`
  is the NB mass function with shape `r + 1` and the same `p` (the ratio of the two is
  `r q / p = mu`). So `M(n) = mu G(n)`, `G(n) = F_{r+1}(n - 1) = I_p(r + 1, n)`.
  Write `fr(n) = (1 + n / r) f(n) = f_{r+1}(n) / p`; then `G(n) = F(n) - fr(n)`
  (checked against the definition at 60 digits, R1).

Hence, with `fr = f` for the Poisson,

    E|X - y| = (y - mu)(2F(n) - 1) + 2 mu fr(n).

For `y < 0`, `E|X - y| = mu - y`. The CRPS is `E|X - y| - D`.

**Two exact forms.** Using `mu = D + S0`:

- Form A (around the mean): `CRPS = (y - mu)(2F(n) - 1) + 2 mu fr(n) - D`.
- Form B (around 0): `CRPS = S0 + r_b`, `r_b = -y + 2y F(n) - 2 mu G(n)`
  (`= 2 E(y - X)+ - y`). At `y = 0` it is `S0` with nothing to cancel.

Form A has terms of size `D` near the mean, where the score is of size `D`. It cancels
where `S0 << D`, that is for small means (`S0 = O(mu^2)` while `D = O(mu)`). Form B is
used where `S0 <= D` (`D >= mu / 2`); for the Poisson this is `lam <= 1`
(`i0e(2) + i1e(2) = 0.524`). For `y < 0` both reduce to `S0 - y`.

`2F(n) - 1` is formed as `2F - 1` where `F <= 1/2` and `1 - 2Q` above, with `F = G + fr`
and `Q = Gc - fr` from the pair `(G, Gc = 1 - G)` of the incomplete gamma or beta
function, so that the upper tail keeps its relative accuracy.

The derivative in `y` is `2F(n) - 1` (G2), which the forms give without a `where` on `y`.

**E|X| and E|X - X'|.** `E|X| = mu` for both heads. `E|X - X'| = 2D`, with `D` in the
centred forms of sections 2.2 and 3.2. `S0 = mu - D` cancels for small means and is
computed directly there.

## 2. IndependentPoisson

### 2.1 Published form

Wei and Held (2014, Test), collected by Jordan, Krueger and Lerch (2019, Journal of
Statistical Software, doi:10.18637/jss.v090.i12):

    CRPS = (y - lam)(2F(y) - 1) + 2 lam f(floor y) - lam e^{-2 lam} (I0(2 lam) + I1(2 lam)).

It is form A with `D = lam e^{-2lam}(I0 + I1)(2lam)`.

### 2.2 Derivation of the centred pieces

- `D = lam (i0e(t) + i1e(t))`, `t = 2 lam`: a product of positive factors, with
  `dD/dlam = i0e(t)` (from `d/dt [e^{-t}(I0 + I1)] = -e^{-t} I1(t) / t`).
  torch's backward of `i0e` and `i1e` forms `i1e - i0e`, which cancels: in float32 the
  gradient of `D` at `lam = 1e6` was 273.15 against 282.09 (3 %, `t10.py`). From `t >= 20`
  (float32; 60 in float64) `D = sqrt(lam / (4 pi)) sum_k s_k t^{-k}`, the asymptotic
  series of `sqrt(2 pi t)(i0e(t) + i1e(t))` (Hankel's expansion of `I0` and `I1`,
  Abramowitz and Stegun 9.7.1): `s = 2, -1/4, -3/64, -15/512, ...`, 8 terms in float32,
  16 in float64. The first omitted term is below 3e-11 (float32 at t = 20) and 1e-23
  (float64 at t = 60) of the sum. Its gradient keeps the digits (282.0948139 against
  282.0948094).
- `S0 = lam g(t)`, `g(t) = 1 - e^{-t}(I0(t) + I1(t))`. From the power series of `I0`,
  `I1` and `e^t`, `e^t - I0(t) - I1(t) = sum_{m >= 1} a_m t^m`,
  `a_m = (1 - C(m, floor(m/2)) / 2^m) / m! >= 0`. So `g(t) = e^{-t} sum a_m t^m` with
  positive terms; for `t <= 2` this series (16 terms float32, 28 float64) gives `S0`
  (which is about `lam^2` as `lam -> 0`) and `D = lam (1 - g)`. Above, `S0 = lam - D`,
  which loses at most one bit there (`g(2) = 0.476`).
- `f(n) = exp(-lam psi((n - lam) / lam) - rem(n)) / sqrt(2 pi n)` with
  `psi(t) = (1 + t) log1p(t) - t` (`_math.log1p_bregman`) and the Stirling remainder
  `rem` (`_math.stirling_rem`); `f(0) = e^{-lam}`. The divergence uses the difference
  `n - lam`, exact in float32 for `n` and `lam` within a factor 2, so `lam psi` keeps its
  relative accuracy. The head's `log_prob` forms the ratio `lam / n - 1` instead (through
  `_math.poisson_signed_root` / `phi_ratio`), with an absolute error of about
  `eps |n - lam|` in the log: 1.2e-5 at `lam = 1e6` (P, column "log_prob"). The prefactor
  is a square root, not `log(2 pi n)` inside the exponent.
- `G(n) = F(n - 1) = Q_Gamma(n, lam)`, `Gc = P_Gamma(n, lam)` from
  `_math.log_gammainc_pair(n, lam)` (both tails with relative accuracy). Measured on 224
  points (`probe_cdf.py`): float32 absolute error 2.0e-6, median 1.8e-8, relative in the
  small tail 6.6e-5; float64 4.5e-13 absolute.

### 2.3 Final formula (for SPEC §9.5's table)

| Head | Distribution parameters | CRPS |
|---|---|---|
| `IndependentPoisson` | `rate` = lam | `n = floor(y)`, `F = G + f`, `Q = Gc - f` with `(G, Gc) = (Q_Gamma(n, lam), P_Gamma(n, lam))`; `y >= 0`: `lam <= 1`: `S0 - y + 2yF - 2 lam G`, else `(y - lam)(2F - 1) + 2 lam f(n) - D`; `y < 0`: `S0 - y`. `D = lam (i0e + i1e)(2 lam)` (asymptotic series from `2 lam >= 20`), `S0 = lam e^{-2lam} sum_m a_m (2 lam)^m` for `lam <= 1`, else `lam - D`. |

### 2.4 Measurements

R: float64 against references at 30 to 60 digits.

R1 - float64 (and the closed form at 60 digits) against the definition summed at 60 digits, largest relative error:

| head | form / cdf | error | rows |
|---|---|---|---|
| poisson | kleros | 3.9e-15 | 72 |
| poisson | exact | 3.4e-15 | 72 |
| poisson | closed form, 60 digits | 0 | 72 |
| nb | kleros | 1.9e-12 | 140 |
| nb | exact | 1.3e-12 | 140 |
| nb | closed form, 60 digits | 2.2e-13 | 140 |

R2 - float64 against the closed form at 30-60 digits (NB cdf from scipy), whole grid:

| head | cdf | relative | rel. to max(score, 1e-3 sd) | worst regime | rows | ref time |
|---|---|---|---|---|---|---|
| poisson | kleros | 4.1e-15 | 4.1e-15 | 3 | 324 | 0 s |
| poisson | exact | 5.4e-15 | 5.4e-15 | 3 | 324 | 0 s |
| nb | kleros | 1.5e-05 | 1.5e-05 | mu=1e+06, r=1000 | 972 | 4 s |
| nb | exact | 1.1e-10 | 1.1e-10 | mu=1e+06, r=1 | 972 | 4 s |

R3 - D = E|X - X'|/2 and S0 = E min(X, X') against 30 digits; NB: 110 pairs (mu, r), mu 1e-6..1e6, r 1e-3..1e6:

| case | D | S0 | nodes per element |
|---|---|---|---|
| float64 | 7.6e-16 | 2.7e-15 | 555 |
| float32 | 2.5e-07 | 3.1e-07 | 135 |
| Poisson, float64 | 2.3e-16 | 2.2e-16 | - |
| Poisson, float32 | 2.0e-07 | 1.2e-07 | - |

P: float32 against float64 on the same float32-rounded inputs. Errors relative to the
score / to `max(score, 1e-3 sd)`. Columns: cdf `kleros` = `_math.log_gammainc_pair` in
float32 (the proposal), `kleros64` = the same in float64, `exact` = scipy in float64
(isolates the error of the formula), `kleros1` = one `_math.gammainc`, `torch` =
`torch.special.gammainc`; `published` = 2.1 in float32 with torch's functions; `log_prob`
= the head's own float32 `log_prob` error `|lp32 - lp64| / (1 + |lp64|)` on the same rows
(as design 0011, A2).

P - poisson, float32 against float64 (exact cdf) on the same rounded inputs, by regime; 4346 rows:

| regime | centred, cdf kleros (rel. / floored) | centred, cdf kleros64 (rel. / floored) | centred, cdf exact (rel. / floored) | centred, cdf kleros1 (rel. / floored) | centred, cdf torch (rel. / floored) | published (rel. / floored) | log_prob | neg. / non-finite (centred, kleros) | neg. / non-finite (published) |
|---|---|---|---|---|---|---|---|---|---|
| 1e-06 | 9.4e-08 / 9.4e-08 | 9.4e-08 / 9.4e-08 | 9.4e-08 / 9.4e-08 | 9.4e-08 / 9.4e-08 | 9.4e-08 / 9.4e-08 | 9.1e-02 / 9.4e-08 | 7.0e-08 | 0 / 0 | 0 / 0 |
| 0.0001 | 1.2e-07 / 1.2e-07 | 1.2e-07 / 1.2e-07 | 1.2e-07 / 1.2e-07 | 1.2e-07 / 1.2e-07 | 1.2e-07 / 1.2e-07 | 1.3e-03 / 1.3e-06 | 6.0e-08 | 0 / 0 | 0 / 0 |
| 0.01 | 1.1e-07 / 1.1e-07 | 1.1e-07 / 1.1e-07 | 1.1e-07 / 1.1e-07 | 1.1e-07 / 1.1e-07 | 1.1e-07 / 1.1e-07 | 3.0e-06 / 3.0e-06 | 7.2e-08 | 0 / 0 | 0 / 0 |
| 0.3 | 2.5e-07 / 2.5e-07 | 9.2e-08 / 9.2e-08 | 9.2e-08 / 9.2e-08 | 2.5e-07 / 2.5e-07 | 1.2e-07 / 1.2e-07 | 7.8e-07 / 7.8e-07 | 4.5e-08 | 0 / 0 | 0 / 0 |
| 1 | 6.8e-07 / 6.8e-07 | 2.5e-07 / 2.5e-07 | 2.5e-07 / 2.5e-07 | 6.8e-07 / 6.8e-07 | 2.0e-07 / 2.0e-07 | 2.7e-07 / 2.7e-07 | 6.9e-08 | 0 / 0 | 0 / 0 |
| 3 | 1.8e-06 / 1.8e-06 | 6.9e-07 / 6.9e-07 | 6.9e-07 / 6.9e-07 | 1.7e-06 / 1.7e-06 | 6.9e-07 / 6.9e-07 | 4.5e-07 / 4.5e-07 | 5.7e-08 | 0 / 0 | 0 / 0 |
| 30 | 1.6e-06 / 1.6e-06 | 3.4e-07 / 3.4e-07 | 3.4e-07 / 3.4e-07 | 2.7e-06 / 2.7e-06 | 6.3e-07 / 6.3e-07 | 7.9e-06 / 7.9e-06 | 1.6e-07 | 0 / 0 | 0 / 0 |
| 1000 | 1.6e-06 / 1.6e-06 | 2.4e-07 / 2.4e-07 | 2.4e-07 / 2.4e-07 | 1.6e-06 / 1.6e-06 | 1.6e-06 / 1.6e-06 | 7.8e-04 / 7.8e-04 | 6.7e-07 | 0 / 0 | 0 / 0 |
| 10000 | 4.5e-07 / 4.5e-07 | 3.8e-07 / 3.8e-07 | 3.8e-07 / 3.8e-07 | 6.3e-07 / 6.3e-07 | 4.9e-06 / 4.9e-06 | 1.3e-02 / 1.3e-02 | 1.3e-06 | 0 / 0 | 0 / 0 |
| 100000 | 2.2e-07 / 2.2e-07 | 2.2e-07 / 2.2e-07 | 2.2e-07 / 2.2e-07 | 2.4e-07 / 2.4e-07 | 1.0e-05 / 1.0e-05 | 2.5e-01 / 2.5e-01 | 3.7e-06 | 0 / 0 | 0 / 0 |
| 1e+06 | 4.9e-07 / 4.9e-07 | 2.3e-07 / 2.3e-07 | 2.3e-07 / 2.3e-07 | 6.0e-07 / 6.0e-07 | 2.8e-05 / 2.8e-05 | 4.4e+00 / 4.4e+00 | 1.2e-05 | 0 / 0 | 0 / 0 |
| random | 6.9e-06 / 6.9e-06 | 1.3e-06 / 1.3e-06 | 1.3e-06 / 1.3e-06 | 1.6e-05 / 1.6e-05 | 4.9e-05 / 4.9e-05 | 1.6e+01 / 1.6e+01 | 1.2e-05 | 0 / 0 | 8 / 0 |

P - poisson, float32 against float64 (exact cdf) on the same rounded inputs, by target; 4346 rows:

| target | centred, cdf kleros (rel. / floored) | centred, cdf kleros64 (rel. / floored) | centred, cdf exact (rel. / floored) | centred, cdf kleros1 (rel. / floored) | centred, cdf torch (rel. / floored) | published (rel. / floored) | log_prob | neg. / non-finite (centred, kleros) | neg. / non-finite (published) |
|---|---|---|---|---|---|---|---|---|---|
| y = 0 | 1.2e-07 / 1.2e-07 | 1.2e-07 / 1.2e-07 | 1.2e-07 / 1.2e-07 | 1.2e-07 / 1.2e-07 | 1.2e-07 / 1.2e-07 | 9.1e-02 / 3.0e-06 | 0 | 0 / 0 | 0 / 0 |
| centre | 1.7e-06 / 1.7e-06 | 6.2e-07 / 6.2e-07 | 6.2e-07 / 6.2e-07 | 2.7e-06 / 2.7e-06 | 2.8e-05 / 2.8e-05 | 4.4e+00 / 4.4e+00 | 1.2e-05 | 0 / 0 | 0 / 0 |
| 1000 sd | 4.4e-08 / 4.4e-08 | 4.4e-08 / 4.4e-08 | 4.4e-08 / 4.4e-08 | 4.4e-08 / 4.4e-08 | 4.4e-08 / 4.4e-08 | 4.4e-08 / 4.4e-08 | 8.3e-07 | 0 / 0 | 0 / 0 |
| small counts | 1.7e-06 / 1.7e-06 | 5.8e-07 / 5.8e-07 | 5.8e-07 / 5.8e-07 | 1.5e-06 / 1.5e-06 | 5.8e-07 / 5.8e-07 | 3.6e-07 / 3.6e-07 | 7.2e-08 | 0 / 0 | 0 / 0 |
| non-integer | 1.8e-06 / 1.8e-06 | 6.9e-07 / 6.9e-07 | 6.9e-07 / 6.9e-07 | 2.7e-06 / 2.7e-06 | 2.8e-05 / 2.8e-05 | 4.4e+00 / 4.4e+00 | 0 | 0 / 0 | 0 / 0 |
| negative | 9.9e-08 / 9.9e-08 | 9.9e-08 / 9.9e-08 | 9.9e-08 / 9.9e-08 | 9.9e-08 / 9.9e-08 | 9.9e-08 / 9.9e-08 | 9.9e-08 / 9.9e-08 | 0 | 0 / 0 | 0 / 0 |
| 10 sd | 9.2e-08 / 9.2e-08 | 9.2e-08 / 9.2e-08 | 9.2e-08 / 9.2e-08 | 9.2e-08 / 9.2e-08 | 9.2e-08 / 9.2e-08 | 8.2e-08 / 8.2e-08 | 1.5e-06 | 0 / 0 | 0 / 0 |
| random | 6.9e-06 / 6.9e-06 | 1.3e-06 / 1.3e-06 | 1.3e-06 / 1.3e-06 | 1.6e-05 / 1.6e-05 | 4.9e-05 / 4.9e-05 | 1.6e+01 / 1.6e+01 | 1.2e-05 | 0 / 0 | 8 / 0 |

G and C: in section 4 (shared tables).

### 2.5 What is not accurate

- With the float32 incomplete gamma the worst score error is 6.9e-6 (random row
  `lam = 9.86`, `y = 7.5`, score 1.35): the absolute error 2e-6 of the cdf, multiplied by
  `|y - lam|` and by the cancellation of form A (terms of size 3 to 4 times the score).
  With an exact cdf the formula reaches 1.3e-6 (`lam = 3.56`, `y = 3`); by regime at most
  6.9e-7.
- The published form in float32: 9.1e-2 relative at `lam = 1e-6`, 1.3e-3 at 1e-4 (both
  at `y = 0`, where it is `lam - D` with `D ~ lam`), 7.8e-4 at 1e3, 1.3e-2 at 1e4, 0.25 at
  1e5, 4.4 at 1e6 (terms of size `lam`, score of size `sqrt(lam)`), and 8 negative scores
  on the random rows.
- The `lam` gradient in float32 has a largest error of 6.9e-4 relative to the gradient at
  `lam = y = 1e6`, where the gradient (-16.1) is small against its terms:
  `lam (1 - 2F(n))` with `F` near 1/2 carries an absolute error of about `eps lam` there.
  The 99th percentile is 1.5e-5 (1.8e-6 with the cdf in float64).
- `torch.special.gammainc` is cheaper (2 ms against 13 ms for 4000 elements) but its
  gradient in `x` is wrong at large shapes: largest error 1.5, 99th percentile 0.33 (G1,
  cdf `torch`); score error 4.9e-5. Not usable.

## 3. IndependentNegativeBinomial

### 3.1 Published form

Wei and Held (2014, Test), as collected by Jordan, Krueger and Lerch (2019,
doi:10.18637/jss.v090.i12), with `p = r / (r + mu)`:

    CRPS = y (2F(y) - 1) - r (1 - p) / p^2 [ p (2 F_{r+1}(y - 1) - 1)
           + 2F1(r + 1, 1/2; 2; -4 (1 - p) / p^2) ].

Expanding, `D = (r q / p^2) 2F1(r + 1, 1/2; 2; -4q / p^2)`, and the rest is form A
(checked against the definition at 60 digits, R1). torch has neither the incomplete beta
nor `2F1`. In the measurement both come from scipy in float64, rounded to float32, the
arithmetic in float32 (the most favourable reading). `2F1` at argument `-4q/p^2`, which
is `-4 m (1 + m)` with `m = mu / r`, is evaluated by scipy as `inf` or `nan` for large
`r`: 1165 of 1500 random rows non-finite, and every regime with `r >= 1e6`, or
`r = 1e3, mu >= 1e4`. Where it is finite the float32 form has the cancellation of form A
(1.0 relative at `mu = 1e-6, r = 1e3`; 4.6e-2 at `mu = 1e-3, r = 1e3`).

A truncated sum over a quantile window is not an alternative over the stated range: the
number of terms grows with the standard deviation `sqrt(mu + mu^2 / r)`, which is 3e7 at
`mu = 1e6, r = 1e-3`.

### 3.2 Derivation of D and S0 (Fourier representation)

For an integer `z`, `|z| = (1/2pi) int_{-pi}^{pi} (1 - cos zt) / (2 sin^2(t/2)) dt`. With
`Z = X - X'` (symmetric, `E cos Zt = |phi(t)|^2`) and `min(a, b) = (a + b - |a - b|)/2`
together with `E X = E|X|`:

    D  = (1/2pi) int_{-pi}^{pi} (1 - |phi|^2)   / (4 sin^2(t/2)) dt,
    S0 = (1/2pi) int_{-pi}^{pi} |1 - phi|^2     / (4 sin^2(t/2)) dt.

Both integrands are non-negative. Substituting `tau = tan(t/2)`
(`dt = 2 dtau / (1 + tau^2)`, `sin^2(t/2) = tau^2 / (1 + tau^2)`), and using that both
integrands are even in `tau`:

    D  = (1/2pi) int_0^inf (1 - |phi|^2) / tau^2 dtau,
    S0 = (1/2pi) int_0^inf |1 - phi|^2   / tau^2 dtau.

The NB2 characteristic function `(p / (1 - q e^{it}))^r` becomes, with
`e^{it} = (1 + i tau)/(1 - i tau)`,

    phi = ((1 - i tau) / (1 - i beta tau))^r,   beta = (1 + q)/p = 1 + 2m,   m = mu / r.

So `|phi|^2 = exp(-r L)`, `L = log1p(kappa tau^2 / (1 + tau^2))`, `kappa = beta^2 - 1 =
4m(1 + m)`, and `arg phi = -r theta`, `theta = atan(beta tau) - atan(tau) =
atan(2 m tau / (1 + beta tau^2))`. With `rho = |phi|`,
`|1 - phi|^2 = (1 - rho)^2 + 4 rho sin^2(r theta / 2) =
expm1(-rL/2)^2 + 4 exp(-rL/2) sin^2(r theta / 2)`: two non-negative terms, no cancellation.

**D by parts.** The boundary terms vanish, and
`d|phi|^2/dtau = -2 r kappa tau |phi|^2 / ((1 + tau^2)(1 + beta^2 tau^2))`; with
`u = beta tau`:

    D = (r kappa / (pi beta)) int_0^inf (1 + u^2)^{-(r+1)} (1 + u^2/beta^2)^{r-1} du,

    log of the integrand = -2 log1p(u^2) - (r - 1) log1p(kappa u^2 / (beta^2 + u^2)).

The second form never subtracts two powers of size `r`. Quadrature: trapezoid in `v`
with `u = w sinh(v)`, `w = 1 / sqrt(1 + r kappa / beta^2)` (the width of the peak,
without gradient: the integral does not depend on it). The map puts the near-Gaussian
peak of large `r kappa` in its linear part and the algebraic tail `u^{-4}` (small `r`)
in its exponential part. A trapezoid in `log u` failed for large `r` (1.5e-2): the
integrand `e^{-c tau^2}` grows off the real axis beyond `|Im x| = pi/4`, which bounds the
step error by `e^{-pi^2 / (2h)}` only.

**S0.** Trapezoid in `x = log tau` on `[xc - s_low, xc + s_high]`,
`xc = -log1p(kappa max(r, 1)) / 2` (no gradient). Used where `D >= mu / 2`; elsewhere
`S0 = mu - D`, which loses at most one bit.

Settings: float32 `v in [0, 16]`, step 0.27 (60 nodes) and `x` over 37 with step 0.5
(75 nodes), 135 per element; float64 555 per element.

### 3.3 The mass function and the cdf

- `fr(n)` (`= f_{r+1}(n) / p`), `n >= 1`:
  - `r >= 1`: `exp(-Dv(n) + rem(n + r) - rem(n) - rem(r)) sqrt((n + r) / (2 pi n r))` with
    the divergence `Dv(n) = n log(n / mu) - (n + r) log((n + r)/(mu + r)) >= 0`. For
    `|t| < 1/2`, `t = (n - mu) / mu` from the difference, the series
    `mu sum_{k >= 2} (-1)^k t^k (1 - q^{k-1}) / (k (k - 1))` (30 terms float32, 56
    float64; `1 - q^{k-1} = -expm1((k-1) log q)`). Elsewhere the smaller-term one of
    `-r log1p(t) - (n + r) log1p(beta')`, `beta' = -r (n - mu) / ((mu + r) n)`, and
    `mu psi(t) - (mu + r) psi((n - mu) / (mu + r))`. Below `-1/2`, `log1p(t)` and
    `log1p(beta')` are differences of logs (`1 + beta' = mu (n + r) / ((mu + r) n)`), so
    both `where` branches stay finite where `t` or `beta'` round to -1 (this gave NaN
    gradients at `mu = 1e-6, r = 1e6, y >= 1e3` before; 0 of 480 now, `out_finite.txt`).
  - `r < 1`: `exp(r log((n + 1 + r) p) + (n + 1/2) log1p(r/(n + 1)) - r - n log1p(r/mu) +
    rem(n + 1 + r) - rem(n + 1) - lgamma(1 + r))`: in a heavy tail `fr` is of order 1
    while `log f(n)` is about -20, and no term is of order `log n`.
  - `n = 0`: `p^r = exp(-r log1p(mu / r))`.
- `G(n) = I_p(r + 1, n)` from `_math.betainc(r + 1, n, p, q)`, `Gc = 1 - G`. Measured on
  224 points (`probe_nb.py`): float32 absolute error up to 1.4e-4 (at `mu = r = 1e6`,
  `n = 1000424`), 26 of 224 above 1e-6; float64 up to 4.4e-7 (`mu = 1e4, r = 1e6`, the
  Paulson branch above `h = ab/(a + b) = 1000`). This, not the formula, limits the score
  (P: columns `kleros` and `exact`).

### 3.4 Final formula (for SPEC §9.5's table)

| Head | Distribution parameters | CRPS |
|---|---|---|
| `IndependentNegativeBinomial` | `rate` = mu, `concentration` = r | `n = floor(y)`, `p = r/(r + mu)`, `(G, Gc) = (I_p(r+1, n), 1 - G)`, `fr = (1 + n/r) f(n)`, `F = G + fr`, `Q = Gc - fr`; `y >= 0`: `D >= mu/2`: `S0 - y + 2yF - 2 mu G`, else `(y - mu)(2F - 1) + 2 mu fr - D`; `y < 0`: `S0 - y`. `D = (r kappa/(pi beta)) int_0^inf (1+u^2)^{-(r+1)} (1+u^2/beta^2)^{r-1} du`, `S0 = (1/2pi) int_0^inf |1 - phi|^2 / tau^2 dtau` where `D >= mu/2`, else `mu - D` (`beta = 1 + 2mu/r`, `kappa = beta^2 - 1`); trapezoid rules of 135 nodes (float32). |

### 3.5 Measurements

R: in 2.4 (R1, R2 rows `nb`; R3 rows float64 / float32 are the NB `D` and `S0` on 110
pairs `(mu, r)` with `mu` from 1e-6 to 1e6 and `r` from 1e-3 to 1e6).

P: as 2.4; `kleros` = `_math.betainc` in float32 (the proposal), `kleros64` = in float64,
`exact` = scipy.

P - nb, float32 against float64 (exact cdf) on the same rounded inputs, by regime; 5044 rows:

| regime | centred, cdf kleros (rel. / floored) | centred, cdf kleros64 (rel. / floored) | centred, cdf exact (rel. / floored) | published (rel. / floored) | log_prob | neg. / non-finite (centred, kleros) | neg. / non-finite (published) |
|---|---|---|---|---|---|---|---|
| mu=1e-06, r=0.001 | 9.5e-08 / 9.5e-08 | 9.5e-08 / 9.5e-08 | 9.5e-08 / 9.5e-08 | 4.4e-02 / 4.4e-08 | 1.3e-07 | 0 / 0 | 0 / 0 |
| mu=1e-06, r=0.1 | 9.4e-08 / 9.4e-08 | 9.4e-08 / 9.4e-08 | 9.4e-08 / 9.4e-08 | 6.8e-02 / 6.8e-08 | 9.1e-07 | 0 / 0 | 0 / 0 |
| mu=1e-06, r=1 | 1.7e-07 / 9.4e-08 | 1.7e-07 / 9.4e-08 | 1.7e-07 / 9.4e-08 | 2.3e-02 / 9.3e-08 | 2.2e-07 | 0 / 0 | 0 / 0 |
| mu=1e-06, r=10 | 9.4e-08 / 9.4e-08 | 9.4e-08 / 9.4e-08 | 9.4e-08 / 9.4e-08 | 1.4e-01 / 3.8e-07 | 1.0e-06 | 0 / 0 | 0 / 0 |
| mu=1e-06, r=1000 | 9.4e-08 / 9.4e-08 | 9.4e-08 / 9.4e-08 | 9.4e-08 / 9.4e-08 | 1.0e+00 / 2.0e-06 | 9.1e-07 | 0 / 0 | 0 / 0 |
| mu=1e-06, r=1e+06 | 9.4e-08 / 9.4e-08 | 9.4e-08 / 9.4e-08 | 9.4e-08 / 9.4e-08 | inf / inf | 9.1e-07 | 0 / 0 | 0 / 30 |
| mu=0.001, r=0.001 | 9.4e-07 / 9.4e-07 | 9.2e-08 / 6.3e-08 | 9.2e-08 / 6.3e-08 | 6.2e-06 / 7.3e-08 | 1.7e-07 | 0 / 0 | 0 / 0 |
| mu=0.001, r=0.1 | 1.2e-07 / 1.2e-07 | 1.2e-07 / 1.2e-07 | 1.2e-07 / 1.2e-07 | 2.2e-05 / 6.8e-07 | 1.8e-07 | 0 / 0 | 0 / 0 |
| mu=0.001, r=1 | 1.5e-07 / 1.5e-07 | 1.5e-07 / 1.5e-07 | 1.5e-07 / 1.5e-07 | 2.7e-05 / 8.7e-07 | 1.8e-07 | 0 / 0 | 0 / 0 |
| mu=0.001, r=10 | 9.0e-08 / 9.0e-08 | 9.0e-08 / 9.0e-08 | 9.0e-08 / 9.0e-08 | 2.6e-04 / 8.2e-06 | 4.5e-07 | 0 / 0 | 0 / 0 |
| mu=0.001, r=1000 | 3.8e-07 / 6.7e-08 | 3.8e-07 / 6.7e-08 | 3.8e-07 / 6.7e-08 | 4.6e-02 / 1.5e-03 | 5.5e-07 | 0 / 0 | 0 / 0 |
| mu=0.001, r=1e+06 | 1.0e-07 / 6.6e-08 | 1.0e-07 / 6.6e-08 | 1.0e-07 / 6.6e-08 | inf / inf | 5.5e-07 | 0 / 0 | 0 / 30 |
| mu=1, r=0.001 | 7.0e-07 / 7.0e-07 | 2.2e-07 / 2.2e-07 | 2.2e-07 / 2.2e-07 | 4.9e-05 / 2.2e-06 | 8.5e-08 | 0 / 0 | 0 / 0 |
| mu=1, r=0.1 | 1.7e-06 / 1.7e-06 | 1.9e-07 / 1.9e-07 | 1.9e-07 / 1.9e-07 | 4.1e-07 / 4.1e-07 | 1.1e-07 | 0 / 0 | 0 / 0 |
| mu=1, r=1 | 4.9e-06 / 4.9e-06 | 3.3e-07 / 3.3e-07 | 3.3e-07 / 3.3e-07 | 9.2e-08 / 9.2e-08 | 9.0e-08 | 0 / 0 | 0 / 0 |
| mu=1, r=10 | 4.8e-07 / 4.8e-07 | 3.1e-07 / 3.1e-07 | 3.1e-07 / 3.1e-07 | 5.5e-07 / 5.5e-07 | 1.7e-07 | 0 / 0 | 0 / 0 |
| mu=1, r=1000 | 9.0e-07 / 9.0e-07 | 4.9e-07 / 4.9e-07 | 4.9e-07 / 4.9e-07 | 4.0e-05 / 4.0e-05 | 3.0e-07 | 0 / 0 | 0 / 0 |
| mu=1, r=1e+06 | 6.8e-07 / 6.8e-07 | 4.1e-07 / 4.1e-07 | 4.1e-07 / 4.1e-07 | inf / inf | 3.5e-07 | 0 / 0 | 0 / 28 |
| mu=100, r=0.001 | 2.6e-07 / 2.6e-07 | 1.3e-07 / 1.3e-07 | 1.3e-07 / 1.3e-07 | 3.7e-05 / 1.6e-06 | 1.8e-07 | 0 / 0 | 0 / 0 |
| mu=100, r=0.1 | 9.0e-07 / 9.0e-07 | 1.8e-07 / 1.8e-07 | 1.8e-07 / 1.8e-07 | 8.0e-07 / 8.0e-07 | 1.0e-07 | 0 / 0 | 0 / 0 |
| mu=100, r=1 | 5.2e-07 / 5.2e-07 | 4.5e-07 / 4.5e-07 | 4.5e-07 / 4.5e-07 | 2.9e-07 / 2.9e-07 | 8.4e-08 | 0 / 0 | 0 / 0 |
| mu=100, r=10 | 4.2e-06 / 4.2e-06 | 4.4e-07 / 4.4e-07 | 4.4e-07 / 4.4e-07 | 1.1e-06 / 1.1e-06 | 1.4e-07 | 0 / 0 | 0 / 0 |
| mu=100, r=1000 | 1.6e-05 / 1.6e-05 | 6.0e-07 / 6.0e-07 | 6.0e-07 / 6.0e-07 | 6.4e-06 / 6.4e-06 | 3.3e-07 | 0 / 0 | 0 / 0 |
| mu=100, r=1e+06 | 3.3e-05 / 3.3e-05 | 5.0e-07 / 5.0e-07 | 5.0e-07 / 5.0e-07 | inf / inf | 2.2e-06 | 0 / 0 | 0 / 32 |
| mu=10000, r=0.001 | 3.3e-07 / 3.3e-07 | 1.6e-07 / 1.6e-07 | 1.6e-07 / 1.6e-07 | 1.4e-05 / 6.0e-07 | 3.1e-07 | 0 / 0 | 0 / 0 |
| mu=10000, r=0.1 | 7.9e-07 / 7.9e-07 | 2.4e-07 / 2.4e-07 | 2.4e-07 / 2.4e-07 | 8.3e-07 / 8.3e-07 | 1.2e-07 | 0 / 0 | 0 / 0 |
| mu=10000, r=1 | 1.0e-06 / 1.0e-06 | 6.1e-07 / 6.1e-07 | 6.1e-07 / 6.1e-07 | 2.2e-07 / 2.2e-07 | 7.6e-08 | 0 / 0 | 0 / 0 |
| mu=10000, r=10 | 1.7e-06 / 1.7e-06 | 2.3e-07 / 2.3e-07 | 2.3e-07 / 2.3e-07 | 7.0e-07 / 7.0e-07 | 1.2e-07 | 0 / 0 | 0 / 0 |
| mu=10000, r=1000 | 2.4e-05 / 2.4e-05 | 2.0e-07 / 2.0e-07 | 2.0e-07 / 2.0e-07 | inf / inf | 5.5e-07 | 0 / 0 | 0 / 34 |
| mu=10000, r=1e+06 | 3.3e-05 / 3.3e-05 | 1.7e-06 / 1.7e-06 | 1.9e-07 / 1.9e-07 | inf / inf | 1.5e-06 | 0 / 0 | 0 / 34 |
| mu=1e+06, r=0.001 | 9.6e-07 / 9.6e-07 | 2.4e-07 / 1.5e-07 | 2.4e-07 / 1.5e-07 | 7.1e-05 / 3.1e-06 | 3.9e-07 | 0 / 0 | 0 / 0 |
| mu=1e+06, r=0.1 | 4.6e-07 / 4.6e-07 | 2.4e-07 / 2.4e-07 | 2.4e-07 / 2.4e-07 | 4.6e-07 / 4.6e-07 | 8.7e-08 | 0 / 0 | 0 / 0 |
| mu=1e+06, r=1 | 1.4e-06 / 1.4e-06 | 6.9e-07 / 6.9e-07 | 6.9e-07 / 6.9e-07 | 2.9e-07 / 2.9e-07 | 1.2e-07 | 0 / 0 | 0 / 0 |
| mu=1e+06, r=10 | 1.3e-06 / 1.3e-06 | 4.1e-07 / 4.1e-07 | 4.1e-07 / 4.1e-07 | 6.5e-07 / 6.5e-07 | 1.6e-07 | 0 / 0 | 0 / 0 |
| mu=1e+06, r=1000 | 2.0e-05 / 2.0e-05 | 1.5e-05 / 1.5e-05 | 4.4e-07 / 4.4e-07 | inf / inf | 7.8e-07 | 0 / 0 | 0 / 34 |
| mu=1e+06, r=1e+06 | 3.2e-04 / 3.2e-04 | 1.7e-07 / 1.7e-07 | 1.7e-07 / 1.7e-07 | inf / inf | 9.9e-06 | 0 / 0 | 0 / 34 |
| random | 2.5e-04 / 2.5e-04 | 1.6e-05 / 1.6e-05 | 8.4e-07 / 8.4e-07 | inf / inf | 9.4e-06 | 0 / 0 | 4 / 1165 |

P - nb, float32 against float64 (exact cdf) on the same rounded inputs, by target; 5044 rows:

| target | centred, cdf kleros (rel. / floored) | centred, cdf kleros64 (rel. / floored) | centred, cdf exact (rel. / floored) | published (rel. / floored) | log_prob | neg. / non-finite (centred, kleros) | neg. / non-finite (published) |
|---|---|---|---|---|---|---|---|
| y = 0 | 3.8e-07 / 1.6e-07 | 3.8e-07 / 1.6e-07 | 3.8e-07 / 1.6e-07 | inf / inf | 1.0e-06 | 0 / 0 | 0 / 8 |
| centre | 3.2e-04 / 3.2e-04 | 1.5e-05 / 1.5e-05 | 5.0e-07 / 5.0e-07 | inf / inf | 9.0e-06 | 0 / 0 | 0 / 70 |
| 1000 sd | 5.6e-08 / 5.6e-08 | 5.6e-08 / 5.6e-08 | 5.6e-08 / 5.6e-08 | inf / inf | 2.9e-07 | 0 / 0 | 0 / 8 |
| small counts | 3.2e-05 / 3.2e-05 | 3.6e-07 / 3.6e-07 | 3.6e-07 / 3.6e-07 | inf / inf | 3.7e-07 | 0 / 0 | 0 / 24 |
| non-integer | 3.2e-04 / 3.2e-04 | 1.5e-05 / 1.5e-05 | 6.9e-07 / 6.9e-07 | inf / inf | 1.9e-07 | 0 / 0 | 0 / 120 |
| negative | 2.3e-07 / 1.3e-07 | 2.3e-07 / 1.3e-07 | 2.3e-07 / 1.3e-07 | inf / inf | 0 | 0 / 0 | 0 / 16 |
| 10 sd | 4.1e-06 / 4.1e-06 | 1.5e-07 / 1.5e-07 | 1.5e-07 / 1.5e-07 | inf / inf | 9.9e-06 | 0 / 0 | 0 / 10 |
| random | 2.5e-04 / 2.5e-04 | 1.6e-05 / 1.6e-05 | 8.4e-07 / 8.4e-07 | inf / inf | 9.4e-06 | 0 / 0 | 4 / 1165 |

### 3.6 What is not accurate

- The score with the float32 incomplete beta: 3.2e-4 at `mu = r = 1e6` near the mean,
  2.5e-4 on the random rows, 1.6e-5 to 3.3e-5 for `r >= 1e3` with `mu >= 100`. The
  formula itself, with an exact cdf, is within 8.4e-7 everywhere (by regime at most
  6.9e-7). The cdf in float64 (library) leaves 1.5e-5 at `mu = 1e6, r = 1e3` (the Paulson
  branch of `_math.betainc` in float64).
- Gradients through the float32 incomplete beta (G1): in `mu` largest 0.77 relative at
  `mu = r = 1e6`, `y = 1e6` (99th percentile 4.0e-4); in `r` largest 0.19 (99th 3.4e-3).
  With the cdf in float64: 9.2e-4 and 3.8e-4. `dCRPS/dy` against `2F - 1`: 1.9e-4
  absolute (G2), the cdf error itself.
- Float64 with the library cdf: 1.5e-5 (R2); with scipy's cdf 1.1e-10.
- Cost: 13 to 16 times the NLL; the incomplete beta takes about three quarters (C).

## 4. Shared tables: gradients and cost

G1: `theta dCRPS/dtheta` against fourth-order central differences in `log theta` of the
float64 reference with an exact cdf (step 1e-2 of `min(1, sd/mean)`), error relative to
`max(|g|, 1e-3 max(sd, score))`. Rows: the P grid plus 1500 random rows per head.
"phi_ratio library / fixed": with the `_math.phi_ratio` of the working tree / with the
where-based copy in `forms.py` (section 6; they now agree).

G1 - theta dCRPS/dtheta against fourth-order differences of the float64 reference, error relative to max(|g|, 1e-3 max(sd, score)):

| head | parameter | dtype | cdf | phi_ratio | largest error | 99th percentile | worst row | non-finite |
|---|---|---|---|---|---|---|---|---|
| poisson | lam | float32 | kleros | library | 6.9e-04 | 1.5e-05 | 1e+06, y=1e+06 | 0 |
| poisson | lam | float32 | kleros | fixed | 6.9e-04 | 1.5e-05 | 1e+06, y=1e+06 | 0 |
| poisson | lam | float32 | kleros64 | fixed | 6.9e-04 | 1.8e-06 | 1e+06, y=1e+06 | 0 |
| poisson | lam | float64 | kleros | library | 8.2e-08 | 9.8e-09 | 10000, y=10000 | 0 |
| poisson | lam | float64 | kleros | fixed | 8.2e-08 | 9.8e-09 | 10000, y=10000 | 0 |
| poisson | lam | float32 | torch | library | 1.5e+00 | 3.3e-01 | random, y=732532 | 0 |
| nb | mu | float32 | kleros | library | 7.7e-01 | 4.0e-04 | mu=1e+06, r=1e+06, y=1e+06 | 0 |
| nb | r | float32 | kleros | library | 1.9e-01 | 3.4e-03 | random, y=870 | 0 |
| nb | mu | float32 | kleros | fixed | 7.7e-01 | 4.0e-04 | mu=1e+06, r=1e+06, y=1e+06 | 0 |
| nb | r | float32 | kleros | fixed | 1.9e-01 | 3.4e-03 | random, y=870 | 0 |
| nb | mu | float32 | kleros64 | fixed | 9.2e-04 | 2.2e-05 | mu=1e+06, r=1e+06, y=1e+06 | 0 |
| nb | r | float32 | kleros64 | fixed | 3.8e-04 | 1.1e-04 | mu=1e+06, r=1000, y=1.03164e+06 | 0 |
| nb | mu | float64 | kleros | library | 5.1e-05 | 1.1e-05 | random, y=349282 | 0 |
| nb | r | float64 | kleros | library | 3.7e-04 | 4.2e-05 | mu=1e+06, r=1000, y=1.03164e+06 | 0 |
| nb | mu | float64 | kleros | fixed | 5.1e-05 | 1.1e-05 | random, y=349282 | 0 |
| nb | r | float64 | kleros | fixed | 3.7e-04 | 4.2e-05 | mu=1e+06, r=1000, y=1.03164e+06 | 0 |

G2 - dCRPS/dy (float32, kleros cdf) against 2F(floor y) - 1 from scipy, absolute:

| head | non-integer y | all y | non-finite |
|---|---|---|---|
| poisson | 3.9e-06 | 3.9e-06 | 0 |
| nb | 1.9e-04 | 1.9e-04 | 0 |

C: 4000 elements, float32, forward and backward through the head (`proj` output to the
loss), one thread, median of repeated runs. Timings vary by about 1.5x between runs
(Poisson 18x to 27x the NLL, NB 13x to 16x over four runs); one run:

C - 4000 elements, float32, forward + backward through the head, one thread, median:

| head | NLL | CRPS (kleros cdf) | CRPS (cdf in float64) | D and S0 only | published | other cdfs |
|---|---|---|---|---|---|---|
| IndependentPoisson | 0.49 ms | 13.07 ms (27x) | 31.73 ms (65x) | 0.66 ms | 0.27 ms (forward only) | cdf kleros1: 14.52 ms; cdf torch: 2.05 ms |
| IndependentNegativeBinomial | 3.38 ms | 44.05 ms (13x) | 65.92 ms (19x) | 10.12 ms | 1.93 ms (forward only) |  |

The Poisson cost is the incomplete gamma: `D` and `S0` alone cost about the NLL. The NB
cost is the incomplete beta (about 30 ms) and the 135-node quadrature (about 10 ms).

## 5. Zero-inflated composition

With `X = 0` with probability `pi` and `X = B` otherwise,
`E|X - y| = pi|y| + (1 - pi) E|B - y|` and
`E|X - X'| / 2 = pi (1 - pi) E|B| + (1 - pi)^2 E|B - B'| / 2`, which is the proposed
composition

    CRPS_ZI = pi|y| + (1 - pi) E|B - y| - pi (1 - pi) E|B| - (1 - pi)^2 E|B - B'| / 2.

With `E|B - y| = CRPS_B + D` and `S0 = mu - D` it simplifies (`y >= 0`) to

    CRPS_ZI = pi y + (1 - pi) CRPS_B - pi (1 - pi) S0,

and to `(1 - pi)^2 S0 - y` for `y < 0`. Two centred forms:

- B_ZI: `(1 - pi)^2 S0 + pi y + (1 - pi) r_b`, with `r_b = CRPS_B - S0 = 2E(y - B)+ - y`
  taken from the base's form B (`forms._combine` returns it), not as a difference. Every
  term is non-negative except `r_b >= -y`, and for `pi >= 1/2` the sum
  `pi y + (1 - pi) r_b` is too.
- A_ZI: `(1 - pi) CRPS_B + pi (y - mu) + pi^2 mu + pi (1 - pi) D`; `y - mu` is the only
  signed term, of the size of `CRPS_B` near the mean.

B_ZI where `pi >= 1/2` or where the base uses form B; A_ZI elsewhere.

Z: float32, the base pieces of sections 2 and 3, against the zero-inflated score at 60
digits. `pi` in {1e-6, 1e-3, 0.1, 0.5, 0.9, 1 - 1e-3, 1 - 1e-6}; Poisson
`lam` in {1e-4, 0.3, 3, 1e3, 1e5}; NB `(mu, r)` in {(1e-3, 1), (1, 0.1), (30, 1e-3),
(1e3, 10), (1e4, 1e3), (1e5, 1e6)}; `y` in {0, 1, 2, round(mu), mu + 2 sd, mu + 100 sd,
-0.5}. "cdf kleros" = the library cdf in float32, "exact" = scipy (isolates the
composition).

Z - zero-inflated score, float32 with the centred pieces, against 60 digits; relative error:

| base | cdf | composition | pi | y = 0 | other y | negative |
|---|---|---|---|---|---|---|
| poisson | kleros | brief | 1e-06 | 1.8e-04 | 1.8e-06 | 0 |
| poisson | kleros | brief | 0.001 | 3.7e-04 | 1.6e-06 | 0 |
| poisson | kleros | brief | 0.1 | 1.3e-04 | 1.7e-06 | 0 |
| poisson | kleros | brief | 0.5 | 1.8e-04 | 1.6e-06 | 0 |
| poisson | kleros | brief | 0.9 | 8.5e-03 | 8.2e-07 | 0 |
| poisson | kleros | brief | 0.999 | 4.4e-01 | 1.9e-06 | 0 |
| poisson | kleros | brief | 0.999999 | 5.4e+02 | 7.4e-08 | 1 |
| poisson | kleros | centred | 1e-06 | 2.2e-07 | 1.8e-06 | 0 |
| poisson | kleros | centred | 0.001 | 1.6e-07 | 1.7e-06 | 0 |
| poisson | kleros | centred | 0.1 | 1.6e-07 | 1.9e-06 | 0 |
| poisson | kleros | centred | 0.5 | 1.2e-07 | 1.7e-06 | 0 |
| poisson | kleros | centred | 0.9 | 1.4e-07 | 2.1e-07 | 0 |
| poisson | kleros | centred | 0.999 | 7.1e-08 | 6.6e-08 | 0 |
| poisson | kleros | centred | 0.999999 | 1.2e-07 | 1.0e-07 | 0 |
| poisson | exact | brief | 1e-06 | 1.8e-04 | 4.9e-07 | 0 |
| poisson | exact | brief | 0.001 | 3.7e-04 | 7.2e-07 | 0 |
| poisson | exact | brief | 0.1 | 1.3e-04 | 4.3e-07 | 0 |
| poisson | exact | brief | 0.5 | 1.8e-04 | 2.4e-07 | 0 |
| poisson | exact | brief | 0.9 | 8.5e-03 | 8.2e-07 | 0 |
| poisson | exact | brief | 0.999 | 4.4e-01 | 1.9e-06 | 0 |
| poisson | exact | brief | 0.999999 | 5.4e+02 | 7.4e-08 | 1 |
| poisson | exact | centred | 1e-06 | 2.2e-07 | 6.2e-07 | 0 |
| poisson | exact | centred | 0.001 | 1.6e-07 | 6.1e-07 | 0 |
| poisson | exact | centred | 0.1 | 1.6e-07 | 5.2e-07 | 0 |
| poisson | exact | centred | 0.5 | 1.2e-07 | 2.6e-07 | 0 |
| poisson | exact | centred | 0.9 | 1.4e-07 | 1.2e-07 | 0 |
| poisson | exact | centred | 0.999 | 7.1e-08 | 6.6e-08 | 0 |
| poisson | exact | centred | 0.999999 | 1.2e-07 | 1.0e-07 | 0 |
| nb | kleros | brief | 1e-06 | 9.0e-05 | 2.4e-05 | 0 |
| nb | kleros | brief | 0.001 | 4.1e-05 | 2.4e-05 | 0 |
| nb | kleros | brief | 0.1 | 7.8e-05 | 7.1e-06 | 0 |
| nb | kleros | brief | 0.5 | 1.4e-04 | 1.9e-06 | 0 |
| nb | kleros | brief | 0.9 | 1.2e-03 | 1.0e-06 | 0 |
| nb | kleros | brief | 0.999 | 1.3e-01 | 1.9e-06 | 0 |
| nb | kleros | brief | 0.999999 | 8.8e+01 | 6.8e-08 | 1 |
| nb | kleros | centred | 1e-06 | 1.4e-07 | 2.5e-05 | 0 |
| nb | kleros | centred | 0.001 | 1.3e-07 | 2.4e-05 | 0 |
| nb | kleros | centred | 0.1 | 1.8e-07 | 7.1e-06 | 0 |
| nb | kleros | centred | 0.5 | 1.1e-07 | 1.9e-06 | 0 |
| nb | kleros | centred | 0.9 | 1.3e-07 | 4.4e-07 | 0 |
| nb | kleros | centred | 0.999 | 1.8e-07 | 6.5e-08 | 0 |
| nb | kleros | centred | 0.999999 | 1.2e-07 | 5.7e-08 | 0 |
| nb | exact | brief | 1e-06 | 9.0e-05 | 2.1e-06 | 0 |
| nb | exact | brief | 0.001 | 4.1e-05 | 5.7e-06 | 0 |
| nb | exact | brief | 0.1 | 7.8e-05 | 3.3e-06 | 0 |
| nb | exact | brief | 0.5 | 1.4e-04 | 1.8e-06 | 0 |
| nb | exact | brief | 0.9 | 1.2e-03 | 1.0e-06 | 0 |
| nb | exact | brief | 0.999 | 1.3e-01 | 1.9e-06 | 0 |
| nb | exact | brief | 0.999999 | 8.8e+01 | 6.8e-08 | 1 |
| nb | exact | centred | 1e-06 | 1.4e-07 | 3.1e-07 | 0 |
| nb | exact | centred | 0.001 | 1.3e-07 | 3.1e-07 | 0 |
| nb | exact | centred | 0.1 | 1.8e-07 | 1.7e-07 | 0 |
| nb | exact | centred | 0.5 | 1.1e-07 | 2.1e-07 | 0 |
| nb | exact | centred | 0.9 | 1.3e-07 | 9.7e-08 | 0 |
| nb | exact | centred | 0.999 | 1.8e-07 | 6.5e-08 | 0 |
| nb | exact | centred | 0.999999 | 1.2e-07 | 5.7e-08 | 0 |

Where the proposed composition is not accurate:

- At `y = 0` as `pi -> 1`: the score is `(1 - pi)^2 S0` while the terms are of size
  `(1 - pi) mu`; the relative error grows like `eps / (1 - pi)`: 8.5e-3 at `pi = 0.9`,
  0.44 at `1 - 1e-3`, 5.4e2 at `1 - 1e-6` (Poisson; NB 88), with negative scores.
- At `y = 0` for small means at any `pi`: `S0 << D` and `E|B - y| - D` cancels
  (4e-5 to 4e-4).
- Elsewhere it is within 1.9e-6 (Poisson) and 5.7e-6 (NB) with an exact cdf, against
  6.2e-7 and 3.1e-7 for the centred forms.

The centred composition is within 2.2e-7 at `y = 0` for every `pi`, and within the base
score's own error elsewhere (6.2e-7 Poisson and 3.1e-7 NB with an exact cdf; with the
library float32 cdf 1.9e-6 Poisson and 2.5e-5 NB, the incomplete beta again). No negative
values.

## 6. Library findings (not fixed here)

1. `_math.phi_ratio(num, den)` at `num / den = 1/2` exactly: at HEAD (`e522b0d`) it
   computes `u - log1p(u.clamp(min=-0.5))`; the clamp sits on its bound and passes no
   gradient, so `d/dnum` is `+1/den` instead of `-1/den`
   (`d/dnum [u - log r] = (1 - 1/r)/den = -1/den`). It is reached by
   `log_gammainc_pair(2, 1)`: the Poisson cdf gradient at `lam = 1`, `n = 2` was +0.1606
   instead of -0.3679, and the CRPS gradient at `lam = 1, y = 2.37` had error 1.6 (G1 in
   an earlier run). Values are unchanged. The working tree now has an uncommitted fix of
   this line (`torch.where`, not by this note); with it the "library" and "fixed" rows of
   G1 agree. The fix needs a gradient test at `r = 1/2` if it has none.
2. The heads' `log_prob` in float32 at large means forms `lam / n - 1` (ratio) in the
   divergence: 1.2e-5 at `lam = 1e6` (Poisson) and 9.9e-6 (NB at `mu = r = 1e6`). The
   difference form of 2.2 and 3.3 keeps 2.3e-7 there. Separate change, if wanted.
3. `torch.special.gammainc`'s gradient in `x` is wrong at large shapes (section 2.5).
4. `_math.betainc` in float32: absolute error up to 1.4e-4 and gradient errors up to
   0.77 relative at shapes near 1e6 (sections 3.3, 3.6). Its float64 Paulson branch: 4.4e-7.

`dF(n)/dmu = -f_{r+1}(n)` for the NB2 cdf (from `F(n) = I_p(r, n + 1)` and
`dp/dmu = -p/(mu + r)`; checked by central differences against scipy at three points,
agreement to 1e-9). A custom gradient in `mu` could avoid differentiating through
`_math.betainc`; the gradient in `r` has no such closed form. Not prototyped.

## 7. Open questions

**Q1. The incomplete beta for the NB score.**
- A: `_math.betainc` in the input dtype. Score within 3.2e-4 (worst at `mu = r = 1e6`;
  about 1e-6 for `r <= 10`, 1.6e-5 to 3.3e-5 for `r >= 1e3`), gradient in `mu` up to
  0.77 relative near the mean at `mu = r = 1e6`. Cost 13 to 16 times the NLL.
- B: `_math.betainc` in float64 inside the score. 1.6e-5 worst, gradient 9.2e-4; 1.5
  times the cost of A; no float64 on some accelerators.
- C: an incomplete beta for large shapes accurate in float32 (for example a uniform
  asymptotic expansion), training path only. Design 0023 declined Temme's expansion for
  its serving-path graph size; the score is not served, so that argument does not apply,
  but it is a design of its own.
- Recommendation: A, with the measured bound stated in the head's Notes and in SPEC
  §9.5's limits; C as a separate design if large shapes matter. The formula itself is
  within 8.4e-7 with an exact cdf, so a better cdf transfers directly.

**Q2. The Poisson cdf.** A: `_math.log_gammainc_pair` in the input dtype (6.9e-6 worst,
by regime 1.8e-6; 18 to 27 times the NLL). B: float64 (1.3e-6; about 2.5 times A).
`torch.special.gammainc` is rejected (gradient). Recommendation: A.

**Q3. Quadrature size for the NB D and S0.** 135 nodes per element in float32 reach
2.5e-7 and 3.1e-7 on 110 pairs; fewer nodes were not measured over the whole range.
Recommendation: keep, and measure a smaller rule only if the cost matters (it is about a
quarter of the score's time).

**Q4. Zero-inflated heads.** Use the centred composition of section 5 (pieces `S0`, `D`,
`r_b` and the score from the base), not the proposed one, which fails at `y = 0` as
`pi -> 1` and for small means. Recommendation: the base `_crps` returns these pieces
through a private helper.

**Q5. The head `log_prob` at large means (section 6, item 2).** A: leave it; B: move it to
the difference form in a separate `fix`. Recommendation: B, separate commit.
