# Draft 0026: centred closed-form CRPS for `IndependentWeibull` and `IndependentBeta`

Research notes for a design record; not library code. Every number below is copied from
the output files of this folder, written by

```
python proto.py
```

which runs `weibull.py` and `beta.py` and writes `results_weibull.txt` and
`results_beta.txt`. Two side measurements quoted below have their own scripts and outputs:
`a6_nll.py` (`results_a6_nll.txt`, the raw-value gradient of the NLL next to that of the
CRPS), `betainc_grad.py` (`results_betainc_grad.txt`, the autograd derivatives of
`_math.betainc`) and `checks.py` (`results_checks.txt`, the accuracy of `ψ` in 2.2 and
of the float32 `_math.betainc`). `diagnostics/` holds the probes used while building the forms (they
import `weibull` and `beta`, so run them with this folder on `PYTHONPATH`).

Conventions of the tables (as design 0011): float32 against float64 on the **same
float32-rounded inputs**, error relative to `max(score, 1e-3 · sd)`; "near" and "far" in
the gradient tables group the target kinds; counts of negative and non-finite values are
per regime.

---

## 1. `IndependentWeibull`

Distribution parameters `scale` λ and `concentration` k; `F(y) = 1 − exp(−(y/λ)^k)`,
mean `λΓ(1 + 1/k)`. Notation: `a = 1/k`, `z = y/λ`, `u = z^k`, `t = log u = k log z`.

### 1.1 Published form

```
CRPS = y (2F(y) − 1) − 2λ Γ(1 + a) P(1 + a, u) + λ Γ(1 + a) 2^(−a)
```

with `P` the regularised lower incomplete gamma function. This is the form of
`crps_weibull` in the R package scoringRules (Jordan, Krüger and Lerch, "Evaluating
probabilistic forecasts with scoringRules", Journal of Statistical Software 90(12), 2019,
doi:10.18637/jss.v090.i12). I could not check the original derivation that scoringRules
cites without the network, so no earlier source is given. I checked the formula itself:
its last term is `E min(X, X') = λ 2^(−a) Γ(1 + a)` (the minimum of two independent
Weibull variables is Weibull with scale `λ 2^(−a)`), and at 60 digits it agrees with an
mpmath quadrature of the integral definition on every checked row (table R, last column:
equal as doubles).

Why design 0011 deferred it: for large k the three terms are of the size of y and of
the mean, while the score is of the size of the spread, `λ·O(a)`. In float32 the
published form loses 3e-5 relative at k = 10, 3e-3 at k = 1e3, 3e-2 at k = 1e4 and all
digits (1.8, with negative values) at k = 1.28e6 (table P).

### 1.2 Derivation of the centred form

1. Write the score as `∫₀^y F² dx + ∫_y^∞ (1 − F)² dx` and substitute `w = (x/λ)^k`,
   `dx = λ a w^(a−1) dw`:

   ```
   CRPS = λ S,   S = a ∫₀^u (1 − e^(−w))² w^(a−1) dw + a ∫_u^∞ e^(−2w) w^(a−1) dw
                   = a L(a, u) + 2^(−a) Γ(1 + a) Q(a, 2u)
   ```

   with `L(a, u) = ∫₀^u (1 − e^(−w))² w^(a−1) dw` and `Q` the regularised upper incomplete
   gamma function (`a Γ(a) Q(a, 2u) 2^(−a) = 2^(−a) Γ(1 + a) Q(a, 2u)`). Both terms are
   non-negative. For every k the bulk of `u` is an Exp(1) variable, so `u` is O(1) where
   the score matters, and both terms are `O(a)`: the form is centred by construction.

2. **Below `u0 = ½`.** `(1 − e^(−w))² = Σ_{n≥2} c_n w^n`, `c_n = (−1)^n (2^n − 2)/n!`, so
   `a L(a, u) = z a Σ_{n≥2} c_n u^n/(n + a)` (`u^a = z`), 30 terms by Horner (next term
   below 1e-21). `2u ≤ 1` in `Q(a, 2u)`.

3. **Above `u0`.** Split `L(a, u) = L(a, u0) + ∫_{u0}^u (1 − 2e^(−w) + e^(−2w)) w^(a−1) dw`.
   The last part, times a, is `(z − u0^a) − 2Γ(1 + a)[P(a, u) − P(a, u0)] +
   2^(−a)Γ(1 + a)[P(a, 2u) − P(a, 1)]`. Adding `2^(−a) Γ(1 + a) Q(a, 2u)` cancels the
   `P(a, 2u)` term exactly:

   ```
   S = a L(a, u0) + (z − u0^a) − 2Γ(1 + a)[P(a, u) − P(a, u0)] + 2^(−a) Γ(1 + a) Q(a, 1)
   ```

   Every term is `O(a)` for large k: `z − u0^a = u0^a expm1(a(t − log u0))`, and the
   difference of `P` values is an integral over a known width, never a difference of
   two numbers near 1.

4. **The pieces, without `lgamma` of large arguments.** All are unregularised
   (`Γ(1 + a)P(a, x) = a γ(a, x)`), so `Γ(1 + a)` (which overflows float32 below
   k ≈ 0.029) multiplies nothing that cancels.
   - `a γ(a, x) = x^a e^(−x) Σ_j x^j / ((a + 1)…(a + j))` for `x ≤ 2`: positive terms.
   - For `a ≤ 1`, `x ≤ 1`: `Γ(1 + a) Q(a, x) = a Γ(a, 1) − expm1(a log x) +
     a (T(a, 1) − x^a T(a, x))`, `T(a, x) = Σ_{n≥1} (−x)^n / (n! (a + n))`. Every term is
     `O(a)`; `x` itself may underflow because only `log x` enters.
   - `Γ(a, ½)` and `Γ(a, 1)` for `a ∈ [0, 1]`: Chebyshev series of degree 12 in `2a − 1`,
     fitted once to mpmath (relative error 2e-15). They are the constants that a series
     in x reaches only with cancellation.
   - For `a ≤ 1`, `u0 < u < 2`: `Γ(1 + a)[P(a, u) − P(a, u0)] = (z − u0^a) +
     a (z T(a, u) − u0^a T(a, u0))`.
   - For `a ≤ 1`, `u ≥ 2`: `Γ(1 + a) Q(a, u0) − a Γ(a, u)` with Legendre's continued
     fraction (modified Lentz; 20 steps in float32, 48 in float64, measured against scipy
     at 5e-10 and 1e-14 at `x = 2`).
   - For `a > 1`, `u ≥ 2`: the library's `_math.log_gammainc_pair`, each of `P`, `Q` from
     its accurate side. `t` is capped at 6 (`Q(a, e^6) < 1e-160` for every `a` at which
     `Γ(1 + a)` is a float32), where `Q` is set to 0, so `exp(t)` never overflows.
   - `log z`: `log1p((y − λ)/λ)` from `y ≥ λ/2`, where `y − λ` is exact (Sterbenz), so `t`
     keeps the relative accuracy of the difference at k = 1.28e6; `log y − log λ` below.
     Far above (`a·(t − log u0) > 1`) `z − u0^a` uses `z = y/λ` directly, because
     `exp(log z)` would carry the rounding of `log z`, `eps·|log z|` (2.8e-6 at k = 0.1).
   - `log Γ(1 + a)` from the zeta series (`_math._lgamma1p_series`) for `a ≤ ½`.

5. **`y ≤ 0`**: the score at 0 plus the distance, `λ 2^(−a) Γ(1 + a) − y`.

6. **Gradients.** All branches are `torch.where` on safe arguments. One finding about
   torch: the backward of `torch.expm1(x)` is `grad · (result + 1)`, which is 0 below
   about x = −17 in float32 (−37 in float64) and inaccurate before that (at x = −15 in
   float32 it gave 2.98e-7 against 3.06e-7). `common.expm1` uses `exp(x) − 1` below
   x = −1, where nothing cancels. Without it `dCRPS/dy` was 0 at tiny y.

### 1.3 Formula for the SPEC §9.5 table

| Head | `crps(p, y)` |
|---|---|
| `IndependentWeibull` | with `a = 1/k`, `z = y/scale`, `u = z^k`, `u0 = ½`: `scale·S`, `S = a·L(a, u) + 2^(−a)Γ(1 + a)·Q(a, 2u)` for `u ≤ u0`, `L(a, u) = ∫₀^u (1 − e^(−w))² w^(a−1) dw` by its power series; above, `S = a·L(a, u0) + (z − u0^a) − 2Γ(1 + a)(P(a, u) − P(a, u0)) + 2^(−a)Γ(1 + a)·Q(a, 1)`, every term `O(a)`: `z − u0^a` from `expm1`, the difference of `P` as an integral over `[u0, u]` (series below `u = 2`, Legendre's continued fraction above for `a ≤ 1`), `Γ(a, ½)` and `Γ(a, 1)` from Chebyshev series, `log z = log1p((y − scale)/scale)` from `y = scale/2`. `y <= 0`: `scale·2^(−a)Γ(1 + a) − y` |

### 1.4 Measurements

**R** (float64 against mpmath; 12 rows per target kind and k; the last column is the
published form at 60 digits against quadrature of the definition on 3 rows per k):

```
R - float64 against mpmath (60 digits; quadrature check on 3 rows per k)
```

| k | rows | largest relative error | published mp vs quadrature |
|---|---|---|---|
| 0.1 | 96 | 7.0e-14 | 0 |
| 0.3 | 96 | 1.1e-15 | 0 |
| 1 | 96 | 2.0e-15 | 0 |
| 3 | 96 | 2.7e-15 | 0 |
| 10 | 96 | 3.3e-15 | 0 |
| 100 | 96 | 2.7e-15 | 0 |
| 1000 | 96 | 3.1e-15 | 0 |
| 10000 | 96 | 2.5e-15 | 0 |
| 1.28e+06 | 96 | 2.6e-15 | 0 |

The 7e-14 at k = 0.1 is the conditioning of `Γ(1 + a)` at `a ≈ 10` (`a ψ(1 + a) ≈ 24`)
under the rounding of `a = 1/k`; all other k are within 3.3e-15.

**P** (float32 against float64; in brackets the error relative to the score alone):

```
P - float32 against float64 (same inputs), error relative to max(score, 1e-3 sd);
    in brackets the error relative to the score alone; published form in float32;
    log_prob: |lp32 - lp64| / (1 + |lp64|) on the same rows (y > 0 only)
```

| k | target | centred f32 | published f32 | log_prob | neg / non-finite (centred) | neg (published) |
|---|---|---|---|---|---|---|
| 0.1 | bulk | 1.2e-07 [1.5e-06] | 1.2e-07 [1.4e-06] | 3.3e-07 | 0 / 0 | 0 |
| 0.1 | mode | 5.3e-09 [1.7e-06] | 5.3e-09 [1.7e-06] | 1.6e-07 | 0 / 0 | 0 |
| 0.1 | tail 1e-6 | 1.2e-07 [1.6e-06] | 1.3e-07 [1.3e-06] | 1.5e-07 | 0 / 0 | 0 |
| 0.1 | +10 sd | 1.8e-07 [1.8e-07] | 1.7e-07 [1.7e-07] | 1.3e-07 | 0 / 0 | 0 |
| 0.1 | +1000 sd | 1.4e-07 [1.4e-07] | 1.6e-07 [1.6e-07] | 1.5e-07 | 0 / 0 | 0 |
| 0.1 | -10 sd | 1.2e-07 [4.7e-07] | 4.7e-08 [1.7e-07] | 1.1e-07 | 0 / 0 | 0 |
| 0.1 | y -> 0 | 4.3e-09 [1.6e-06] | 3.9e-09 [1.6e-06] | 1.4e-07 | 0 / 0 | 0 |
| 0.1 | y <= 0 | 5.2e-09 [2.2e-06] | 5.2e-09 [1.8e-06] | - | 0 / 0 | 0 |
| 0.3 | bulk | 8.7e-07 [8.7e-07] | 8.7e-07 [8.7e-07] | 5.5e-07 | 0 / 0 | 0 |
| 0.3 | mode | 6.2e-07 [6.2e-07] | 6.1e-07 [6.1e-07] | 1.9e-07 | 0 / 0 | 0 |
| 0.3 | tail 1e-6 | 5.8e-07 [5.8e-07] | 6.0e-07 [6.0e-07] | 1.9e-07 | 0 / 0 | 0 |
| 0.3 | +10 sd | 1.9e-07 [1.9e-07] | 2.0e-07 [2.0e-07] | 1.5e-07 | 0 / 0 | 0 |
| 0.3 | +1000 sd | 1.6e-07 [1.6e-07] | 9.1e-08 [9.1e-08] | 2.3e-07 | 0 / 0 | 0 |
| 0.3 | -10 sd | 7.5e-07 [7.5e-07] | 8.3e-07 [8.3e-07] | 1.7e-07 | 0 / 0 | 0 |
| 0.3 | y -> 0 | 6.0e-07 [6.0e-07] | 5.5e-07 [5.5e-07] | 1.9e-07 | 0 / 0 | 0 |
| 0.3 | y <= 0 | 4.1e-07 [4.1e-07] | 4.5e-07 [4.5e-07] | - | 0 / 0 | 0 |
| 1 | bulk | 1.7e-06 [1.7e-06] | 3.3e-06 [3.3e-06] | 2.5e-07 | 0 / 0 | 0 |
| 1 | mode | 2.2e-07 [2.2e-07] | 2.3e-07 [2.3e-07] | 9.3e-08 | 0 / 0 | 0 |
| 1 | tail 1e-6 | 2.2e-07 [2.2e-07] | 4.4e-07 [4.4e-07] | 2.6e-07 | 0 / 0 | 0 |
| 1 | +10 sd | 1.9e-07 [1.9e-07] | 4.4e-07 [4.4e-07] | 3.1e-07 | 0 / 0 | 0 |
| 1 | +1000 sd | 1.9e-07 [1.9e-07] | 1.1e-07 [1.1e-07] | 4.8e-07 | 0 / 0 | 0 |
| 1 | -10 sd | 2.8e-07 [2.8e-07] | 2.7e-07 [2.7e-07] | 1.1e-07 | 0 / 0 | 0 |
| 1 | y -> 0 | 2.2e-07 [2.2e-07] | 1.9e-07 [1.9e-07] | 1.7e-07 | 0 / 0 | 0 |
| 1 | y <= 0 | 1.3e-07 [1.3e-07] | 1.3e-07 [1.3e-07] | - | 0 / 0 | 0 |
| 3 | bulk | 1.1e-06 [1.1e-06] | 7.6e-06 [7.6e-06] | 2.9e-07 | 0 / 0 | 0 |
| 3 | mode | 9.8e-07 [9.8e-07] | 7.3e-06 [7.3e-06] | 1.5e-07 | 0 / 0 | 0 |
| 3 | tail 1e-6 | 1.9e-07 [1.9e-07] | 2.9e-06 [2.9e-06] | 4.1e-07 | 0 / 0 | 0 |
| 3 | +10 sd | 2.1e-07 [2.1e-07] | 4.7e-06 [4.7e-06] | 6.1e-07 | 0 / 0 | 0 |
| 3 | +1000 sd | 2.4e-07 [2.4e-07] | 9.4e-08 [9.4e-08] | 1.7e-06 | 0 / 0 | 0 |
| 3 | -10 sd | 2.4e-07 [2.4e-07] | 1.7e-07 [1.7e-07] | 6.7e-07 | 0 / 0 | 0 |
| 3 | y -> 0 | 2.2e-07 [2.2e-07] | 1.2e-07 [1.2e-07] | 1.1e-07 | 0 / 0 | 0 |
| 3 | y <= 0 | 1.3e-07 [1.3e-07] | 1.1e-07 [1.1e-07] | - | 0 / 0 | 0 |
| 10 | bulk | 1.5e-06 [1.5e-06] | 3.1e-05 [3.1e-05] | 7.0e-07 | 0 / 0 | 0 |
| 10 | mode | 1.3e-06 [1.3e-06] | 3.7e-05 [3.7e-05] | 1.6e-07 | 0 / 0 | 0 |
| 10 | tail 1e-6 | 2.6e-07 [2.6e-07] | 1.7e-05 [1.7e-05] | 1.1e-06 | 0 / 0 | 0 |
| 10 | +10 sd | 3.1e-07 [3.1e-07] | 1.5e-07 [1.5e-07] | 1.0e-06 | 0 / 0 | 0 |
| 10 | +1000 sd | 1.4e-07 [1.4e-07] | 1.0e-07 [1.0e-07] | 4.3e-06 | 0 / 0 | 0 |
| 10 | -10 sd | 1.7e-07 [1.7e-07] | 1.8e-07 [1.8e-07] | 1.4e-07 | 0 / 0 | 0 |
| 10 | y -> 0 | 1.4e-07 [1.4e-07] | 1.3e-07 [1.3e-07] | 1.1e-07 | 0 / 0 | 0 |
| 10 | y <= 0 | 1.0e-07 [1.0e-07] | 1.3e-07 [1.3e-07] | - | 0 / 0 | 0 |
| 100 | bulk | 1.4e-06 [1.4e-06] | 4.3e-04 [4.3e-04] | 1.0e-05 | 0 / 0 | 0 |
| 100 | mode | 1.3e-06 [1.3e-06] | 3.2e-04 [3.2e-04] | 2.8e-07 | 0 / 0 | 0 |
| 100 | tail 1e-6 | 3.7e-07 [3.7e-07] | 1.5e-04 [1.5e-04] | 1.9e-05 | 0 / 0 | 0 |
| 100 | +10 sd | 2.7e-07 [2.7e-07] | 1.0e-06 [1.0e-06] | 5.8e-06 | 0 / 0 | 0 |
| 100 | +1000 sd | 1.3e-07 [1.3e-07] | 9.7e-08 [9.7e-08] | inf | 0 / 0 | 0 |
| 100 | -10 sd | 2.8e-07 [2.8e-07] | 1.2e-06 [1.2e-06] | 6.2e-07 | 0 / 0 | 0 |
| 100 | y -> 0 | 1.7e-07 [1.7e-07] | 1.3e-07 [1.3e-07] | 1.3e-07 | 0 / 0 | 0 |
| 100 | y <= 0 | 9.1e-08 [9.1e-08] | 1.4e-07 [1.4e-07] | - | 0 / 0 | 0 |
| 1000 | bulk | 1.4e-06 [1.4e-06] | 2.5e-03 [2.5e-03] | 1.4e-04 | 0 / 0 | 0 |
| 1000 | mode | 1.2e-06 [1.2e-06] | 3.3e-03 [3.3e-03] | 1.6e-07 | 0 / 0 | 0 |
| 1000 | tail 1e-6 | 2.5e-07 [2.5e-07] | 1.5e-03 [1.5e-03] | 5.3e-04 | 0 / 0 | 0 |
| 1000 | +10 sd | 1.8e-07 [1.8e-07] | 1.2e-05 [1.2e-05] | 6.0e-05 | 0 / 0 | 0 |
| 1000 | +1000 sd | 2.3e-07 [2.3e-07] | 1.5e-07 [1.5e-07] | - | 0 / 0 | 0 |
| 1000 | -10 sd | 2.5e-07 [2.5e-07] | 1.5e-05 [1.5e-05] | 8.9e-06 | 0 / 0 | 0 |
| 1000 | y -> 0 | 1.5e-07 [1.5e-07] | 1.5e-07 [1.5e-07] | 1.5e-07 | 0 / 0 | 0 |
| 1000 | y <= 0 | 8.5e-08 [8.5e-08] | 1.4e-07 [1.4e-07] | - | 0 / 0 | 0 |
| 10000 | bulk | 1.5e-06 [1.5e-06] | 2.5e-02 [2.5e-02] | 7.6e-04 | 0 / 0 | 0 |
| 10000 | mode | 1.0e-06 [1.0e-06] | 3.2e-02 [3.2e-02] | 1.4e-07 | 0 / 0 | 0 |
| 10000 | tail 1e-6 | 2.7e-07 [2.7e-07] | 1.5e-02 [1.5e-02] | 6.9e-03 | 0 / 0 | 0 |
| 10000 | +10 sd | 2.3e-07 [2.3e-07] | 1.2e-04 [1.2e-04] | 6.2e-04 | 0 / 0 | 0 |
| 10000 | +1000 sd | 2.7e-07 [2.7e-07] | 1.0e-06 [1.0e-06] | - | 0 / 0 | 0 |
| 10000 | -10 sd | 3.0e-07 [3.0e-07] | 1.6e-04 [1.6e-04] | 2.9e-04 | 0 / 0 | 0 |
| 10000 | y -> 0 | 1.3e-07 [1.3e-07] | 1.3e-07 [1.3e-07] | 1.2e-07 | 0 / 0 | 0 |
| 10000 | y <= 0 | 8.8e-08 [8.8e-08] | 1.1e-07 [1.1e-07] | - | 0 / 0 | 0 |
| 1.28e+06 | bulk | 1.7e-06 [1.7e-06] | 1.3e+00 [1.3e+00] | 3.1e-02 | 0 / 0 | 1 |
| 1.28e+06 | mode | 8.7e-07 [8.7e-07] | 1.3e+00 [1.3e+00] | 1.1e-07 | 0 / 0 | 2 |
| 1.28e+06 | tail 1e-6 | 2.8e-07 [2.8e-07] | 1.8e+00 [1.8e+00] | 6.0e-01 | 0 / 0 | 4 |
| 1.28e+06 | +10 sd | 2.6e-07 [2.6e-07] | 1.2e-02 [1.2e-02] | 8.2e-02 | 0 / 0 | 0 |
| 1.28e+06 | +1000 sd | 2.6e-07 [2.6e-07] | 1.1e-04 [1.1e-04] | - | 0 / 0 | 0 |
| 1.28e+06 | -10 sd | 2.1e-07 [2.1e-07] | 1.6e-02 [1.6e-02] | 2.9e-02 | 0 / 0 | 0 |
| 1.28e+06 | y -> 0 | 1.2e-07 [1.2e-07] | 1.2e-07 [1.2e-07] | 1.2e-07 | 0 / 0 | 0 |
| 1.28e+06 | y <= 0 | 1.1e-07 [1.1e-07] | 1.1e-07 [1.1e-07] | - | 0 / 0 | 0 |

- Centred form, k from 1 to 1.28e6: at most **1.7e-6** relative in the bulk and at the
  mode, at most **3.7e-7** in the 1e-6 tails, far beyond (10 and 1000 spreads), towards
  0 and at `y ≤ 0`. k = 0.3: at most 8.7e-7 everywhere. No negative and no non-finite
  value in any regime.
- k = 0.1: at most 1.8e-7 against the floor `1e-3·sd`, up to 2.2e-6 against the score
  alone.
  The published form shows the same figure (1.8e-6 alone) on the same rows: it is the
  conditioning of `Γ(1 + 1/k)` under the float32 rounding of `1/k`, not the form.
- Published form in float32: 3.3e-6 (k = 1), 3.7e-5 (10), 4.3e-4 (100), 3.3e-3 (1e3),
  3.2e-2 (1e4), 1.8 with 7 negative rows (1.28e6).
- `log_prob` in float32 on the same rows: 7.6e-4 (k = 1e4, bulk), 6.9e-3 (1e4, tail),
  0.6 (1.28e6, tail); "inf" at k = 100, +1000 sd, where the float32 `log_prob` is not
  finite; "-" where the float64 one is not either. The centred CRPS is more accurate
  than the head's own NLL at every k ≥ 100.

**G** (gradients):

```
G - gradients: non-finite count; d/dscale and d/dk float32 against float64, relative
    to max(|g64|, 1e-3 sd / param), near = bulk, mode, 1e-6 tails, far = +-10 sd,
    +1000 sd, y -> 0, y <= 0; d/dy against 2F - 1 (absolute), float32 and float64
```

| k | non-finite grads | d/dscale f32 near, far | d/dk f32 near, far | dy f32 | dy f64 |
|---|---|---|---|---|---|
| 0.1 | 0 | 5.6e-03, 4.1e-02 | 3.9e-06, 4.6e-06 | 8.2e-06 | 1.7e-13 |
| 0.3 | 0 | 4.7e-05, 4.4e-04 | 1.8e-05, 1.3e-06 | 1.1e-05 | 2.1e-14 |
| 1 | 0 | 2.5e-04, 1.1e-04 | 2.9e-05, 2.1e-06 | 8.5e-06 | 1.6e-14 |
| 3 | 0 | 9.8e-06, 4.7e-05 | 8.1e-05, 6.1e-07 | 8.9e-06 | 1.4e-14 |
| 10 | 0 | 8.7e-05, 1.9e-05 | 3.2e-05, 1.6e-06 | 1.1e-05 | 2.4e-14 |
| 100 | 0 | 1.1e-04, 1.8e-06 | 1.2e-04, 2.6e-06 | 9.7e-06 | 2.0e-14 |
| 1000 | 0 | 4.0e-05, 6.3e-07 | 1.2e-04, 3.5e-06 | 9.7e-06 | 8.3e-14 |
| 10000 | 0 | 1.1e-04, 2.7e-07 | 2.7e-05, 2.5e-06 | 8.7e-06 | 7.8e-13 |
| 1.28e+06 | 0 | 9.0e-06, 2.1e-07 | 6.0e-05, 1.4e-05 | 1.1e-05 | 9.9e-11 |

- No non-finite gradient anywhere on the grid.
- `dCRPS/dy` against `2F − 1`: ~1e-5 absolute in float32 (the float32 cdf), ≤ 8e-13 in
  float64 up to k = 1e4, 1e-10 at k = 1.28e6.
- `d/dk`: ≤ 1.2e-4 near the bulk, ≤ 1.4e-5 far.
- `d/dscale`: ≤ 2.5e-4 near and ≤ 4.4e-4 far for k ≥ 0.3; at k = 0.1, 5.6e-3 near and
  4.1e-2 far. `CRPS = λ S(y/λ)` is homogeneous, so autograd forms
  `∂/∂λ = S − z S'(z) = S − z (2F − 1)`, which cancels for far targets (`S ≈ z`). The value of the
  derivative itself is centred: `∂/∂λ = Γ(1 + a)(2^(−a) − 2) + 2Γ(1 + a) Q(1 + a, u)`.
  See open issue W3.

**A6** (gradient in the raw values through the head, design 0011 A6; next to the NLL from
`results_a6_nll.txt`, same rows):

```
G' - gradient in the raw values (design 0011 A6): raw ~ N(0, s^2), y drawn from the
    head, |g32 - g64| / (1 + |g64|), 20000 rows
```

| raw scale s | centred | non-finite (f32), rows compared |
|---|---|---|
| 1 | 4.6e-05 | 0 (9 rows with a mean beyond 1e30) |
| 3 | 1.5e-03 | 0 (2662 rows with a mean beyond 1e30) |

| raw scale s | NLL (same measurement) | CRPS |
|---|---|---|
| 1 | 1.1e-05 | 4.6e-05 |
| 3 | 9.3e-02 | 1.5e-03 |

At s = 3 the raw values reach k ~ 1e5, where the float32 rounding of λ in the head's
forward pass is the conditioning floor; the NLL is 60 times worse there. Rows whose
mean `λΓ(1 + 1/k)` exceeds 1e30 are excluded (2662 of 20000 at s = 3): see W4.

**C** (cost):

```
C - cost, 4000 elements, float32, one thread, forward + backward, median of 50
```

| nll | centred CRPS | published CRPS |
|---|---|---|
| 0.124 ms | 21.264 ms (172x) | 8.563 ms (69x) |

The ratio moves with the load of the machine: an earlier run of the same code gave
0.366 ms for the NLL and 31.9 ms for the centred form (87x). The NLL is a handful of
elementwise ops; the score evaluates three series of 30 terms, a continued fraction of
20 steps, two Chebyshev series and `log_gammainc_pair` for every element, because
`torch.where` evaluates every branch.

### 1.5 Open issues and choices

- **W1. Cost (87x to 172x the NLL; 2.2x to 2.5x the published form).** Options: (a) accept; the
  CRPS is an alternative loss, not the default; (b) drop the `a ≤ 1` special forms
  (Chebyshev constants, continued fraction) and use `log_gammainc_pair` everywhere, at
  the cost of its float32 `Q` error, measured up to about 1e-5 (Lanczos Stirling
  remainder, 4e-6 absolute, and too few continued-fraction steps near x ≈ 1); (c)
  evaluate only the branch each element needs (gather/scatter by mask), which the
  training path allows but no other head does. **Recommendation: (a)**; (c) only if the
  cost is reported as a problem.
- **W2. Where the constants live.** The Chebyshev coefficients of `Γ(a, ½)` and `Γ(a, 1)`
  are fitted with mpmath at import in the prototype. In the library they would be
  literal tuples in `_math.py` with a test against scipy, and a row in the "Special
  functions" table of `CATALOG.md`. **Recommendation:** literals, generated once by a
  script kept next to the design record.
- **W3. `d/dscale` for far targets at small k (4e-2 against the 1e-3 spread floor at
  k = 0.1).** Options: (a) document it; (b) form the score as `y·c + λ·D` with
  `c = 2F − 1` and `D = Γ(1 + a)(2^(−a) − 2 + 2Q(1 + a, u))` evaluated from the centred
  `Q`, using the value of the centred form and the gradient of this composition (a
  `value + (g − g.detach())` construction); (c) a custom `autograd.Function`.
  **Recommendation: (a)** for now: the error is in a regime (k = 0.1, targets 10 to 1000
  spreads away, mean ~1e7 λ) whose raw-value gradient (A6, s = 1) is already within
  4.6e-5; revisit with (b) if a test shows training is affected.
- **W4. Overflow of the mean for k below about 0.029.** `Γ(1 + 1/k)` overflows float32
  there; the score at `y ≤ 0` and the far branch carry it. This is the rule of SPEC §9.5
  ("finite wherever the mean is"); A6 excludes those rows. In the earlier probes some
  float32 gradients of rows with k between 0.027 and 0.03 were non-finite. **Decision
  needed:** state the limit in the head's Notes (as `IndependentGamma` states its
  concentration limit), as SPEC §9.5 "Limits" does. Recommended.
- **W5. `IndependentRightCensoredWeibull`.** The score above applies to its latent,
  uncensored distribution only (a censored observation is not a target value). No
  change to that head is proposed here.
- **W6. `y` at or below 0.** Gives `λ 2^(−a)Γ(1 + a) − y`, the definition's value; as for
  the other heads, `CRPSLoss(validate=True)` would still reject it.

### 1.6 What could not be made accurate

- The float32 accuracy at k = 0.1 against the score alone (2.2e-6) is the conditioning
  of `Γ(1 + 1/k)`; the floor-relative error is 1.2e-7.
- `d/dscale` at small k for far targets (W3), through autograd.
- The score is not defined in float32 where the mean overflows (k ≲ 0.029, W4).

---

## 2. `IndependentBeta`

Distribution parameters `proportion` μ and `concentration` φ; `α = μφ`, `β = (1 − μ)φ`,
`F = I_y(α, β)`, `sd = √(μ(1 − μ)/(1 + φ))`.

### 2.1 Published form

```
CRPS = y (2F(y) − 1) + μ (1 − 2 I_y(α + 1, β)) − 2 B(2α, 2β) / (φ B(α, β)²)
```

as `crps_beta` in scoringRules (Jordan, Krüger and Lerch 2019, same reference as 1.1; I
could not check an earlier source offline). Every term is of the size of y or μ; the
score is of the size of the spread. In float32 it loses up to 2e-4 at small φ, 4.5e-3 at
φ = 1e3 and all digits at φ = 1e5 to 1e6 (1.1, 1.1e2), with negative values (table P).

### 2.2 Derivation of the centred form

1. **Partial mean.** With `g = y^α (1 − y)^β / B(α, β)` and
   `I_y(α + 1, β) = I_y(α, β) − y^α (1 − y)^β / (α B(α, β))`:
   `E[X 1{X < y}] = μ I_y(α + 1, β) = μF − g/φ`, so `E[(X − μ) 1{X < y}] = −g/φ`.
2. **First expectation.** `E|X − y| = y(2F − 1) + μ − 2E[X 1{X < y}]
   = (y − μ)(2F − 1) + 2g/φ`.
3. **Second expectation.** Legendre's duplication `Γ(2x) = 2^(2x−1) Γ(x) Γ(x + ½)/√π`
   applied to the published constant gives
   `2B(2α, 2β)/B(α, β)² = Γ(α + ½)Γ(β + ½)Γ(φ) / (√π Γ(α)Γ(β)Γ(φ + ½)) = h`,
   `h = B(½, φ) / (B(½, α) B(½, β))`, so `½E|X − X'| = h/φ`.
4. **Bulk form.** `CRPS = (y − μ)(2F − 1) + (2g − h)/φ`. `log g` is
   `_math.log_beta_prefactor` and `log h = lib(α) + lib(β) − lib(φ)` with
   `lib = log(1/B(½, ·))` (`gamma.log_inverse_beta_half`, Stirling from 10); both are
   centred, so `g` and `h` are relatively accurate.
5. **Near a bound the bulk form still cancels.** For small φ, `(y − μ)(2F − 1)` and
   `(2g − h)/φ` are each of the size of μ while the score near 0 is of the size of μ²
   (as φ → 0 the beta tends to Bernoulli(μ) on {0, 1}, and `CRPS(0) = μ²`); and
   `_math.betainc` is accurate only in absolute terms (~1e-6 in float32). Write instead,
   with `A(y) = E(y − X)₊ = (y − μ)F + g/φ`:

   ```
   CRPS(y) = 2A(y) − (y − μ) − h/φ = CRPS(0) − y + 2A(y),   CRPS(0) = E min(X, X') = μ − h/φ
   ```

6. **`A` as a positive series.** The series of the incomplete beta function is
   `F = (g/α) Σ_n m_n`, `m_0 = 1`, `m_(n+1) = m_n y (φ + n)/(α + 1 + n)`. Then
   `A = (g/α)((y − μ) Σ m_n + μ)` (since `g/φ = (g/α) μ`), and
   `A = (g y/α) Σ_n m_n (1 + n(1 − μ))/(α + 1 + n)`, all terms positive. Proof: with
   `y m_n = m_(n+1)(α + 1 + n)/(φ + n)`, the difference of the two expressions is
   `Σ_n m_(n+1) [(α + n) − n(1 − μ) − μ(φ + n)]/(φ + n) = Σ m_(n+1)(α − μφ)/(φ + n) = 0`.
   The ratio `y(φ + n)/(α + 1 + n)` lies between `yφ/(α + 1)` and `y`, so where
   `y ≤ ½` and `yφ ≤ (α + 1)/2` every ratio is at most ½: 40 terms in float32 and 64 in
   float64 leave less than `40·2^(−40)`. Near 1 the same with
   `X → 1 − X` (`β`, `1 − μ`, `1 − y`) gives `B(y) = E(X − y)₊` and
   `CRPS(y) = CRPS(1) − (1 − y) + 2B(y)`.
7. **`CRPS(0)` without cancellation.** `CRPS(0) = μ − h/φ = −μ·expm1(log(h/α))` and, with
   `ψ(x) = log(x B(½, x))` (so `lib(x) = log x − ψ(x)`, and the logs of α, β, φ cancel
   exactly), `log(h/α) = log(1 − μ) − ψ(α) − ψ(β) + ψ(φ)`.
   - `ψ(x) = lgamma(1 + x) − (lgamma(½ + x) − lgamma(½))` tends to 0 with x; below
     x = ¼ both differences come from their Maclaurin series (`lgamma1p`'s zeta series;
     `lgamma(½ + x) − lgamma(½) = Σ c_k x^k`, `c_1 = −γ − 2 log 2`,
     `c_k = (−1)^k (2^k − 1) ζ(k)/k`, radius ½, 40 terms), torch's `lgamma` up to 1, and
     `log x − lib(x)` above. Measured against mpmath (`results_checks.txt`): ≤ 1.4e-7
     relative in float32, ≤ 4.2e-15 in float64 at x from 1e-6 to 20.
   - For `α < 1 ≤ β`, `log(1 − μ) − ψ(β) + ψ(φ)` is a difference of two numbers of
     order log φ that differ by `O(α/φ)`. With `D(c, x) = lgamma(c) − lgamma(x) −
     (c − x)·digamma(x)` (`_math.lgamma_bregman`, centred) it is
     `α(digamma(β) − digamma(β + ½)) + D(φ, β) − D(φ + ½, β + ½)`, every term `O(α)`.
     The same with α, β swapped gives `CRPS(1)`.
   Steps 5 to 7 took the worst float32 error for φ ≤ 10 from 1e-4 to 7e-4 (a first run
   with the bulk form only; output not kept) to the 1.1e-5 of table P. At
   `μ = 1e-3, φ = 0.01, y = 0` the relative error of `CRPS(0)` went from 7.8e-4 (`ψ`
   without its series) to below 2e-6 (`diagnostics/diag_b2.py`).
8. **Outside [0, 1]**: `CRPS(0) − y` below 0, `CRPS(1) + (y − 1)` above 1.
9. **Subnormal targets.** `d log y/dy = 1/y` overflows below the smallest normal float.
   A positive `y` below `tiny` is raised to `tiny` with the gradient of `y` kept
   (`y + (tiny − y).detach()`): the score moves by less than `tiny`, its derivative is
   taken at `tiny`. This removed non-finite gradients at `y ~ 1e-45`.

### 2.3 Formula for the SPEC §9.5 table

| Head | `crps(p, y)` |
|---|---|
| `IndependentBeta` | with `α = μφ`, `β = (1 − μ)φ`, `F = I_y(α, β)`, `g = y^α(1 − y)^β/B(α, β)` and `h = B(½, φ)/(B(½, α)B(½, β))`: `(y − μ)(2F − 1) + (2g − h)/φ`, `log g` and `log h` centred. Near 0 (`y ≤ ½`, `yφ ≤ (α + 1)/2`) `CRPS(0) − y + 2A(y)`, `A = (gy/α)Σ m_n(1 + n(1 − μ))/(α + 1 + n)` with positive terms, `m_0 = 1`, `m_(n+1) = m_n y(φ + n)/(α + 1 + n)`; near 1 the same for `1 − X`. `CRPS(0) = −μ·expm1(log(1 − μ) − ψ(α) − ψ(β) + ψ(φ))`, `ψ(x) = log(x B(½, x))` from series that vanish at 0, the difference `ψ(φ) − ψ(β)` from `lgamma_bregman` for `α < 1 ≤ β`. `y ≤ 0`: `CRPS(0) − y`; `y ≥ 1`: `CRPS(1) + (y − 1)` |

### 2.4 Measurements

**R** (float64 against the published form at 50 digits with mpmath cdfs by continued
fraction; `mp.betainc` fails for large parameters):

```
R - float64 against the published form at 50 digits (cdfs by continued fraction),
    6 rows per (concentration, proportion, target kind); 'scipy cdf': the centred
    form with scipy's betainc in place of _math.betainc; 'quad': mpmath's
    integral of the definition against the 50-digit reference (2 rows, phi <= 100)
```

| phi | rows | centred, _math.betainc | centred, scipy cdf | published f64 | quad vs reference |
|---|---|---|---|---|---|
| 0.01 | 192 | 5.8e-15 | 5.8e-15 | 2.3e-13 | 7.3e-27 |
| 0.1 | 192 | 8.0e-15 | 8.0e-15 | 2.0e-13 | 1.2e-23 |
| 1 | 192 | 1.1e-13 | 1.1e-13 | 1.1e-13 | 2.1e-26 |
| 10 | 192 | 1.9e-12 | 1.8e-12 | 4.3e-11 | 4.9e-27 |
| 100 | 192 | 2.0e-12 | 1.9e-12 | 7.8e-12 | 8.1e-27 |
| 1000 | 192 | 4.5e-14 | 1.8e-14 | 6.8e-12 | - |
| 10000 | 192 | 9.6e-07 | 2.0e-12 | 9.6e-06 | - |
| 100000 | 192 | 1.3e-06 | 2.0e-12 | 7.3e-06 | - |
| 1e+06 | 192 | 3.7e-06 | 1.2e-11 | 9.3e-05 | - |

- The centred form in float64 reaches 1e-11 or better wherever its cdf does (column
  "scipy cdf", the same code with scipy's `betainc`).
- From φ = 1e4 the float64 error, 9.6e-7 to 3.7e-6, is `_math.betainc`'s: above
  `αβ/φ = 1000` it switches to Paulson's approximation, whose float64 error is about 5e-7
  at φ = 1e4. This is a limit of the library's cdf, not of the score.
- Quadrature of the definition agrees with the 50-digit reference to 1e-23 or better
  (φ ≤ 100).

**P** (float32 against float64; "truth": against the float64 form with scipy's cdf):

```
P - float32 against float64 on the same inputs (same code, _math.betainc), relative
    to max(score, 1e-3 sd), worst over the 4 proportions; 'truth': float32 against
    the float64 centred form with scipy's cdf; published form in float32 against the
    float64 centred form; log_prob: |lp32 - lp64| / (1 + |lp64|), inside (0, 1)
```

| phi | target | centred f32 | centred f32 vs truth | published f32 | log_prob | neg / non-finite (centred) | neg (published) |
|---|---|---|---|---|---|---|---|
| 0.01 | bulk | 4.7e-07 | 4.7e-07 | 2.2e-04 | 4.9e-07 | 0 / 0 | 0 |
| 0.01 | tail 1e-6 | 1.7e-07 | 1.7e-07 | 1.3e-04 | 0 | 0 / 0 | 0 |
| 0.01 | +10 sd | 4.1e-06 | 4.1e-06 | 5.1e-06 | 2.0e-07 | 0 / 0 | 0 |
| 0.01 | -10 sd | 6.3e-08 | 6.3e-08 | 1.9e-07 | 0 | 0 / 0 | 0 |
| 0.01 | y -> 0 | 3.5e-06 | 3.5e-06 | 1.2e-04 | 1.3e-06 | 0 / 0 | 0 |
| 0.01 | y -> 1 | 6.4e-07 | 6.4e-07 | 3.1e-04 | 1.3e-06 | 0 / 0 | 0 |
| 0.01 | y = 0, 1 | 1.8e-07 | 1.8e-07 | 1.1e-04 | 0 | 0 / 0 | 0 |
| 0.01 | outside | 1.4e-07 | 1.4e-07 | 7.5e-06 | 0 | 0 / 0 | 0 |
| 0.1 | bulk | 1.4e-06 | 1.4e-06 | 2.2e-04 | 7.3e-07 | 0 / 0 | 0 |
| 0.1 | tail 1e-6 | 1.2e-06 | 1.2e-06 | 8.0e-05 | 0 | 0 / 0 | 0 |
| 0.1 | +10 sd | 3.7e-06 | 3.7e-06 | 3.7e-06 | 2.4e-07 | 0 / 0 | 0 |
| 0.1 | -10 sd | 6.0e-08 | 6.0e-08 | 1.2e-07 | 0 | 0 / 0 | 0 |
| 0.1 | y -> 0 | 2.3e-06 | 2.3e-06 | 1.1e-04 | 1.0e-06 | 0 / 0 | 0 |
| 0.1 | y -> 1 | 3.9e-07 | 3.9e-07 | 2.2e-04 | 1.2e-06 | 0 / 0 | 0 |
| 0.1 | y = 0, 1 | 9.6e-07 | 9.6e-07 | 9.6e-05 | 0 | 0 / 0 | 0 |
| 0.1 | outside | 1.3e-07 | 1.3e-07 | 1.3e-06 | 0 | 0 / 0 | 0 |
| 1 | bulk | 5.8e-06 | 5.8e-06 | 1.2e-04 | 3.7e-07 | 0 / 0 | 0 |
| 1 | tail 1e-6 | 5.0e-06 | 5.0e-06 | 5.0e-05 | 1.5e-06 | 0 / 0 | 0 |
| 1 | +10 sd | 1.9e-06 | 1.9e-06 | 3.1e-06 | 1.5e-07 | 0 / 0 | 0 |
| 1 | -10 sd | 8.7e-08 | 8.7e-08 | 1.2e-07 | 0 | 0 / 0 | 0 |
| 1 | y -> 0 | 6.8e-06 | 6.8e-06 | 6.6e-05 | 3.3e-06 | 0 / 0 | 0 |
| 1 | y -> 1 | 6.4e-07 | 6.4e-07 | 1.3e-04 | 1.2e-06 | 0 / 0 | 0 |
| 1 | y = 0, 1 | 4.7e-06 | 4.7e-06 | 5.5e-05 | 0 | 0 / 0 | 0 |
| 1 | outside | 2.3e-07 | 2.3e-07 | 9.8e-07 | 0 | 0 / 0 | 0 |
| 10 | bulk | 1.1e-05 | 1.1e-05 | 5.4e-04 | 6.0e-07 | 0 / 0 | 0 |
| 10 | tail 1e-6 | 1.1e-06 | 1.1e-06 | 4.7e-04 | 7.1e-07 | 0 / 0 | 0 |
| 10 | +10 sd | 9.6e-06 | 9.6e-06 | 9.6e-06 | 3.1e-07 | 0 / 0 | 0 |
| 10 | -10 sd | 1.2e-07 | 1.2e-07 | 3.0e-07 | 3.1e-07 | 0 / 0 | 0 |
| 10 | y -> 0 | 1.0e-06 | 1.0e-06 | 6.1e-04 | 5.8e-06 | 0 / 0 | 0 |
| 10 | y -> 1 | 1.0e-06 | 1.0e-06 | 8.9e-06 | 6.3e-07 | 0 / 0 | 0 |
| 10 | y = 0, 1 | 1.5e-06 | 1.5e-06 | 4.4e-04 | 0 | 0 / 0 | 0 |
| 10 | outside | 5.0e-07 | 5.0e-07 | 1.9e-06 | 0 | 0 / 0 | 0 |
| 100 | bulk | 1.0e-05 | 1.0e-05 | 8.9e-04 | 1.3e-06 | 0 / 0 | 0 |
| 100 | tail 1e-6 | 1.0e-05 | 1.0e-05 | 9.3e-04 | 6.1e-07 | 0 / 0 | 0 |
| 100 | +10 sd | 1.6e-05 | 1.6e-05 | 2.2e-05 | 3.4e-07 | 0 / 0 | 0 |
| 100 | -10 sd | 1.6e-05 | 1.6e-05 | 3.4e-05 | 2.8e-07 | 0 / 0 | 0 |
| 100 | y -> 0 | 1.2e-06 | 1.2e-06 | 9.5e-04 | 2.6e-07 | 0 / 0 | 0 |
| 100 | y -> 1 | 2.9e-07 | 2.9e-07 | 2.5e-05 | 2.9e-07 | 0 / 0 | 0 |
| 100 | y = 0, 1 | 6.6e-07 | 6.6e-07 | 7.3e-04 | 0 | 0 / 0 | 0 |
| 100 | outside | 1.3e-07 | 1.3e-07 | 1.2e-05 | 0 | 0 / 0 | 0 |
| 1000 | bulk | 9.1e-06 | 9.1e-06 | 4.5e-03 | 5.4e-06 | 0 / 0 | 0 |
| 1000 | tail 1e-6 | 1.9e-05 | 1.9e-05 | 1.7e-03 | 1.6e-06 | 0 / 0 | 0 |
| 1000 | +10 sd | 4.0e-05 | 4.0e-05 | 1.3e-04 | 7.1e-07 | 0 / 0 | 0 |
| 1000 | -10 sd | 3.2e-05 | 3.2e-05 | 2.8e-04 | 8.0e-07 | 0 / 0 | 0 |
| 1000 | y -> 0 | 1.0e-06 | 1.0e-06 | 2.1e-03 | 1.4e-06 | 0 / 0 | 0 |
| 1000 | y -> 1 | 1.2e-07 | 1.2e-07 | 1.2e-04 | 2.6e-07 | 0 / 0 | 0 |
| 1000 | y = 0, 1 | 8.2e-07 | 8.2e-07 | 1.8e-03 | 0 | 0 / 0 | 0 |
| 1000 | outside | 9.9e-08 | 9.9e-08 | 1.5e-04 | 0 | 0 / 0 | 0 |
| 10000 | bulk | 4.4e-05 | 4.6e-05 | 7.4e-02 | 9.4e-06 | 0 / 0 | 0 |
| 10000 | tail 1e-6 | 6.5e-05 | 6.5e-05 | 6.6e-03 | 7.1e-06 | 0 / 0 | 0 |
| 10000 | +10 sd | 1.1e-04 | 1.1e-04 | 1.8e-03 | 2.6e-06 | 0 / 0 | 0 |
| 10000 | -10 sd | 1.3e-04 | 1.3e-04 | 3.9e-03 | 2.5e-06 | 0 / 0 | 0 |
| 10000 | y -> 0 | 9.6e-07 | 9.6e-07 | 3.6e-02 | 1.1e-06 | 0 / 0 | 0 |
| 10000 | y -> 1 | 1.4e-07 | 1.4e-07 | 5.8e-04 | 2.9e-07 | 0 / 0 | 0 |
| 10000 | y = 0, 1 | 2.8e-07 | 2.8e-07 | 6.2e-03 | 0 | 0 / 0 | 0 |
| 10000 | outside | 1.0e-07 | 1.0e-07 | 1.0e-03 | 0 | 0 / 0 | 0 |
| 100000 | bulk | 1.5e-04 | 1.6e-04 | 1.1e+00 | 1.7e-05 | 0 / 0 | 1 |
| 100000 | tail 1e-6 | 1.5e-05 | 1.5e-05 | 7.5e-02 | 2.6e-05 | 0 / 0 | 0 |
| 100000 | +10 sd | 3.2e-05 | 3.2e-05 | 3.5e-02 | 8.0e-06 | 0 / 0 | 0 |
| 100000 | -10 sd | 1.4e-07 | 1.4e-07 | 3.5e-02 | 7.0e-06 | 0 / 0 | 0 |
| 100000 | y -> 0 | 1.5e-07 | 1.5e-07 | 3.5e-02 | 1.3e-06 | 0 / 0 | 0 |
| 100000 | y -> 1 | 1.4e-07 | 1.4e-07 | 2.9e-03 | 3.9e-07 | 0 / 0 | 0 |
| 100000 | y = 0, 1 | 1.3e-07 | 1.3e-07 | 3.5e-02 | 0 | 0 / 0 | 0 |
| 100000 | outside | 1.1e-07 | 1.1e-07 | 1.2e-03 | 0 | 0 / 0 | 0 |
| 1e+06 | bulk | 4.4e-04 | 4.4e-04 | 1.1e+02 | 3.1e-05 | 0 / 0 | 282 |
| 1e+06 | tail 1e-6 | 9.3e-05 | 9.3e-05 | 6.3e+00 | 9.4e-05 | 0 / 0 | 19 |
| 1e+06 | +10 sd | 1.1e-04 | 1.1e-04 | 2.7e+00 | 1.8e-05 | 0 / 0 | 18 |
| 1e+06 | -10 sd | 1.2e-07 | 1.2e-07 | 2.8e+00 | 2.7e-05 | 0 / 0 | 28 |
| 1e+06 | y -> 0 | 1.1e-07 | 1.1e-07 | 8.2e-01 | 7.9e-07 | 0 / 0 | 0 |
| 1e+06 | y -> 1 | 1.3e-07 | 1.3e-07 | 6.4e-02 | 2.8e-07 | 0 / 0 | 0 |
| 1e+06 | y = 0, 1 | 1.2e-07 | 1.2e-07 | 1.0e-01 | 0 | 0 / 0 | 0 |
| 1e+06 | outside | 1.0e-07 | 1.0e-07 | 3.6e-02 | 0 | 0 / 0 | 0 |

- Centred form: ≤ **1.1e-5** for φ ≤ 10 in every regime (≤ 6.3e-6 for φ ≤ 0.1), 1.6e-5
  at φ = 100 (±10 sd); ≤ 6.8e-6 for targets at the bounds or towards them, ≤ 7.7e-7
  outside [0, 1], at every φ.
- φ = 1e3 to 1e6, interior targets: 9e-6 to **4.4e-4** (bulk at φ = 1e6). The float32
  `log_prob` on the same rows errs by up to 9.4e-5 there (absolute against `1 + |lp|`).
  The score's error comes from `F`: `_math.betainc` in float32 has an absolute error of
  2.5e-6 at φ = 1e4 and 1.2e-5 at φ = 1e6 (`results_checks.txt`), multiplied by
  `2|y − μ|` of a few sd against a score of about 0.2 sd. "truth" equals the
  self-comparison, so float64 `_math.betainc` is not the issue there.
- No negative and no non-finite value anywhere.
- Published form in float32: up to 9.5e-4 for φ ≤ 100, 4.5e-3 at 1e3, 7.4e-2 at 1e4,
  1.1 at 1e5 and 1.1e2 at 1e6, with negative values (column "neg (published)").

**G** (gradients):

```
G - gradients: non-finite (float32); mu d/dmu and phi d/dphi, float32 against
    float64, relative to max(|.|, 1e-3 sd); d/dy against 2F - 1 with scipy's F,
    float32 split into targets that are normal floats and subnormal ones (< 1.2e-38)
```

| phi | non-finite | d/dmu f32 | d/dphi f32 | dy f32 (normal y) | dy f32 (subnormal y) | dy f64 |
|---|---|---|---|---|---|---|
| 0.01 | 0 | 2.1e-04 | 5.9e-03 | 5.2e-06 | 3.7e-02 | 6.0e-08 |
| 0.1 | 0 | 2.1e-04 | 1.7e-03 | 3.8e-06 | 9.2e-02 | 6.1e-08 |
| 1 | 0 | 1.3e-04 | 4.6e-04 | 2.3e-06 | 1.3e-02 | 6.5e-08 |
| 10 | 0 | 2.8e-04 | 8.1e-03 | 1.2e-05 | 1.3e-01 | 1.2e-07 |
| 100 | 0 | 2.4e-04 | 1.8e-02 | 4.0e-05 | 0 | 4.0e-07 |
| 1000 | 0 | 4.4e-04 | 3.1e-03 | 7.6e-05 | 0 | 1.4e-06 |
| 10000 | 0 | 3.4e-03 | 3.0e-02 | 7.4e-04 | 0 | 4.8e-06 |
| 100000 | 0 | 1.5e-02 | 1.1e-02 | 1.1e-04 | 0 | 1.4e-05 |
| 1e+06 | 0 | 4.3e-02 | 4.6e-02 | 3.0e-04 | 0 | 4.5e-05 |

- No non-finite gradient anywhere.
- `dCRPS/dy` against `2F − 1` for normal-float targets: ≤ 1.2e-5 for φ ≤ 10, 4e-5 to
  7.4e-4 above. Autograd forms `(2F − 1) + 2(y − μ)(dF/dy − f) + …`, i.e. it is `2F − 1`
  only as far as the autograd derivative of `_math.betainc` equals the density.
  `results_betainc_grad.txt` measures that: relative error of `dF/dx` in float32 from
  5e-7 to 6.1e-5, and in float64 5.6e-6 at φ = 1e4, μ = ½ (Paulson's approximation is
  not the exact cdf, so its derivative is not the exact density). The float64 column
  from φ = 1e4 (4.8e-6 to 4.5e-5) is consistent with that origin.

| phi | mu | dF/dx f32, relative | dF/dx f64, relative | dF/da f32 vs f64, absolute | max abs dF/da |
|---|---|---|---|---|---|
| 0.01 | 0.5 | 5.1e-07 | 8.7e-15 | 2.2e-05 | 6.0e+01 |
| 10 | 0.1 | 1.0e-05 | 8.3e-13 | 6.7e-07 | 4.7e-01 |
| 10 | 0.5 | 6.8e-07 | 8.3e-13 | 2.7e-07 | 1.3e-01 |
| 100 | 0.3 | 2.5e-05 | 2.5e-14 | 1.4e-07 | 6.1e-02 |
| 10000 | 0.5 | 1.4e-05 | 5.6e-06 | 1.3e-08 | 4.0e-03 |
| 1e+06 | 0.5 | 6.1e-05 | 5.5e-08 | 7.3e-09 | 4.0e-04 |

- Subnormal targets (`y < 1.2e-38`, float32): 1.3e-2 to 1.3e-1. The derivative is taken
  at `tiny` (2.2, step 9) and, for small α, `F(tiny)` differs from `F(y)` by a factor up to
  `(tiny/y)^α`: float32 cannot resolve the mass the distribution puts below `tiny`.
- `d/dμ`, `d/dφ` float32 against float64: 1e-4 to 2e-2 for φ ≤ 1e3 and up to 4.6e-2 at
  φ = 1e6, relative to `max(|g|, 1e-3 sd)`. The same `(y − μ)·dF/dθ` term carries
  `_math.betainc`'s float32 parameter derivative (absolute error 2.2e-5 at φ = 0.01 with
  |dF/dα| up to 60, table above).

**A6** (raw-value gradients; NLL from `results_a6_nll.txt` on the same rows):

```
G' - gradient in the raw values (design 0011 A6): raw ~ N(0, s^2), y drawn from the
    head, |g32 - g64| / (1 + |g64|), 20000 rows
```

| raw scale s | beta | non-finite (f32) | zero-one inflated (M2) | non-finite (f32) |
|---|---|---|---|---|
| 1 | 1.7e-06 | 0 | 1.1e-06 | 0 |
| 3 | 8.4e-06 | 0 | 3.3e-06 | 0 |

| raw scale s | NLL (same measurement) | CRPS |
|---|---|---|
| 1 | 1.6e-06 | 1.7e-06 |
| 3 | 7.0e-04 | 8.4e-06 |

**C** (cost):

```
C - cost, 4000 elements, float32, one thread, forward + backward, median of 50
```

| head | nll | centred CRPS | published CRPS |
|---|---|---|---|
| IndependentBeta | 2.139 ms | 53.78 ms (25x) | 25.21 ms (12x) |
| IndependentZeroOneInflatedBeta | 2.241 ms | M2 106.63 ms (48x) | M1 20.76 ms (9x) |

The centred form costs 25x the NLL, twice the published form: two series of 40 terms
for the near-bound regions (both evaluated for every element under `torch.where`) and
the `ψ` series.

### 2.5 Open issues and choices

- **B1. The cdf floor.** In float32 the interior error at large φ (up to 4.4e-4 at
  φ = 1e6) and the gradient errors are those of `_math.betainc` (absolute ~1e-6 to 1e-5,
  Paulson's approximation above `αβ/φ = 1000` with ~5e-7 in float64). Options: (a)
  document the floor next to `log_prob`'s; (b) a relatively accurate tail cdf (from
  `log_betainc_lower` and its mirror) for the `(y − μ)(2F − 1)` term, which fixes the far
  tails but not the bulk at large φ; (c) a Temme expansion for large φ, which the user
  has declined before for its graph size and time (betainc Temme, 2026-12-13).
  **Recommendation: (a)**, stated as "the score is as accurate as the head's cdf", with
  the numbers of table P.
- **B2. The near-bound forms cost a factor 2.** Options: (a) keep them (they take the
  error at small φ from up to 1e-4 to 1e-6 and keep `CRPS(0)` relatively accurate at
  small μ); (b) keep only the `CRPS(0)` and `CRPS(1)` forms (bounds and outside) and use
  the bulk form inside, accepting ~1e-4 near the bounds at small φ. **Recommendation:
  (a).**
- **B3. Subnormal targets.** Keep the straight-through floor at `tiny` (2.2, step 9) or let the
  head's `_to_support` floor do it. The head already clamps targets for `log_prob`;
  the CRPS should use the same function. **Recommendation:** reuse the head's floor, and
  state in the Notes that `dCRPS/dy` below `tiny` is taken at `tiny`.
- **B4. Thresholds.** The Bregman form for `ψ(φ) − ψ(β)` is used from `β ≥ 1`; at
  `β ≥ ¼` the error at φ = 1 rose from 5.8e-6 to 9.7e-6 (measured once), so 1 was kept.
  The series of `ψ` switches at ¼. Both are measured choices, not optimised.

### 2.6 What could not be made accurate

- Interior targets at φ ≥ 1e4 in float32 (up to 4.4e-4) and the parameter gradients at
  large φ (up to 4.6e-2 against the 1e-3 sd floor): limited by `_math.betainc` (B1).
- `dCRPS/dy` for subnormal float32 targets (up to 0.13 absolute).
- In float64 the score is limited to ~4e-6 at φ ≥ 1e4 by Paulson's approximation in
  `_math.betainc`.

---

## 3. `IndependentZeroOneInflatedBeta`

Gate `(p0, pm, p1) = softmax(gate_logits)` over `{0}`, `(0, 1)`, `{1}`, and a beta with
`proportion` μ and `concentration` φ. `Z` is 0 with probability p0, 1 with p1, and the
beta X with pm.

### 3.1 Composition

**M1 (expectation form).** `CRPS = E|Z − y| − ½E|Z − Z'|` over the three parts:

```
E|Z − y|     = p0|y| + p1|1 − y| + pm E|X − y|
½E|Z − Z'|   = pm² h/φ + p0 pm μ + p1 pm (1 − μ) + p0 p1
CRPS         = p0|y| + p1|1 − y| + pm E|X − y| − pm² h/φ − p0 pm μ − p1 pm (1 − μ) − p0 p1
```

**M2 (integral split).** For `0 ≤ y ≤ 1`, `F_Z = p0 + pm F` on `[0, 1)`. Expanding
`(F_Z − 1{x ≥ y})²` below and above y and integrating:

```
CRPS = pm²·CRPS_beta(y) + p0²·y + p1²·(1 − y) + 2 p0 pm A(y) + 2 pm p1 B(y)
```

with `A = E(y − X)₊ = (y − μ)F + g/φ` and `B = E(X − y)₊ = (μ − y)(1 − F) + g/φ`: five
non-negative terms, no cancellation between them. `B − A = μ − y`; near a bound the
series of 2.2 step 6 gives the small one, and the other is it plus `μ − y`. At the
bounds:

```
CRPS(0) = pm²·CRPS_beta(0) + p1² + 2 pm p1 μ                 (then − y below 0)
CRPS(1) = pm²·CRPS_beta(1) + p0² + 2 p0 pm (1 − μ)           (then + (y − 1) above 1)
```

The table R column of Z checks M2 in float64 against M1 at 50 digits.

### 3.2 Measurements

```
Z - zero-one inflated beta: M1 (E-form) and M2 (integral split) in float32 against
    float64 M2 on the same inputs, relative to max(score, 1e-3 sd_Z), sd_Z the sd of
    the mixture; worst over proportions 0.5, 0.1, 1e-3 and all target kinds;
    R: float64 M2 against M1 at 50 digits (3 rows per cell)
```

| gate | phi | M2 f32 | M1 f32 | negative M2 / M1 | R: M2 f64 vs mp |
|---|---|---|---|---|---|
| beta-dominated (0.05, 0.9, 0.05) | 0.1 | 3.2e-06 | 1.2e-05 | 0 / 0 | 3.4e-16 |
| beta-dominated (0.05, 0.9, 0.05) | 10 | 9.5e-06 | 9.5e-06 | 0 / 0 | 1.4e-12 |
| beta-dominated (0.05, 0.9, 0.05) | 1000 | 3.7e-05 | 3.9e-05 | 0 / 0 | 1.8e-15 |
| beta-dominated (0.05, 0.9, 0.05) | 1e+06 | 2.9e-05 | 2.9e-05 | 0 / 0 | 6.7e-09 |
| balanced (0.3, 0.4, 0.3) | 0.1 | 1.8e-06 | 2.3e-06 | 0 / 0 | 2.2e-16 |
| balanced (0.3, 0.4, 0.3) | 10 | 2.8e-06 | 3.3e-06 | 0 / 0 | 1.8e-13 |
| balanced (0.3, 0.4, 0.3) | 1000 | 8.1e-06 | 1.1e-05 | 0 / 0 | 2.9e-16 |
| balanced (0.3, 0.4, 0.3) | 1e+06 | 4.5e-07 | 7.7e-07 | 0 / 0 | 8.7e-11 |
| atom at 0 dominates (0.98, 0.01, 0.01) | 0.1 | 2.2e-07 | 2.8e-05 | 0 / 0 | 4.1e-16 |
| atom at 0 dominates (0.98, 0.01, 0.01) | 10 | 2.2e-07 | 2.1e-05 | 0 / 0 | 1.0e-14 |
| atom at 0 dominates (0.98, 0.01, 0.01) | 1000 | 2.3e-07 | 1.8e-05 | 0 / 0 | 4.2e-16 |
| atom at 0 dominates (0.98, 0.01, 0.01) | 1e+06 | 2.7e-07 | 1.6e-05 | 0 / 0 | 2.1e-12 |
| tiny beta (0.4999, 2e-4, 0.4999) | 0.1 | 1.7e-07 | 3.8e-07 | 0 / 0 | 2.2e-16 |
| tiny beta (0.4999, 2e-4, 0.4999) | 10 | 1.8e-07 | 4.1e-07 | 0 / 0 | 2.2e-16 |
| tiny beta (0.4999, 2e-4, 0.4999) | 1000 | 1.7e-07 | 6.2e-07 | 0 / 0 | 2.2e-16 |
| tiny beta (0.4999, 2e-4, 0.4999) | 1e+06 | 1.7e-07 | 3.9e-07 | 0 / 0 | 1.6e-14 |
| tiny atoms (1e-6, 1 - 2e-6, 1e-6) | 0.1 | 3.0e-06 | 1.7e-04 | 0 / 0 | 2.1e-15 |
| tiny atoms (1e-6, 1 - 2e-6, 1e-6) | 10 | 9.8e-06 | 5.8e-04 | 0 / 0 | 1.8e-12 |
| tiny atoms (1e-6, 1 - 2e-6, 1e-6) | 1000 | 4.0e-05 | 4.0e-05 | 0 / 0 | 3.0e-15 |
| tiny atoms (1e-6, 1 - 2e-6, 1e-6) | 1e+06 | 4.3e-04 | 4.3e-04 | 0 / 0 | 1.4e-07 |

- M2 in float32: ≤ 1e-5 for φ ≤ 10 in every gate setting, ≤ 4e-5 at φ = 1e3; at
  φ = 1e6 up to 4.3e-4 where the beta carries the mass (tiny atoms, pm ≈ 1): the beta's
  own floor (B1). No negative value.
- M1 in float32 loses up to 5.8e-4 where `pm E|X − y|` and `pm² h/φ` cancel (tiny atoms,
  φ = 10) and 1.6e-5 to 2.8e-5 where the atom at 0 dominates (the subtraction of
  `p0|y|`-sized terms). It never went negative on the grid, but nothing in the form
  prevents it.
- Float64 M2 against the 50-digit M1: ≤ 1.8e-12 for φ ≤ 1e3; up to 1.4e-7 at φ = 1e6
  (Paulson's approximation in `_math.betainc`, as in 2.4).

A6 for the inflated head (M2), from `results_beta.txt`: 1.1e-6 at s = 1, 3.3e-6 at s = 3,
no non-finite gradient.

Cost: M2 48x the NLL, M1 9x (table C of 2.4). The prototype of M2 calls the beta
score and then recomputes the cdf, `g` and the series; computing them once should bring
it near the beta score's 25x (not measured).

### 3.3 Open issues and choices

- **Z1. M1 or M2.** M2 is accurate in every gate setting measured and non-negative by
  construction; M1 is five times cheaper but cancels when one part dominates.
  **Recommendation: M2**, with the shared pieces computed once.
- **Z2. Target at exactly 0 or 1.** M2 gives the atom terms through `p0²·y` and
  `p1²(1 − y)` continuously; no special case for `y ∈ {0, 1}` is needed beyond the beta's
  bound values.

### 3.4 What could not be made accurate

- The same as the beta (2.6), scaled by `pm²`, `2 p0 pm` and `2 pm p1`.
