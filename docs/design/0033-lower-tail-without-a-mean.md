# 0033 — The lower tail mean of the log-logistic and Dagum heads without a mean

- **Status**: accepted; implemented
- **Date**: decided and implemented 2026-12-22
- **Amends**: design 0031, D2 (the lower tail mean was NaN wherever the mean does not
  exist); `SPEC.md` §9.16 (the rows of `IndependentLogLogistic` and `IndependentDagum`,
  "Without a mean") and §9.17

`SPEC.md` §9.17 listed the lower conditional value at risk of `IndependentLogLogistic`
and `IndependentDagum` where `concentration <= 1` as a closed form not written yet. There
the mean is infinite, so the excess and the upper tail mean are `inf`, but the lower
tail mean `(1/ℓ) ∫_0^ℓ Q(u) du` is finite for every level `ℓ < 1`: the support is
positive and the quantile function is bounded below the level. The heads returned NaN.

## The integral

For the Dagum distribution with scale `b`, `a` = `concentration`, `p` = `shape` and
`c = 1/a`, the quantile function is `Q(u) = b (v/(1 − v))^c` with `v = u^{1/p}`, so

    ∫_0^ℓ Q(u) du = b p ∫_0^v w^{A−1} (1 − w)^{B−1} dw = b p B_v(A, B),
    A = p + c,  B = 1 − c,  v = ℓ^{1/p}.

The log-logistic head is the case `p = 1`. With a mean (`a > 1`) `B > 0` and the heads
write this as `mean · I_v(A, B)`, the regularised incomplete beta function times
`B(A, B)`. Without one `B <= 0`: `B(A, B)` is infinite, and `I_v` is not defined, but the
integral `B_v(A, B)` itself is finite for `v < 1`. That was the missing piece.

## Decision

The user chose on 2026-12-22, among a recurrence, a fixed quadrature and postponing, to
serve the range `1/2 < concentration <= 1` with closed forms (`B ∈ (−1, 0]`), and to keep
NaN below. The recurrence proposed then (`B_v(A, B)` from `B_v(A − 1, B + 1)` by
integration by parts) divides by `B`, which vanishes at `concentration = 1`; the
implementation uses two series instead, over the same range, with no division by `B`:

1. **Up to `w = 1 − u*`**, `u* = min(1/2, 1/(A − 1))`: the positive series of the
   unnormalised function,
   `B_v(A, B) = v^A (1 − v)^B / A · Σ_n Π_{j<n} v (A + B + j)/(A + 1 + j)`, which needs
   no `B(A, B)`: `A + B = p + 1 > 0`, so every term is positive, and their ratios stay
   below `v`. This is `_log_betainc_series` of the Dagum head with `log B = 0`.
2. **Beyond**, that value at `1 − u*` plus, in `u = 1 − w`, the integral of
   `u^{B−1} (1 − u)^{A−1}` from `1 − v` to `u*`, by the binomial series of
   `(1 − u)^{A−1}`: `Σ_n d_n (u*^e − lo^e)/e`, `e = n + B`, `d_n` the binomial
   coefficients. Where `|e log(u*/lo)| < 1` a term is
   `d_n lo^e span exprel(e span)`, `span = log(u*/lo)`, finite as `e` vanishes: at
   `concentration = 1` for `n = 0`, near `concentration = 1/2` for `n = 1`; elsewhere it
   is the difference itself, since `lo^e expm1(e span)` overflows to `0 · inf` far out.
   With `u* (A − 1) <= 1` the terms sum to at most `(1 + u*)^{A−1} <= e` times the value.

The split at `u* = 1/(A − 1)` keeps the binomial terms small for a large `shape`, but the
positive series then runs up to `w = 1 − 1/(A − 1)`, where it needs about `37 (A − 1)`
terms in float64: beyond the 512 of `_log_betainc_series` (with a geometric estimate of
the rest) it loses digits. Measured against `mpmath.betainc(A, B, 0, v,
regularized=False)` at 40 digits, for `a` from 0.5001 to 1 and levels from 1e-6 to
`1 − 10^{-6}` (the error of the log, that is the relative error):

| `shape` | float64 | float32 |
|---|---|---|
| 0.1 to 20 | ≤ 5.7e-14 | ≤ 1.2e-5 where the log is about −300 (`|log|·eps`), else ≤ 6e-6 |
| 22 to 30 | ≤ 3.5e-12 | ≤ 2.6e-6 |
| 100 | 1.3e-5 | 1.2e-5 |
| 1000 | 0.036 | 0.036 |

So the Dagum head serves the lower tail mean without a mean for `shape <= 20`
(`_HEAVY_SHAPE_MAX`) and NaN above; the log-logistic head always has `shape = 1`. A
larger shape needs the expansion of design 0031, D4 with `σ = −c`, whose first order
`1 − c <= 0` needs the incomplete gamma function `Γ(s, x)` of a non-positive order, which
`_math` does not have. Both stay in `SPEC.md` §9.17.

## As implemented

- `src/kleros/layers/heads/dagum.py`: `_exprel`, `_heavy_lower_log` (the two series, in
  log space so that a value below the smallest float keeps its exponent) and
  `_heavy_lower_tails`, which the `_tail_means` of both heads call for the lower tail
  where the mean does not exist; stand-ins `a = 3/4`, `shape = 1` keep the branch not
  taken finite, so gradients stay finite.
- The head tests compare with mpmath: `test_loglogistic.py` within 2e-14 (float64) and
  5e-6 (float32) for `concentration` from 0.5001 to 1; `test_dagum.py` within 1e-13 and
  1e-5 for shapes from 1e-4 to 20, where the value is above the smallest normal number.
  Both check continuity across `concentration = 1` (relative 1e-7 for a step of 1e-9),
  NaN for `concentration <= 1/2` and for `shape > 20`, and finite gradients. The contract
  (`tests/layers/heads/cases.py`, `lower_exists`) checks the elements without a mean
  against the integral of scipy's cdf.
