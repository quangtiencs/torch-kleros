# 0043 — The gradients of `betainc` in its shapes: measured, kept as they are

- **Status**: measured 2026-12-26; no change to the code
- **Prototypes**: `grad.py` next to this file, its output in `results/grad.txt`
- **Date**: 2026-12-26
- **Follows**: designs 0039, 0040 and 0042 (the methods of `betainc`); experiment 3 of
  the plan of special functions after release 0.24.0
- **Amends**: nothing; adds `test_betainc_gradients_follow_the_value`

## Context

`_math.betainc(a, b, x, y)` is differentiated by autograd through its methods: the
series where `min(a, b) < 1`, TOMS 708's continued fraction `bfrac` for both shapes of at
least 1, `bgrat` for `b < 1 ≤ a` beyond `x = 1/2`, and Paulson's approximation above the
switch. Its gradient in `a` and `b` trains the CRPS of the beta, zero-one-inflated beta,
binomial and negative binomial heads, and its gradient in `x` is the density. Boik and
Robinson-Cox (1998) give these derivatives in closed form, as series of their own. The
question: is autograd accurate enough, or does `betainc` need its own derivatives?

## Measurement

`grad.py` compares autograd's `dI/da`, `dI/db` and `dI/dx` with mpmath (30 digits,
`mpmath.diff` for the shapes, the density for `x`), or with central differences of
scipy's `betainc` where mpmath's series does not converge: shapes of 1e5 to 1e7, and 73
of the 100 points of the last row. Those differences are good to about 3e-5, which
bounds the float64 cell of that row; on its 27 points with mpmath the error is 5e-14 to
3e-12. The points run from the bulk to levels of 1e-8 in both tails, per method and
dtype. Each cell is the largest error where `I ≤ 1/2`, relative, then above 1/2, relative to
`max(1, |gradient|)` (`results/grad.txt`, torch 2.15.0):

| method | float64 `da`, `db`, `dx` | float32 `da`, `db`, `dx` |
|---|---|---|
| series, `min(a, b) < 1` | 3e-12 / 2e-13 | 5e-6 / 8e-4 |
| `bfrac`, `a, b` in [1, 3e3] | 1e-12 / 5e-13 | 3e-6 / 6e-6 |
| `bgrat`, `b < 1`, `a` in [8, 1e5], `x > 1/2` | 1e-13 / — | 7e-6 / — |
| Paulson, `a, b` in [1e5, 1e7] | 1e-3 / 7e-6 | 1e-3 / 5e-4 |
| `h` in [1e3, 5e4] (Paulson in float32 only) | 3e-5 / 7e-8 (the differences' own error) | 3e-3 / 9e-5 |

Every gradient is finite. The gradient keeps the accuracy of the value: relative on the
side `betainc` keeps relative (`I ≤ 1/2`), absolute above it, where the complement of a
result near 1 is not resolved and neither is its derivative. In float32 the `1 − I`
region of design 0040 (`b < 1`, `a < 3`, `x > 1/2`) loses relative accuracy in the
gradient as in the value (2e-4 for `da` on the scratch grid). Paulson's approximation
has an absolute error of 2e-7 in float64 and 1.3e-5 in float32; its derivative is
relative to 1e-3 to 3e-3 (3e-3 just above the float32 switch, `h = 1000`), as the
derivative of an approximation is, and an optimiser does not see that.

Two pitfalls of the measurement, kept in `grad.py`: an upper tail must be made from `y`
itself (`x = 1 − y` rounds to 1 for small shapes), and the reference must be taken at
`x + y = 1` from the side `betainc` reads. Rounded separately to float32, `x` and `y`
move the density of `Beta(5e6, 7e6)` by 45 %: `(a/x) δx` is 0.4 in the log.

## Decision

No closed-form derivatives: autograd through the methods is as accurate as the value,
and the derivatives of Boik and Robinson-Cox would add a series per shape to a graph
that design 0042 has just made smaller. `test_betainc_gradients_follow_the_value`
keeps the bounds: relative 1e-10 and 1e-4 where `I ≤ 1/2`, 1e-11 and 2e-3 above,
outside Paulson's approximation.

## Addendum: a large incoming gradient

The grid above passes a gradient of 1 to `betainc`. The CRPS of a negative binomial head
of mean `mu` passes `2 mu`, and the partial numerators of the continued fraction were
`k_n (x x)`, with `k_n` growing as `b^2` (1e28 at `b = 1e14`): the backward of that
product multiplies the incoming gradient by `k_n` before `x`, which overflowed float32
(`inf` and NaN in the gradient of `CRPSLoss` at a mean of 2.4e14, from 0.24.1 on). They
are now `(k_n x) x`, the same two products, whose backward meets `x` first.
`test_betainc_gradients_stay_finite_under_a_large_incoming_gradient` passes 1e14 at `b`
up to 1e14 and agrees with float64 to 1e-4.

## References

1. Boik, R. J. and Robinson-Cox, J. F. (1998). Derivatives of the incomplete beta
   function. *Journal of Statistical Software* 3(1). doi:10.18637/jss.v003.i01.
2. DiDonato, A. R. and Morris, A. H. (1992). Algorithm 708: Significant digit computation
   of the incomplete beta function ratios. *ACM Transactions on Mathematical Software*
   18(3), 360–373. doi:10.1145/131766.131776.
