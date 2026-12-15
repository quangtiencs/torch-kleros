"""Exact coefficients of the large-concentration expansions (sympy, rationals).

D(k) = E d(X, X') / 2 = R(1/k) / sqrt(pi k), R = N(e) / C(e)^2 with e = 1/k, where
  C(e) = sum_m c_m (e/8)^m,  c_m = ((2m-1)!!)^2 / m!   (i0e(k) sqrt(2 pi k) ~ C)
  N(e) = sum_{m,p} c_m 16^-m h_{m,p} p! 4^-p e^(m+p),
  h_{m,p} = [s^(2p+1)] asin(s) (1-s^2)^(-1/2) (1-2s^2)^(-1/2-m).
Prints the coefficients of R up to e^L, and m_k, beta_j used by M1 and Q.
"""
import sympy as sp

L = 12
s, e = sp.symbols("s e")

def dfact(n):
    return sp.factorial2(n) if n > 0 else 1

c = [sp.Rational(dfact(2 * m - 1) ** 2, sp.factorial(m)) for m in range(L + 1)]
C = sum(c[m] * (e / 8) ** m for m in range(L + 1))
N = 0
for m in range(L + 1):
    h = sp.series(sp.asin(s) / sp.sqrt(1 - s**2) * (1 - 2 * s**2) ** (-sp.Rational(1, 2) - m),
                  s, 0, 2 * (L - m) + 3).removeO()
    for p in range(L - m + 1):
        hp = h.coeff(s, 2 * p + 1)
        N += c[m] / 16**m * hp * sp.factorial(p) / 4**p * e ** (m + p)
R = sp.series(N / C**2, e, 0, L + 1).removeO()
coef = [sp.nsimplify(R.coeff(e, l)) for l in range(L + 1)]
print("R coefficients (D = R(1/k)/sqrt(pi k)):")
for l, v in enumerate(coef):
    print(l, v, float(v))
print("m_k = 4^k (k-1)! / (k binom(2k,k)):")
for k in range(1, 13):
    v = sp.Rational(4**k * sp.factorial(k - 1), k * sp.binomial(2 * k, k))
    print(k, v, float(v))
