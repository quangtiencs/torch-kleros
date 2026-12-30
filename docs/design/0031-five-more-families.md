# 0031 — Tweedie, log-logistic, Kumaraswamy and Dagum heads

- **Status**: accepted; implemented one head per commit (milestones below)
- **Prototypes**: the closed forms of D3 to D5 checked against mpmath quadrature
  (40 digits) before the first commit; each head's accuracy is measured by its tests
- **Date**: proposed and accepted 2026-12-21
- **Source**: the research note `research_notes/Kỹ thuật mới cho kleros/distribution_heads.md`
  (2026-12-17, fit scores 3.5 to 4.5); design 0003 for the Tweedie prototype; Dunn and
  Smyth [1] (Tweedie series), Kumaraswamy [2] and Jones [3], Dagum [4] and Kleiber [5],
  Skellam [6]. No code is taken from another library
- **Amends**: `SPEC.md` §9.1 (a head without quantiles), §9.5, §9.11 (a head without
  `transform_noise`), §9.15, §9.16 and §9.17
  (rows and lists of each head), §13 (catalog); design 0003, Q6 (Tweedie gets a cdf)

The user asked on 2026-12-21 for five families that kleros lacks: the Tweedie
distribution (non-negative with exact zeros: insurance claims, rainfall), the
log-logistic distribution (the third standard accelerated-failure-time family next to
the Weibull and log-normal), the Kumaraswamy distribution (proportions, with closed-form
quantiles, unlike the beta), the Dagum distribution (incomes and sizes, a log-logistic
with an extra shape for the lower tail) and the Skellam distribution (the difference of
two independent Poisson counts: goal differences, net changes of a count). The Skellam
head was dropped the same day (Q5, D6).

## Decisions

Decided by the user on 2026-12-21 (Q1 to Q4 below); the rest follows the heads already
in the library.

- **D1. Names and distribution parameters.**

  | Head | Distribution parameters (shape `event_shape`) | Standardisation |
  |---|---|---|
  | `IndependentLogLogistic` | `scale` (`positive`, role `scale`), `concentration` (`positive_exp`) | scale-only, the geometric mean |
  | `IndependentDagum` | `scale` (`positive`, role `scale`), `concentration` (`positive_exp`, the tail index `a`), `shape` (`positive_exp`, the lower shape `p`) | scale-only |
  | `IndependentKumaraswamy` | `concentration1` (`a`), `concentration0` (`b`), both `positive_exp` | none |
  | `IndependentTweedie(power=p)` | `rate` (`positive_exp`, role `scale`: the mean), `event_rate` (`positive_exp`: the expected number of events) | scale-only |

  The log-logistic and Dagum heads follow `IndependentWeibull` (Q1): a scale and a
  unitless shape, so that the log-logistic is the Dagum with `shape = 1`. The Kumaraswamy
  head uses the names of `torch.distributions.Kumaraswamy` (Q2), the reference of its
  tests, and raw 0 gives the uniform distribution. The Tweedie parameters are those of design 0003, D: `event_rate` keeps
  the standardisation scale-only, which the dispersion `φ` (in units of `y^(2−p)`) would
  not.

- **D2. Moments that do not exist are infinite**, element by element. The tail index of
  the log-logistic and Dagum heads comes from the network, so the mean exists only where
  `concentration > 1` and the variance where `concentration > 2`. A head cannot raise
  there without reading tensor values on the serving path (SPEC §8.6); it returns `inf`,
  as `torch.distributions.Pareto` does. `expected_excess` and `upper_cvar` are `inf`
  where the mean is; `lower_cvar` is finite for every positive support, but its closed
  form (D4) holds only where the mean exists, and it is NaN where `concentration <= 1`,
  documented and listed in §9.17 as a closed form not written yet (an incomplete beta
  function with a negative parameter).

- **D3. Log-logistic.** With `z = y/α`, `t = β log z` (`α` = `scale`, `β` =
  `concentration`, `a = 1/β`):
  - `log p = log β − log y + logsigmoid(t) + logsigmoid(−t)`, `F = sigmoid(t)`, both
    tails relative. Not `−softplus`: `torch.nn.functional.softplus` returns its input
    above 20, which drops `e^{−t}` and cost the excess 7e-10 of relative error in float64;
  - the standardisation statistic is the geometric mean of `y`, not the mean: `log y` is
    logistic, so the mean of `log y` estimates `log α` whatever `β`, where the mean of `y`
    may not exist. With the mean, the evaluation drew targets with `β < 1` and set
    `target_scale` to 4e34, so that the scale floor was coarser than every target;
  - quantile `α·exp(logit(q)/β)`, closed form (exact tier), `logit q` in Python; noise is
    standard logistic, so `rsample` exists;
  - `mean = α·πa/sin(πa)` for `β > 1`; `stddev = α·√(x(tan x − x))/sin x`, `x = πa`, for
    `β > 2`, with `tan x − x` from its Taylor series below `x = ½`, where it cancels, and
    `tan x`, `sin x` from `π/2 − x = π(β − 2)/(2β)` near `β = 2` (float32 error 3.8e-4
    without). `1 − a` is formed as `(β − 1)/β`: rounded from `a`, it carries `eps/(1 − a)`
    of relative error, which cost the float32 mean 1e-4 and the lower tail 2.7e-2 at
    `β = 1.0001`;
  - entropy `log(α/β) + 2`;
  - `expected_excess(k) = mean·I_{1−F(k)}(1 − a, a)`, one positive term; tail means
    `mean·I_{1−L}(1 − a, 1 + a)/(1 − L)` and `mean·I_L(1 + a, 1 − a)/L`, each incomplete
    beta function from the side below ½ (`_math.log_betainc_lower`), so that a small tail
    keeps its relative accuracy. Below `log x = −60` the incomplete beta function is the
    first term of its series, from `log x`, so that `F(k)` may underflow (at `β = 1e6`).
    Beyond `L = ½` the lower tail is the integral to ½ plus the binomial series of
    `(1 − v)^a` over `v ∈ [1 − L, ½]`, whose first term `c^{1−a} expm1((1 − a) log(1/(2c)))/(1 − a)`
    stays finite as `β → 1`, where the two incomplete beta functions grow as `1/(1 − a)`
    and cancel;
  - measured against mpmath for `β` from 1.0001 to 1e6 and levels from 1e-6 to
    `1 − 1e-6` (`tests/layers/heads/test_loglogistic.py`): mean 1.1e-15 (float64) and
    9e-7 (float32), stddev 2.2e-16 and 2.9e-7, upper tail mean 4.4e-15 and 2.7e-6, lower
    tail mean 5.1e-15 and 3.4e-6, excess 3.8e-13 and 5e-5 (worst just below the median at
    large `β`, where the excess is a hundredth of the mean);
  - no closed-form KL divergence; the CRPS has a closed form for `β > 1` [7] but is not
    written yet (§9.5).

- **D4. Dagum.** `F = sigmoid(t)^p`, the log-logistic's cdf to the power `p` = `shape`,
  `t = a log(y/b)`, `a` = `concentration`, `b` = `scale`, `c = 1/a`:
  - `log p = log(ap) − log y + p·logsigmoid(t) + logsigmoid(−t)`; `F = exp(p·logsigmoid(t))`;
  - quantile `b·exp(t_q/a)`, `t_q = log s − log1mexp(log s)`, `log s = log(q)/p`; noise is
    `log U`, transformed by the quantile, so `rsample` exists; the statistic is the
    geometric mean of `y`, as for the log-logistic head;
  - `mean = b·Γ(p + c)Γ(1 − c)/Γ(p)` for `a > 1`, with `lgamma(p + c) − lgamma(p)` from
    Stirling's formula, `(p − ½)log1p(c/p) + c log(p + c) − c` plus the difference of the
    remainders, so that no `lgamma` of size `p log p` cancels;
  - `stddev = mean·√expm1(D)` for `a > 2`, `D` the second differences of `log Γ` with
    step `c` at `p` and at `1 − 2c = (a − 2)/a`. Each is
    `Σ_k −log1p(−u_k²)`, `u_k = c/(x + c + k)`, a sum of positive terms: ten terms
    directly, then `Σ_j c^{2j} ζ(2j, x + c + 10)/j` with the Hurwitz zeta function from
    Euler–Maclaurin (six powers, seven Bernoulli corrections);
  - entropy `log(b/(ap)) + 1 + (1 + c)(ψ(p + 1) + γ) − c/p` (checked against mpmath:
    1e-40);
  - the integrals of the quantile function over each tail are
    `mean·I_v(p + c, 1 − c)` and `mean·I_{1−v}(1 − c, p + c)`, `v = ℓ^{1/p}`. Below
    `p = 10`, the positive series of the incomplete beta function on the side where it
    converges, `v <= (A + 1)/(A + B + 2)` or its mirror, in log space, with the terms
    left out as a geometric series and the first term from `log x` below `e^{−60}`. The
    series needs about `p/L` terms, `L = −log ℓ`: measured against mpmath, the error
    was 8e-3 at `p = 1000` and 5e-2 at `p = 1e4`. So from `p = 10`, in `w = −log u`,
    `∫ Q = b ∫ expm1(w/p)^{−c} e^{−w} dw`, and with
    `expm1(z)^{−c} = z^{−c} e^{−cz/2} exp(−c ψ(z))`, `ψ(z) = log(expm1(z)/z) − z/2`
    `= Σ_k B_{2k} z^{2k}/(2k (2k)!)`, each tail is
    `b p^c Σ_k e_k p^{−2k} λ^{c−1−2k} Γ(2k + 1 − c) {Q, P}(2k + 1 − c, λL)`,
    `λ = 1 + c/(2p)`, `e_k` the coefficients of `exp(−c ψ)`. Its terms shrink as
    `(2k/(2πp))²`; with eleven terms it is within 3e-11 of mpmath at `p = 10` and 3e-13
    from `p = 20` to `1e8`, in one call of `log_gammainc_pair` on the stacked orders.
    It is a series in `L/p`, and the coefficients of `ψ` decay as `(2π)^{−2k}` (its
    poles at `±2πi`), so it converges only for `L/p < 2π`: found in review, the lower
    tail at `p = 10` lost 4e-7 at level 1e-15, 20 % at 1e-28 and a factor of 1e6 at
    1e-60. It now serves only where `L ≤ p` (`log v ≥ −1`, 1e-14 there); beyond,
    `v ≤ 1/e` and the beta series converges with ratios below about ½, down to 1e-200
    within 1e-13;
  - `expected_excess(k) = ∫_{F(k)}^1 Q − k(1 − F(k))` (Rockafellar and Uryasev), with
    `v = sigmoid(t)` and `L = −p·logsigmoid(t)` exact. Its two terms cancel by a factor
    of about `a` far above the median: no one-term form was found, as `1 − s^p` is not a
    beta kernel unless `p = 1`;
  - measured against mpmath (`tests/layers/heads/test_dagum.py`) for `concentration`
    1.01 to 100 and `shape` 1e-4 to 1e6 with `shape + 1/concentration >= 0.01`, levels
    1e-6 to `1 − 1e-6`: mean and stddev 8e-13 (float64) and 1.1e-6 (float32), entropy
    1.6e-15 and 7.8e-7, tail means 1e-10 and 7.2e-5, excess 5.5e-11 and 1.4e-4. Outside,
    the incomplete beta function is near 1 and its complement loses digits: the lower
    tail beyond the median as `1/(a − 1)` (float32 7.7e-3 at `a = 1.0001`; the
    log-logistic head avoids it with a binomial series from ½, which `(1 − u)^{A−1}` with
    `A` up to 11 would cancel), every tail as `1/(p + c)` (float32 0.37 for the excess at
    `p = 1e-4`, `a = 1e4`), and the excess also as `a`;
  - ONNX has no `Log1p`: the exporter's `log(1 + x)` cost the standard deviation 1e-3 at
    `shape = 1000`; the head uses `_math.log1p`;
  - no KL, no CRPS (no closed form known).
  - Found with this head: `IndependentWeibull._log_ratio`, shared with the Weibull,
    right-censored Weibull and log-logistic heads, passed NaN or `inf` to the gradient
    of `scale` where `y/scale` overflows float32 (`0·inf`) or is so small that `1/ratio`
    times the upstream gradient overflows. The evaluation trained the Dagum head into
    NaN on such targets. The value is now the log of the ratio and the gradient that of
    `log y − log scale`.

- **D5. Kumaraswamy.** `F = 1 − (1 − y^a)^b`, `a` = `concentration1`, `b` =
  `concentration0`, `c = 1/a`, both `positive_exp` with no role, so no standardisation
  and raw 0 is the uniform distribution:
  - `log p = log(ab) + (a − 1) log y + (b − 1)·log1mexp(a log y)`, the cdf as
    `−expm1(b·log1mexp(a log y))` and the survival function as `exp(b·log1mexp(a log y))`.
    torch's `Kumaraswamy.log_prob` composes transforms and is off by 1e-6 near `y = 1`
    in float64, so the tests compare with this closed form;
  - quantile `exp(log1mexp(log1p(−q)/b)/a)`, exact tier; the noise is `log U`, the log
    survival level, through the same formula, so `rsample` exists and `safe_value` is
    the median;
  - `mean = Γ(1 + c)Γ(1 + b)/Γ(1 + b + c) = (cb/(c + b))·B(c, b)`, `log B` centred with
    Stirling's formula and `a log(a/s)` as `−a log1p(b/a)`, so a tiny `b` or `c` loses
    nothing;
  - `stddev = mean·√expm1(D)`, `D = g(0) − g(b)`,
    `g(x) = log Γ(1 + x + 2c) − 2 log Γ(1 + x + c) + log Γ(1 + x)`. Up to `c = 2`,
    `Σ_k log1p(P_k)` with `P_k` a product of positive factors, ten terms directly and the
    rest as `Σ_j c^{2j}(ζ(2j, X) − ζ(2j, X + b))/j`, each power difference
    `X^{−m}·(−expm1(−m log1p(b/X)))`. Above `c = 2` the logs of the moments, which
    cancel as `b` vanishes: float32 lost everything at `a = 0.4`, `b = 1e-8` (a factor
    of 12). So below `b = 0.1` the series
    `D = −b g′(0) − Σ_{n≥2} (−b)^n/n (ζ(n) − 2ζ(n, 1 + c) + ζ(n, 1 + 2c))`, sixteen
    terms, measured within 2e-6 (float32) and 3e-13 (float64) over `a` from 1e-4 to ½
    and `b` from 1e-8 to 1;
  - entropy `(1 − 1/b) + (1 − c)(ψ(b + 1) + γ) − log(ab)` [3];
  - `expected_excess(k) = mean·I_{1−k^a}(b + 1, c)`, one positive term; tail means
    `mean·I_v(b, 1 + c)/(1 − ℓ)` and `mean·I_{1−v}(1 + c, b)/ℓ`, `v = (1 − ℓ)^{1/b}`, by
    the incomplete beta series of the Dagum head (D4);
  - from `b = 10` the series needs about `b` terms, so, as for the Dagum head, in
    `w = −log(1 − u)`: `(−expm1(−w/b))^c e^{−w} = g(w/b) e^{−w(1 + c/(2b))}` with
    `g(z) = (expm1(z) e^{−z/2})^σ = z^σ exp(σψ(z))`, `σ = c`. `_gamma_expansion(p, σ, τ, L)`
    is the shared form, `p^{−σ} Σ_k e_k(σ) p^{−2k} λ^{−s_k} Γ(s_k){Q, P}(s_k, λL)`,
    `s_k = σ + 2k + 1`, `λ = 1 + τ/p`: Dagum is `σ = −c`, `τ = c/2`, the Kumaraswamy
    tails `σ = c`, `τ = c/2` at `L = −log(1 − ℓ)`, and its excess, in
    `t = −b log(1 − s)`, `(c/b)` times `σ = c − 1`, `τ = (c + 1)/2` above
    `T = −b log(1 − k^a)`. The terms shrink as `c(c + 2k)²/(24b²k)` for large `c`, so
    the expansion is used only while `c ≤ b^{2/3}`, the series elsewhere. And, as for
    the Dagum head, only where `−log v ≤ 1` (the excess: `T/b = −log(1 − k^a) ≤ 1`):
    found in review, the excess at `a = 2`, `b = 20` lost 3e-8 at `T/b = 3` and 10 %
    at 6, thresholds above the quantile at `1 − 1e-6`. Beyond, `1 − k^a ≤ 1/e` and the
    beta series converges fast (1e-13 up to `T/b = 30`);
  - measured against mpmath (`tests/layers/heads/test_kumaraswamy.py`) for both
    concentrations from 0.01 to 1e4, levels 1e-6 to `1 − 1e-6`: mean 1.6e-12 (float64)
    and 4.4e-6 (float32), stddev 8.3e-13 and 3.3e-6, entropy 4.6e-16 and 1.4e-6, tail
    means 2.5e-12 and 1.7e-5, excess 2.3e-11 and, for `concentration1` up to 100,
    3.2e-5. Above it the float32 excess grows with `a` (5.8e-4 at `a = 1000`, 3.4e-2 at
    1e4): with `c` small and `1 − k^a` near 1, `I` is the complement of a value near 1,
    and the series on the other side has a second parameter `b + 1 > 1`;
  - no closed-form KL within the family; the CRPS is closed form in incomplete beta
    functions and is not written yet (§9.5). *Amended by design 0026, Q7*: the CRPS of
    the log-logistic, Dagum and Kumaraswamy heads is not implemented, by decision.

- **D6. Skellam: dropped** (Q5). `Y = N₊ − N₋`, `N± ~ Poisson(μ±)` independent [6].
  Its uses are few (goal differences, price changes in ticks, differences of photon
  counts), and `IndependentDiscreteLaplace` already serves signed integers, with a
  closed-form cdf, quantiles and CRPS. The head would have cost the most of the five:
  `_math.log_bessel_iv_scaled` with a tensor order (shared with the von Mises heads),
  and a cdf and integer quantiles of fixed graph size to be found by a prototype (the
  integral of the Marcum Q function over fixed nodes, a search bracketed by Bernstein's
  inequality). It can be revisited if a user needs it.

- **D7. Tweedie** (design 0003 with Q3 and Q4): `power` is a fixed Python float in
  `(1, 2)`, `α = (2 − p)/(p − 1)` and the gamma scale `γ = μ/(λα)`:
  - `log_prob` is `−λ` at 0 and, above, the log-sum of the terms
    `−j φ(λ/j) − jα φ(λy/(μj)) − r(j) − r(jα) − log 2π + ½ log α − log y`, with
    `φ(r) = r − 1 − log r` and `r` the Stirling remainder: `log Pois(j; λ)` plus the
    gamma log density, centred, so that no `lgamma` of a large argument cancels. The
    window holds 128 values of `j` around the mode `j* = λ(y/μ)^{2−p}`; where the terms
    spread over more than 128 integers, beyond ±8.5 of their standard deviations
    `√(j*/(1 + α))`, it steps by `h > 1` and the sum is `h` times the sum of the terms,
    which vary smoothly in `j` there. Design 0003 measured 64 consecutive terms (P4);
    with the stride 64 terms kept 1e-13 up to `λ = 1e6`, except where the window starts
    to stride while `j = 1` lies a few standard deviations below the mode, the sum
    over integers then differing from the strided one near its lower end: 5.5e-9 at
    `p = 1.9` and 1.1e-7 at `p = 1.95`, at `j* = 16`. With 128 terms that edge lies 7
    standard deviations out, and the error stays below 3e-13;
  - the cdf is `e^{−λ} + Σ_j Pois(j; λ) P(jα, y/γ)` (SPEC §9.1 asks every ordered head
    for one, for the PIT and calibration of §17). Its terms follow the Poisson weights
    up to `λ` and fall with `P(jα, ·)` beyond the density's mode, so a first pass of 128
    terms over `[min(λ, j*) − w, max(λ, j*) + w]`, `w = 8.5(√max(λ, j*) + 1)`, finds
    those above `e^{−40}` of the largest, and a second puts the 128 terms there; 256
    calls of `_math.log_gammainc_pair` per element. A first span of `±8.5√(j*/(1 + α))`
    alone lost the Poisson bulk (1e-2 at `λ = 314`, `p = 1.05`);
  - `mean = μ`, `stddev = μ/√(λ(2 − p))`, `safe_value` the mean, scale-only
    standardisation over every `y`, zeros included (the mean of `y` estimates `μ`);
  - **no quantiles** (Q3): `quantile`, `base_noise` and `transform_noise` raise
    `NotImplementedError` with one reason, the class attribute `_quantile_error`, which
    the base class checks; `default_quantiles()` is `()`. A Poisson number of gamma
    amounts is no fixed map of standard noise without the inverse cdf, so there is no
    `transform_noise` either (SPEC §9.11), and `sample` draws `N` with `torch.poisson`
    and `Gamma(Nα, γ)`. The estimate of the CVaR from samples, in the message of the
    base class, takes `z.quantile(level, dim=0)` for such a head;
  - no entropy (mixed), CRPS (a double series), KL or tail risk: the excess is a series
    of incomplete gamma functions like the cdf, not written, and the CVaR would need
    quantiles (§9.17). The summary `zero_prob` of design 0003 is not added: it is
    `cdf(p, 0)`;
  - measured against mpmath (`tests/layers/heads/test_tweedie.py`, the series over every
    `j` within 14 standard deviations of the mode at 30 digits; the cdf with its own
    incomplete gamma function), `p` from 1.05 to 1.98, `λ` from 0.05 to 1e6 and `y`
    from 1e-6 to 20 times the mean: the log density within 5.4e-13 (float64) and 9.1e-5
    (float32, at `λ = 1e6`, against the reference at the float32 inputs), relative to
    `max(1, |log f|)`; the cdf, `λ` up to 1e4, within 4.2e-13 and 1.8e-5 relative. The
    tests check powers 1.05, 1.5 and 1.95 at the bounds of the Notes, 1e-12 and 1e-4.

## Questions

Decided by the user on 2026-12-21.

| # | Question | Decision |
|---|---|---|
| Q1 | Log-logistic and Dagum: `scale` + `concentration` as the Weibull, or `loc`, `scale` of `log y` as the log-normal? | as the Weibull (D1) |
| Q2 | Kumaraswamy: `concentration1`, `concentration0` as torch, or median and precision? | as torch (D1) |
| Q3 | Tweedie: quantiles by Newton on the series cdf, or a cdf without quantiles? | a cdf, no quantiles (D7) |
| Q4 | Tweedie: `power` fixed or learned? | fixed (D7) |
| Q5 | Skellam: implement, or leave signed integers to `IndependentDiscreteLaplace`? | dropped: few applications (D6) |

## Milestones

Each head is one `feat(heads)` commit with everything of AGENTS.md, "Adding a layer",
in this order, from the closed forms to the series:

1. `IndependentLogLogistic` (with this record).
2. `IndependentDagum`.
3. `IndependentKumaraswamy`.
4. `IndependentTweedie`.

## References

1. Dunn, P. K. and Smyth, G. K. (2005). Series evaluation of Tweedie exponential
   dispersion model densities. *Statistics and Computing* 15(4), 267–280.
   doi:10.1007/s11222-005-4070-y
2. Kumaraswamy, P. (1980). A generalized probability density function for double-bounded
   random processes. *Journal of Hydrology* 46(1–2), 79–88.
   doi:10.1016/0022-1694(80)90036-0
3. Jones, M. C. (2009). Kumaraswamy's distribution: a beta-type distribution with some
   tractability advantages. *Statistical Methodology* 6(1), 70–81.
   doi:10.1016/j.stamet.2008.04.001
4. Dagum, C. (1977). A new model of personal income distribution: specification and
   estimation. *Économie Appliquée* 30(3), 413–437.
5. Kleiber, C. (2008). A guide to the Dagum distributions. In *Modeling Income
   Distributions and Lorenz Curves*, 97–117. Springer. doi:10.1007/978-0-387-72796-7_6
6. Skellam, J. G. (1946). The frequency distribution of the difference between two
   Poisson variates belonging to different populations. *Journal of the Royal
   Statistical Society* 109(3), 296. doi:10.2307/2981372
7. Taillardat, M., Mestre, O., Zamo, M. and Naveau, P. (2016). Calibrated ensemble
   forecasts using quantile regression forests and ensemble model output statistics.
   *Monthly Weather Review* 144(6), 2375–2393. doi:10.1175/MWR-D-15-0260.1
