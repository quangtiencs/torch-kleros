# 0013 — A Student-t head with learned degrees of freedom

- **Status**: accepted, implemented
- **Prototypes**: measured (appendices A and B, code in `0013/`); the library in
  "As implemented"
- **Date**: proposed and accepted 2026-12-09
- **Source**: the Fisher information of the Student-t from Lange, Little and Taylor [1];
  its decay in `ν` from Fonseca, Ferreira and Migon [2]; the series of the gamma ratio
  from [3]. No code is taken from another library
- **Amends**: `SPEC.md` §5 (sources), §13 (catalog); `kleros.serving` (the exporters
  enter the head's `_export_constants`)

Every Student-t head of kleros fixes `df`: `IndependentStudentT`, `IndependentSkewStudentT`,
`IndependentMixtureStudentT`, the multivariate heads and the copula. A fixed `df` lets the
quantile constants, the CRPS constants and the branches of the tail series be Python
floats, computed once, and no gradient in `df` is ever needed. The cost is that the user
has to know how heavy the tails are.

This design adds one head, `kleros.layers.IndependentStudentTLearnedDf`, that learns `ν`
from the data, one value per element of the target, shared by every row.
`IndependentStudentT` stays as it is.

Goal: the head, with `log_prob`, `cdf`, `mean`, `stddev`, quantiles and `rsample`, stable in
float32 for `ν` from 2 to 1000, and exported to ONNX and `.pt2` with quantiles that are
arithmetic only.

## The model

For one element, with `μ` = `loc` and `σ` = `scale` from raw and `ν` from the head:

```
log p(y) = C(ν) − log σ − (ν + 1)/2 · log1p(z² / ν),      z = (y − μ) / σ
C(ν)     = lgamma((ν + 1)/2) − lgamma(ν/2) − ½ log(ν π)
```

`ν` comes from a weight `θ` of shape `event_shape` through a bounded log link:

```
θ_max = log(ν_max − ν_min − δ)
θ_eff = θ_max − softplus(θ_max − θ)
ν     = ν_min + δ + exp(θ_eff)          ν_min = 2, ν_max = 1000, δ = 1e-6
```

`θ` starts at the value that gives `ν = 5`.

## Decisions

- **D1 — A new head, not a rewrite of `IndependentStudentT`.** A learned `ν` is a tensor,
  and the log cdf pair (the copula marginals) and the CRPS of the fixed-`df` head use the
  series of Hill, whose branches and coefficients are Python floats of `df`, and the CRPS
  would need the gradient of the incomplete beta function in `df`. Rewriting the head
  would lose them, and `df ≤ 2`, and would break
  `VariationalRegressionStudentT`, which builds an `IndependentStudentT(df=...)` for its
  formulas. A `df="learned"` option on the old head would make its summaries and its
  constraints depend on a mode; a head declares fixed `param_specs()` (§5).
- **D2 — `ν` is a distribution parameter with `source="head"`**, of shape `event_shape`,
  as the `cutpoints` of `IndependentOrdinalLogistic`. It is unitless, so standardisation
  leaves it unchanged, and `init_bias_` does not touch it.
- **D3 — The network gives `scale` (link A).** `params["scale"]` means what it means in
  `IndependentStudentT` and `torch.distributions.StudentT`, the reference of the tests.
  Two other links were measured and not adopted ("Not adopted"): B, where the network
  gives `stddev`, and C, the orthogonal link `scale = s · ν / (ν + 1)`.
- **D4 — `ν_min = 2`, so `stddev` always exists.** `mean` and `stddev` are served for every
  value of the weights; `stddev = scale · √(ν / (ν − 2))`. Tails heavier than `ν = 2`
  need `IndependentStudentT` with a fixed `df`, which the head's Notes say. `δ` guards
  against `exp` underflowing to `ν = 2` exactly, where `stddev` is infinite; it is a
  constant, not `min_positive`, which is the floor of `scale` relative to `target_scale`.
  `ν_min`, `ν_max` and the start `ν = 5` are not arguments.
- **D5 — `C(ν)` by its series for `ν ≥ 20`:**
  `C(ν) = −½ log 2π − 1/(4ν) + 1/(24ν³) − 1/(20ν⁵)`, from the series of
  `log Γ(x + ½) − log Γ(x)` [3]. It is within 1.2e-10 of `C` at `ν = 20`, value and
  derivative (appendix A, F2). In float32, the difference of the two `lgamma` loses
  1.2e-4 nats at `ν = 1000` and 4.6 % of the gradient in `ν` (F3), which is all of the
  signal there, since `∂C/∂ν ≈ 1/(4ν²)`. float64 is not an option: MPS lacks it. Both
  branches are evaluated on a harmless argument of the other side, so neither leaks a
  non-finite gradient through `torch.where`.
- **D6 — The tail term is `log1p(z² / ν)`, as in `IndependentStudentT`.** It overflows
  only beyond `|z| ≈ 1e19`.
- **D7 — Quantiles are `loc + scale · t_q(ν)`, with `t_q` from `_math.student_t_ppf` in
  float64.** In eager mode, `t_q` is computed on each call from `ν.detach()`, one
  bisection per level and element of `event_shape`; the quantiles have no gradient in
  `ν`. The exporters enter `_export_constants` (as the sparse GP heads do), which freezes
  `t_q` as a constant of shape `(levels, *event_shape)`: the graph holds `loc + scale · t_q`
  and no special function. Nothing is cached on `eval()`: it would be hidden state (§4),
  stale after `load_state_dict` or an optimiser step.
- **D8 — `sample` and `rsample` from `z / √(g)`, `g ~ Gamma(ν/2, ν/2)`**, drawn directly
  (`_sample_direct`, as the gamma head) with `ν` from `params["df"]`. `Gamma.rsample`
  differentiates in its concentration (implicit reparameterisation), so samples carry a
  gradient in `ν`. `base_noise` draws standard Student's t noise for the head's current
  `ν`, which is a weight, constant in an exported graph; a served program takes that noise
  as input, as for the fixed-`df` head.
- **D9 — A cdf, no CRPS.** The cdf of `IndependentStudentT`,
  `_math.betainc(ν/2, ½, ν/(ν + z²), z²/(ν + z²))`, takes `ν` as a tensor, so the head
  serves it unchanged (the first version of this record said otherwise). The CRPS would
  need the gradient of the incomplete beta function in `ν`: `has_crps` is `False`, and
  the error of `CRPSLoss` points to `NLLLoss`. No log cdf pair, so the head is not a
  copula marginal. *Amended by design 0026, Q6*: automatic differentiation of
  `_math.betainc` now gives that gradient, and the head has `has_crps`.

## Not adopted (measured)

- **Link B, the network gives `stddev`** and `scale = stddev · √((ν − 2) / ν)`. It was
  proposed as an orthogonalisation of `scale` and `ν`; it is not one. The asymptotic
  correlation of the estimates of `log scale` and `ν` is −0.68 at `ν = 5` and −0.996 at
  `ν = 2.2`, against +0.68 and +0.61 for A (F1). It also forces `ν_min ≥ 2` on any future
  change of D4.
- **Link C, `scale = s · ν / (ν + 1)`.** From `I_{log σ, ν} = −2 / ((ν + 1)(ν + 3))` [1],
  the reparameterisation `log σ = log s + log g(ν)` is orthogonal when
  `d log g / dν = 1 / (ν (ν + 1))`, which gives `g = ν / (ν + 1)`; F1 confirms a
  correlation of 0 for every `ν`. It does not train faster (appendix B): with Adam and an
  MLP, A, B and C reach the same test NLL within the spread of the seeds, in the same
  number of steps. The network, not the geometry of `(σ, ν)`, sets the pace.
- **Splitting `log(1 + t²)` into `log1p(t²)` for `t ≤ 1` and `2 log t + log1p(t⁻²)`
  beyond.** `torch.where` evaluates both branches: the gradient at `t = 0` is NaN (F4),
  and a masked target sits at `z = 0`. D6 needs no split.
- **Caching `t_q` on `eval()`** (D7).

## Findings

- **`ν` is weakly identified above about 20** (appendix B). The Fisher information of `ν`
  decays as `ν⁻⁴` (`ν⁴ I(ν)` goes from 1.06 at 2.2 to 3.37 at 100, F1; [2]), and the log
  link only turns that into `ν⁻²`. After 4000 steps, three seeds on data with `ν = 30`
  learn 19, 21 and 47; on normal data 41, 54 and 90. The test NLL differs by less than
  0.005 nats between them. The user guide says that a learned `ν` above about 30 means
  "close to normal", not a measured value.
- **The soft ceiling is never reached in practice.** On normal data `ν` drifts slowly and
  stays far below 1000; the ceiling only bounds the weight.
- **Heavy tails are learned fast.** With `ν = 2.5` or 4, `ν` is within 10 % of its final
  value in 400 to 1200 steps, before the test NLL settles.

## Verification

- **Reference** (float64, `rtol=1e-6`): `log_prob`, `mean`, `stddev` against
  `torch.distributions.StudentT` at learned `ν` from 2.01 to 1000; `C(ν)` against `lgamma`
  in float64 on both sides of 20; quantiles against `scipy.stats.t.ppf`.
- **float32**: `log_prob` and `∂/∂ν` within the tolerances of AGENTS.md at `ν = 1000`;
  finite gradients at `z = 0` and with masked targets; the link at `θ = ±1e4`.
- **Sampling**: statistics of 10⁵ samples at `ν = 3` and 30; the gradient of `rsample` in
  `ν` against finite differences of a sample mean.
- **Contract**: an entry in `tests/layers/heads/cases.py` and the golden layout; `ν` is in
  `parameters()` and loads from a `state_dict`; `quantile` after `load_state_dict` uses
  the new `ν`; `CRPSLoss` raises.
- **Export**: ONNX and `.pt2` round trips (batch 14 against an example of 4, raw inputs
  ±40) with `mean`, `stddev`, quantiles 0.05, 0.5, 0.95, params and noise; no `Lgamma`,
  no loop in the graph.
- **Evaluation**: `benchmarks/evaluate_heads.py --only <Head>`.

## Out of scope (later designs)

`ν` as a function of the input (`source="raw"`), which needs the quantile in the graph;
learned `df` for the skew, mixture, multivariate and copula heads; `ν < 2`.

## Questions

- **Q1 — New head or a rewrite of `IndependentStudentT`?** Decided by the user on
  2026-12-09: a new head (D1).
- **Q2 — Link A or B?** Decided by the user on 2026-12-09: A (D3). C was left to the
  measurement, which found no gain.
- **Q3 — The head's name.** Decided by the user on 2026-12-09:
  `IndependentStudentTLearnedDf`.

## As implemented

`kleros.layers.IndependentStudentTLearnedDf(event_shape=(), target_loc=None,
target_scale=None, min_positive=1e-6)`, in `layers/heads/student_t_learned_df.py`.

| Member | Kind | Content |
|---|---|---|
| `df_raw` | parameter `[*event_shape]` | `θ`, starts at the value that gives `ν = 5` |
| `df` | property | `ν` from the link of "The model" |
| `param_specs()` | `loc`, `scale` from raw; `df` (`"positive"`, `source="head"`) | |
| `_export_constants()` | context manager | `ν` as Python floats while an exporter runs |

Summaries `mean`, `stddev`; default `mean`, `p50`, `p90`. Quantiles: about 0.3 ms of Python
per level and element in eager mode. Tests in `tests/layers/heads/test_student_t_learned_df.py`
and the contract suite (`cases.py`). Evaluation (`benchmarks/evaluate_heads.py`): stability
**stable**, convergence **moderate** (550 steps, against 425 for `IndependentStudentT` with
the right `df`: `ν` starts at 5 and moves). User guide: `heads.rst`,
"Student's t with learned degrees of freedom".

## References

1. K. L. Lange, R. J. A. Little, J. M. G. Taylor. Robust statistical modeling using the t
   distribution. JASA 84(408), 1989. doi:10.1080/01621459.1989.10478852
2. T. C. O. Fonseca, M. A. R. Ferreira, H. S. Migon. Objective Bayesian analysis for the
   Student-t regression model. Biometrika 95(2), 2008. doi:10.1093/biomet/asn001
3. F. W. J. Olver, D. W. Lozier, R. F. Boisvert, C. W. Clark (eds.). NIST Handbook of
   Mathematical Functions, §5.11. Cambridge University Press, 2010.

## Appendix A — Information and accuracy (`0013/fisher.py`)

**F1** — asymptotic correlation of the estimates of `log scale` and `ν`, one observation,
from the Fisher information by quadrature. `I_{log σ, ν}` matches
`−2 / ((ν + 1)(ν + 3))` to 1e-12.

| ν | ν⁴ I(ν) | A (`scale`) | B (`stddev`) | C (`s ν/(ν+1)`) |
|---|---|---|---|---|
| 2.2 | 1.06 | +0.613 | −0.996 | 0.000 |
| 3 | 1.37 | +0.641 | −0.929 | 0.000 |
| 5 | 1.89 | +0.678 | −0.678 | 0.000 |
| 10 | 2.50 | +0.713 | −0.356 | 0.000 |
| 30 | 3.11 | +0.740 | −0.117 | 0.000 |
| 100 | 3.37 | +0.751 | −0.035 | 0.000 |

**F2** — the series of D5 against mpmath (40 digits).

| ν | 20 | 30 | 50 | 100 |
|---|---|---|---|---|
| error of the value | 1.2e-10 | 6.9e-12 | 1.9e-13 | 1.5e-15 |
| error of the derivative | 4.1e-11 | 1.6e-12 | 2.7e-14 | 1.1e-16 |

**F3** — float32, against mpmath: the difference of two `lgamma` and D5.

| ν | 19.9 | 20 | 100 | 1000 |
|---|---|---|---|---|
| direct: error of the value (nats) | 6.7e-8 | 9.9e-8 | 5.0e-6 | 1.2e-4 |
| direct: relative error of `∂C/∂ν` | 1.8e-4 | 1.2e-4 | 3.4e-3 | 4.6e-2 |
| D5: error of the value (nats) | 6.7e-8 | 2.0e-8 | 3.6e-8 | 3.4e-8 |
| D5: relative error of `∂C/∂ν` | 1.8e-4 | 1.2e-8 | 9.4e-8 | 4.3e-8 |

**F4** — gradient of the split of `log(1 + t²)` at `t = 0, 0.5, 3`: `nan, 0.8, 0.6`.

## Appendix B — Training (`0013/fit.py`, `0013/summary.py`)

`y = sin(2x) + (0.3 + 0.2|x|) ε`, `x ~ U(−3, 3)`, `ε` Student-t of `true ν` (∞: normal),
4000 training and 20 000 test rows. MLP 1–64–64–2 (tanh), Adam `lr = 3e-3`, batch 256,
4000 steps, `ν` starts at 5. Mean of three seeds; steps counted every 50.

| true ν | link | test NLL | steps to NLL within 0.01 | steps to ν within 10 % | learned ν |
|---|---|---|---|---|---|
| 2.5 | A | 1.2974 | 2033 | 1200 | 2.3, 2.6, 2.5 |
| 2.5 | B | 1.2970 | 2250 | 1133 | 2.4, 2.7, 2.6 |
| 2.5 | C | 1.2973 | 2250 | 1083 | 2.3, 2.6, 2.5 |
| 4 | A | 1.1392 | 2417 | 367 | 4.3, 4.0, 3.8 |
| 4 | B | 1.1391 | 2383 | 417 | 4.3, 4.0, 3.8 |
| 4 | C | 1.1385 | 2883 | 333 | 4.3, 4.0, 3.7 |
| 10 | A | 0.9794 | 1817 | 1100 | 9.4, 12.4, 11.1 |
| 10 | B | 0.9781 | 2233 | 1150 | 9.5, 12.4, 11.3 |
| 10 | C | 0.9787 | 2133 | 850 | 9.4, 12.3, 11.1 |
| 30 | A | 0.9101 | 2467 | 3050 | 21.1, 46.6, 19.5 |
| 30 | B | 0.9097 | 1917 | 3050 | 21.8, 47.4, 19.4 |
| 30 | C | 0.9091 | 2367 | 2983 | 21.7, 52.6, 19.4 |
| ∞ | A | 0.8778 | 2583 | 3667 | 41.3, 90.0, 54.3 |
| ∞ | B | 0.8764 | 1917 | 3667 | 42.6, 84.9, 55.1 |
| ∞ | C | 0.8759 | 2183 | 3667 | 45.5, 102.6, 58.7 |

The test NLL of one link varies by up to 0.007 between seeds; the links differ by less.
