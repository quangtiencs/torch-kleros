# 0029 — Temperature scaling of the Bernoulli and categorical heads

- **Status**: accepted, implemented; amended by design 0034, which replaces
  `fit_temperature_` by `fit_calibration_` and adds Platt, vector and σ-scaling
- **Date**: proposed and accepted 2026-12-16
- **Source**: temperature scaling of Guo, Pleiss, Sun and Weinberger [1]. No code is taken
  from another library
- **Amends**: `SPEC.md` §11 (a post-training fit, §11.11); design 0025, which left
  recalibration out of `kleros.metrics`

Design 0025 measures calibration (`kleros.metrics.reliability`, `ece_reference`) but does
not change it. A network trained long on few rows is overconfident on new rows; the usual
fix that keeps the network is temperature scaling [1]: divide the logits by one scalar
`T > 0`, fitted to minimise the NLL of held-out rows. It never changes the most probable
class.

This design adds it to `IndependentBernoulli` and `IndependentCategorical`: a constructor
argument `temperature=1.0`, stored as a buffer, and a method `fit_temperature_(raw, y,
mask=None)`.

## Decisions

- **D1 — A buffer of the head, not a separate module.** The temperature is part of the
  predictive distribution, so it belongs where the distribution is defined: `forward`
  divides by it, `init_bias_` takes it into account, the `state_dict` saves it, and the
  exporters freeze it into the graph and record it among the constructor arguments of the
  metadata (§14.10). A separate module after the head would break the rule that the model
  ends in the head (§14.8). A buffer, not an `nn.Parameter`: an optimiser over
  `model.parameters()` must not train it with the network.
- **D2 — One scalar, shape `()`, as in [1].** Not one per element or per class (vector
  and matrix scaling in [1] overfit more and are not asked for).
- **D3 — The temperature divides `logits`, after the link** of the Bernoulli head:
  `logits = logit(p_link(η)) / T`. Temperature scaling is then the same map
  `p ↦ sigmoid(logit(p) / T)` for every link, and the NLL is convex in `b = 1 / T` for every
  link (it is a logistic regression in `b` on the fixed feature `logit(p)`; for the
  categorical head a multinomial one). Dividing `η` before the link would keep convexity
  only for the log-concave links (not `"cauchit"`).
- **D4 — `fit_temperature_` takes the raw output of the network**, not the distribution
  parameters. The fit then does not depend on the current temperature, fitting twice gives
  the same value, and no link has to be inverted. The user keeps the network without its
  head as a named module (`body`), as the gallery does.
- **D5 — A safeguarded Newton's method on `b = 1 / T`, in float64.** The derivatives are
  closed form: for the Bernoulli head `mean(ℓ (σ(bℓ) − y))` and `mean(ℓ² σ(bℓ) σ(−bℓ))`;
  for the categorical head `mean(E_p[ℓ] − ℓ_y)` and `mean(Var_p[ℓ])`. The root of the first
  is bracketed by doubling `b` from 1, then Newton steps that leave the bracket are replaced
  by bisection, until a step is below `1e-12 b`. Each step is one pass over the held-out
  rows, which `fit_temperature_` takes as tensors in memory, as `estimate_target_stats_`
  does. Two cases have no minimiser and raise `ValueError`: the derivative at `b = 0` is not
  negative (the logits predict no better than equal probabilities, or the opposite of `y`),
  or it is still negative at `b = 2³⁰` (the logits separate the targets).
- **D6 — No intercept.** Temperature scaling as in [1] has none. On rare events this is a
  real limit, measured below: dividing the logits by `T` also divides their offset, the
  log-odds of the base rate. Platt scaling (scale and intercept) or isotonic regression are
  not part of this design.

## Measurements

`examples/plot_binary_calibration.py`: the two-layer network of the example trained for
1,500 full-batch steps on 1,000 rows, the temperature fitted on 5,000 held-out rows, the
scores on 20,000 test rows, ECE on deciles of `P(y = 1)`.

| Task | `T` | Test NLL | ECE (`ece_reference`) |
|---|---|---|---|
| balanced classes | 1.60 | 0.3890 → 0.3631 | 0.0435 → 0.0167 (0.0055) |
| rare events, base rate 0.08 | 2.35 | 0.2742 → 0.2357 | 0.0270 → 0.0538 (0.0038) |

The NLL always improves, since the fit minimises it. The calibration error falls on the
balanced task and grows on the rare one. On balanced classes with 1,500 training rows
instead of 1,000, the ECE also grew slightly (0.027 → 0.033) while the NLL fell. The
user guide therefore says to check the reliability diagram after the fit.

## Tests

`tests/layers/heads/test_temperature.py`: the division for every link; the mode kept;
`init_bias_` at `T ≠ 1`; the `state_dict` and the export kwargs; the fitted `T` against
the minimum of the NLL of `torch.distributions` found by `scipy.optimize.minimize_scalar`
(`rtol=1e-6`), with a mask; the temperature of simulated data recovered within 5 standard
errors (`1 / sqrt(n f''(b))`); independence from the current temperature; every error.
`tests/layers/heads/cases.py` runs the contract tests, ONNX and `.pt2` round trips
included, at `T = 2.5` (Bernoulli, logit and probit) and `T = 0.4` (categorical).

## Not in this design

The other label heads (`IndependentOrdinalLogistic`, the last-layer classification heads,
`EnsembleAverageDistribution`, whose members each apply their own temperature but which has
no `fit_temperature_`), vector or matrix scaling, Platt scaling and isotonic regression.

## References

1. Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration of modern
   neural networks. ICML 2017, 1321–1330. arXiv:1706.04599.
