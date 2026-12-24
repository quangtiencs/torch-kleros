# Predicting

Call the model to get `params`, a plain dict of tensors, then pass `params` to head methods. Wrap
inference in `model.eval()` and `torch.no_grad()`.

| Method | Returns | Shape |
|---|---|---|
| `head.mean(params)`, `head.stddev(params)` | moments | `[B..., *E]` |
| `head.quantile(params, 0.9)` | one quantile | `[B..., *E]` |
| `head.quantiles(params, (0.05, 0.5, 0.95))` | several, levels last | `[B..., *E, S]` |
| `head.entropy(params)` | entropy in nats, only if `head.has_entropy` | `[B..., *E]` |
| `head.upper_cvar(params, 0.95)` | mean of the worst 5 % when `Y` is a loss, only if `head.has_cvar` | `[B..., *E]` |
| `head.lower_cvar(params, 0.05)` | mean of the worst 5 % when `Y` is a gain, only if `head.has_cvar` | `[B..., *E]` |
| `head.expected_excess(params, k)` | `E[(Y - k)+]`, `k` shaped like `y`, only if `head.has_cvar` | `[B..., *E]` |
| `head.cdf(params, y)` | `P(Y <= y)` | `[B..., *E]` |
| `head.cdf_below(params, y)` | `P(Y < y)`: differs from `cdf` at atoms (counts, labels, censored bounds) | `[B..., *E]` |
| `head.log_prob(params, y)`, `head.pdf(params, y)` | density or mass | `[B..., *E]` (joint heads: `[B..., *E[:-1]]`) |
| `head.nll(params, y)` | NLL per sample | `[B...]` |
| `head.sample(params, (n,))` | draws, no gradient | `[n, B..., *E]` |
| `head.rsample(params, (n,))` | draws with gradient | `[n, B..., *E]` |
| `head.to_torch(params)` | a `torch.distributions` object | |
| `head.bind(params)` | an object with all of the above, without `params` | |

```python
import torch

import kleros

head = kleros.layers.IndependentGamma(event_shape=1)
params = head(torch.randn(4, head.input_size))
q = head.quantiles(params, (0.05, 0.5, 0.95))  # [4, 1, 3]
lower, median, upper = q.unbind(-1)
inside = head.cdf(params, median)  # about 0.5
d = head.bind(params)
assert torch.allclose(d.quantile(0.5), median)
```

## What exists for which head

- `head.supported_summaries()` lists the summaries; others raise `ValueError`. The Cauchy,
  Lévy and stable heads have no mean or standard deviation (the stable head no summary at
  all; its quantiles are served); Student-t has a mean only for `df > 1` and a
  standard deviation only for `df > 2`.
- Categorical heads have `head.probs(params)` and `head.mode(params)` instead of moments, and no
  cdf or quantiles (classes have no order).
- `entropy` exists when `head.has_entropy` is `True`; `expected_excess`, `upper_cvar` and
  `lower_cvar` when `head.has_cvar` is `True` (the catalog's columns). Otherwise they raise
  `NotImplementedError`, whose message gives the estimate from samples. `upper_cvar` and
  `lower_cvar` take one level: the level of the quantile where the tail starts. Student-t
  with `df <= 1` has no mean, so its tail methods raise `ValueError`. `IndependentLevy` has
  no mean either: `expected_excess` and `upper_cvar` raise `ValueError`, while `lower_cvar`
  is finite, since its targets are positive.
- `IndependentVonMises` has `mean` (the mean direction) and `head.circular_stddev(params)`.
- `head.rsample` exists only when `head.has_rsample` is `True` (see the catalog); mixtures,
  counts and gated heads raise `NotImplementedError`. Use `sample` for them.
- **Joint heads**: `log_prob` is joint; `cdf`, moments and quantiles are marginal
  (`AnyOrderCategorical` has none of them, and its `probs` are the conditionals with
  nothing observed, not marginals). For a quantity that combines elements (a sum, a
  difference), draw joint samples and compute it on the samples:

```python
import torch

import kleros

head = kleros.layers.MultivariateNormalTriL(event_shape=2)
params = head(torch.randn(3, head.input_size))
draws = head.sample(params, (1000,))  # [1000, 3, 2], joint
total = draws.sum(-1)  # the distribution of y0 + y1
low, high = torch.quantile(total, torch.tensor([0.05, 0.95]), dim=0)
```

## Accuracy of quantiles

Quantiles are closed form where the family allows it, otherwise a root of an ONNX-safe cdf:
a fixed number of safeguarded Newton (gamma) or Halley (beta) steps, Newton on a signed root
and two integer bisection steps (Poisson, binomial, negative binomial; the negative binomial
from the gamma quantile), a bisection with `bisection_steps` steps for the mixtures. The
head's docstring (Notes) states the method and its accuracy.
Levels must be distinct and strictly inside (0, 1). For counts, quantiles are whole numbers.

## Noise and the serving path

`head.transform_noise(params, noise)` maps standard noise to samples deterministically, and
`head.base_noise(params, (n,))` draws that noise. This is what an exported graph uses with
`noise_input=True` (see [serving.md](serving.md)). Some heads draw `sample` directly with a
faster sampler; the two agree in distribution, not draw by draw. `IndependentTweedie` has
no quantiles, `base_noise` or `transform_noise`: only `sample`, which draws directly.
