# Evaluating

A low loss does not say how a predictive distribution is wrong. `kleros.metrics` checks it on
held-out targets: **calibration** (probabilities match frequencies) and **sharpness** (how narrow
the predictions are). Prefer the sharpest model among the calibrated ones, and compare models with
proper scores: `head.nll` and `head.crps`, and the scores below.

Every function takes `(head, params, y)` in this order, runs eagerly (never exported), and
returns values per element or per row, in the units of `y`. Nothing is averaged: take the mean
over the entries you keep.

| Function | Answers | Returns |
|---|---|---|
| `kleros.metrics.pit(head, params, y)` | Is the whole distribution calibrated? Uniform on [0, 1] if so: U shape = too narrow, hump = too wide, slope = biased | `[B..., *E]` |
| `kleros.metrics.coverage(head, params, y, levels=(0.5, 0.9))` | Do central intervals hold their level? | `[B..., *E, L]`, bool |
| `kleros.metrics.interval_score(head, params, y, level=0.9)` | Width plus misses of one interval; lower is better | `[B..., *E]` |
| `kleros.metrics.quantile_score(head, params, y, qs=(0.1, 0.9))` | Pinball loss per level: body or tails? | `[B..., *E, S]` |
| `kleros.metrics.energy_score(head, params, y, num_samples=100)` | Proper score of a target vector, from samples | `[B...]` |
| `kleros.metrics.variogram_score(head, params, y)` | Are the correlations between elements right? Needs 2+ elements | `[B...]` |
| `kleros.metrics.reliability(head, params, y)` | Reliability diagram and ECE of a classifier | dict |

```python
import torch

import kleros

torch.manual_seed(0)
head = kleros.layers.IndependentNegativeBinomial()
params = {"rate": torch.full((2000,), 4.0), "concentration": torch.full((2000,), 2.0)}
y = head.sample(params)  # stand-in for held-out targets drawn from the true model

u = kleros.metrics.pit(head, params, y)  # randomised at the integers: uniform for counts too
counts = torch.histc(u, bins=10, min=0, max=1)  # about 200 per bin when calibrated
hit = kleros.metrics.coverage(head, params, y, levels=(0.5, 0.9)).float().mean(0)
assert torch.all(hit >= torch.tensor([0.45, 0.87]))  # counts: closed intervals hold >= level

poisson = kleros.layers.IndependentPoisson()  # too narrow for these overdispersed counts
u_narrow = kleros.metrics.pit(poisson, {"rate": params["rate"]}, y)
assert ((u_narrow < 0.1) | (u_narrow > 0.9)).float().mean() > 0.25  # U shape
```

Classifiers: `reliability` returns `edges`, `confidence`, `frequency` and `count` per bin, `ece`
and `ece_reference`. The binned ECE is biased upwards (about 0.02 for a perfectly calibrated
classifier on 2,000 predictions); `ece_reference` is that value for the predictions at hand, so
compare `ece` with it, never with 0. `IndependentBernoulli` uses `P(y = 1)`; heads with `probs`
(categorical, ordinal, last-layer classifiers, ensemble averages of them) use the top-label
confidence.

```python
import torch

import kleros

g = torch.Generator().manual_seed(0)
head = kleros.layers.IndependentBernoulli()
logits = 2 * torch.randn(3000, generator=g)
y = (torch.rand(3000, generator=g) < torch.sigmoid(logits)).float()
r = kleros.metrics.reliability(head, {"logits": logits}, y, n_bins=10, generator=g)
assert r["ece"] < 2 * r["ece_reference"]  # calibrated
over = kleros.metrics.reliability(head, {"logits": 3 * logits}, y, n_bins=10, generator=g)
assert over["ece"] > 3 * over["ece_reference"]  # overconfident
```

**Temperature scaling** recalibrates an overconfident `IndependentBernoulli` or
`IndependentCategorical` without retraining: `head.fit_temperature_(raw_val, y_val)` sets the
buffer `temperature` (constructor `temperature=1.0`), which divides `logits` in `forward` (after
the link of the Bernoulli head). It takes the **raw output** of the network on **held-out**
rows, so keep the network without its head as a named module (`body`, then
`nn.Sequential(body, head)`). The mode never changes; the `state_dict` and the exports keep the
temperature. It fits the NLL, has no intercept, and cannot fix rare events (base rate far from
0.5): check `reliability` after the fit.

```python
import torch
import torch.nn as nn

import kleros

g = torch.Generator().manual_seed(0)
head = kleros.layers.IndependentCategorical(num_categories=3)
body = nn.Linear(4, head.input_size)
model = nn.Sequential(body, head)
x_val = torch.randn(4000, 4, generator=g)
with torch.no_grad():
    body.weight.mul_(4)  # stand-in for an overconfident trained network
    y_val = torch.multinomial(torch.softmax(body(x_val) / 3, -1), 1, generator=g)[:, 0]
    head.fit_temperature_(body(x_val), y_val)  # held-out rows, never the training rows
    assert 2.5 < float(head.temperature) < 3.5
    params = model(x_val)  # now at the fitted temperature
```

Rules:

- **Atoms.** `pit` draws uniformly between `head.cdf_below(params, y)` (`P(Y < y)`) and
  `head.cdf(params, y)`. A custom head with atoms (integers, point masses) must implement
  `_cdf_below`, or its PIT is not uniform even when the model is right.
- **Right-censored heads**: pass only the uncensored rows to `pit`.
- **Categorical heads** have no PIT, intervals or sample scores; use `head.nll` and `reliability`.
- **Angles** (`IndependentVonMises`): `energy_score` and `variogram_score` raise, since differences
  wrap around the circle; `pit`, `coverage` and `interval_score` handle the cut at pi.
- **Sample scores** are noisy per row (relative sd about 0.14 at 50 samples); compare means over
  many rows, with a fixed `generator=`.
