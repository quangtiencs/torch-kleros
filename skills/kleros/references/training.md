# Training

## Standardisation: `estimate_target_stats_`

Call it once, on the training targets, before training. It stores `target_loc` and
`target_scale` as buffers (saved in `state_dict` and baked into exported graphs). The network
then works in standardised units while every method of the head takes and returns original
units.

```python
import torch

import kleros

y = torch.tensor([[10.0, 200.0], [12.0, 260.0], [11.0, 230.0]])  # two targets per sample
head = kleros.layers.IndependentNormal(event_shape=2).estimate_target_stats_(y)
assert head.target_loc.shape == (2,)  # one statistic per target element
```

- Statistics are per element of `event_shape`, over every leading dim. NaNs and masked entries
  (`mask=`, bool, `True` = observed) are ignored.
- **Scale-only heads** (Gamma, Weibull, Poisson, negative binomial, zero-inflated, hurdle gamma)
  set `target_scale` to the mean of `y` and have no `target_loc`.
- **Heads without roles** (Beta, Bernoulli, Categorical, Dirichlet, von Mises) have no statistics;
  `estimate_target_stats_` raises `TypeError`. Skip it.
- To set statistics by hand, pass `target_loc=` / `target_scale=` to the constructor instead.

## Initialisation: `init_bias_`

Optional, but it speeds up training and avoids early NaNs on extreme targets. Values are in
**original units** and keyed by distribution-parameter name; `logits` names also accept a
probability alias (`probs=`, `gate_probs=`).

```python
import torch

import kleros

head = kleros.layers.IndependentZeroInflatedPoisson(event_shape=1)
head.estimate_target_stats_(torch.tensor([[0.0], [3.0], [0.0], [5.0]]))
proj = torch.nn.Linear(16, head.input_size)
head.init_bias_(proj, gate_probs=0.5, rate=4.0)  # half zeros, mean 4 otherwise
```

- Call it after `estimate_target_stats_`. Unnamed distribution parameters keep their bias.
- `zero_weight=True` also zeroes the matching weight rows, so the head starts exactly there.
- With `nn.LazyLinear`, run one forward pass first.

## The loss: `kleros.losses.NLLLoss`

```python
import torch

import kleros

head = kleros.layers.IndependentStudentT(event_shape=3, df=4.0)
loss_fn = kleros.losses.NLLLoss(head)  # reduction="mean", validate=True
params = head(torch.randn(8, head.input_size))
y = torch.randn(8, 3)
y[0, 1] = float("nan")  # a missing target
mask = ~torch.isnan(y)
weight = torch.rand(8)  # per sample; per element [8, 3] also works
loss = loss_fn(params, y, weight=weight, mask=mask)
```

- `reduction="mean"` divides by the **number of samples**, even with weights (not by the sum of
  the weights). `"sum"` and `"none"` (per sample, `[B...]`) are available.
- Masked targets may be NaN; they never produce NaN gradients.
- `validate=True` checks eagerly that observed targets are in the support and names the bad
  positions. On the first call it also warns if the targets are far from order one in
  standardised units (spread outside `[1e-3, 1e3]`): almost always a missing
  `head.estimate_target_stats_(y_train)`. Without statistics a head uses 0 and 1, which is
  right only for targets of order one and for latent heads. Pass `validate=False` under
  `torch.compile(fullgraph=True)`; it turns off both checks.
- `head.nll(params, y)` is the unmasked, unweighted NLL per sample, for evaluation.
- **Joint heads**: one term per vector. A per-element mask gives the exact marginal of the
  observed elements; weights must be constant within a vector.

## Latent variables (VAE)

The encoder of a VAE ends in a head for the code `z`; the decoder ends in a head for the data.
The latent head takes **no** `estimate_target_stats_` (no observed target: the prior fixes its
scale); the decoder's head does. `head.kl_divergence(p, q)` is closed form for the heads whose
catalog row says KL yes; with `rsample` they can be latents (normal, both multivariate normals,
Dirichlet, gamma, beta, ...).

```python
import torch
import torch.nn as nn

import kleros

x = torch.randn(256, 8) * 3 + 10
latent = kleros.layers.IndependentNormal(event_shape=2)
encoder = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, latent.input_size), latent)
data_head = kleros.layers.IndependentNormal(event_shape=8).estimate_target_stats_(x)
decoder = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, data_head.input_size), data_head)

q = encoder(x)
prior = {"loc": torch.zeros_like(q["loc"]), "scale": torch.ones_like(q["scale"])}
z = latent.rsample(q)  # reparameterised
kl = latent.kl_divergence(q, prior).sum(-1).mean()  # per element, then per sample
loss = kleros.losses.NLLLoss(data_head)(decoder(z), x) + kl  # negative ELBO
loss.backward()
```

- The prior is a parameter set of the same head with the same shape as the posterior.
- Quantiles of heads that bisect do not have correct gradients yet; feed only closed-form
  quantiles (normal, Laplace, logistic, ...) into a loss.

## Checklist

- [ ] `y` has shape `[N, *event_shape]` and lies in the head's support (positive, in (0, 1),
      whole numbers, ...).
- [ ] `estimate_target_stats_(y_train)` called on training data only (heads with roles).
- [ ] `proj = nn.Linear(n, head.input_size)`, head last in the model.
- [ ] No manual standardisation, log transform or output activation.
- [ ] Optimise the model's parameters; the head itself has no weights.
- [ ] Mixed precision through `torch.autocast`, not `.half()`.
- [ ] Evaluate with test NLL and with interval coverage (`head.quantiles`), not only with the
      error of `head.mean`.
