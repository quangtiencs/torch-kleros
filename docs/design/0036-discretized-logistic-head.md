# 0036 — Discretized logistic mixture: whole numbers in a fixed range

- **Status**: accepted, implemented
- **Date**: 2026-12-24
- **Source**: the discretized logistic mixture likelihood of PixelCNN++ (Salimans, Karpathy,
  Chen and Kingma [1]), which the discrete diffusion models of Austin et al. [2] also use
  for ordinal values. The log mass of a cell and the other closed forms are derived here.
  No code is taken from another library
- **Amends**: nothing

The catalog had no head for whole numbers in a known range with a distance between them:
scores out of 100, ratings from 1 to 10, an 8-bit sensor. `IndependentCategorical` ignores
the order, `IndependentOrdinalLogistic` keeps the order but has no distance (no mean, no
tail risk, SPEC §9.17) and shifts one shape, `IndependentBetaBinomial` counts trials with
one mode, and the count heads have no upper end. The user asked (2026-12-24) for the head
after a discussion of what discrete diffusion models could bring to the library.

## Decisions

- **D1 — The family.** `K` logistic components per element, with the layout of
  `IndependentMixtureLogistic`: `logits`, `loc` (role `location`), `scale` (role `scale`),
  each `(*event_shape, K)`, `3K` raw values per element. An integer `k` takes the mass of
  its cell `[k − ½, k + ½]`; `low` takes the lower tail and `high` the upper one, as in
  PixelCNN++. The other choice, truncation (renormalising the mass inside the range, as
  the "truncated discretized logistic" of [2]), was rejected: a ceiling or a floor that
  many targets reach is a mass of its own in real data (exam scores at 100, a saturated
  sensor), and the tail mass models it without another distribution parameter.
- **D2 — The log mass of a cell without cancellation.** With `a`, `b` the ends of the
  cell in standard units and `d = 1/s` their distance, passed exactly:
  `σ(b) − σ(a) = σ(a)σ(−b)(e^d − 1)`, whose logarithm `log σ(a) + log σ(−b) + log expm1(d)`
  has no cancellation while `d ≤ 1`. Above, the terms of size `d` would cancel, and the
  cell is taken from its side away from the peak: `log σ(−a) + log(1 − e^δ)` with
  `δ = −d + softplus(−a) − softplus(−b) ≤ log 2 − 1` above it, the mirror below, and
  `log1p(−σ(a) − σ(−b))` around it, where the two sigmoids add up to at most 0.77. Every
  branch gets inputs that keep it finite where it is not selected, so that no gradient is
  NaN. `log σ` is `x − log1p(e^x)` below 0 and `−log1p(e^{−x})` above, with the ONNX-safe
  `log1p` of `_math`: `torch.nn.functional.softplus` returns `x` itself above 20, which
  dropped up to 2e-9 in float64. Measured against mpmath (400 digits) over scales from
  1e-4 to 1e5 and centres up to 1e4 cells away, relative to `max(1, |log P|)`: 2.1e-7 in
  float32 and 7e-14 in float64 (`test_discretized_logistic.py` asserts 4e-7 and 1e-13).
- **D3 — Units.** `loc` and `scale` are in the units of `y` after the roles, so the cells
  are one unit wide whatever `target_loc` and `target_scale`; standardisation only helps
  the network, as for the other affine heads. `log_prob` is a log mass: no offset of
  SPEC §7.8. The range is two Python ints, the same for every element: a per-element
  range would need a table of the largest width with a mask, and no use asked for it.
- **D4 — Quantiles by counting.** `min{k : F(k) ≥ q}` is `low` plus the number of cut
  points `k + ½`, `low ≤ k < high`, whose cdf is below `q`. Each sigmoid's argument
  never decreases in `k` in float, so neither does the cdf: the count is the quantile of
  the head's own cdf, exact tier, and never decreases in `q`. No bisection, no Newton.
- **D5 — Finite sums.** `mean = low + Σ_{k<high} (1 − F(k))`, each survival term from
  `σ(−x)`; `stddev` the centred sum over the masses; `entropy` `−Σ P log P` from the log
  masses of D2; `expected_excess` `Σ (j − k)⁺ P(j)` and its mirror, positive terms; the
  tail means Rockafellar–Uryasev at the exact quantile; `crps` the ranked probability
  score over the cut points with `F` and `1 − F` each from its own sigmoid, the cell of
  `y` split at `y`, the distance beyond the range added (SPEC §9.5). Each evaluates every
  component at all `n = high − low + 1` values: cost and graph size `O(nK)` per element.
- **D6 — Not done.** `kl_divergence` (a categorical KL over the table, not asked for),
  `rsample` (discrete), `to_torch` (torch has no such distribution).

## Evaluation

The benchmark (`benchmarks/evaluate_heads.py --only IndependentMixtureDiscretizedLogistic`,
`low=0`, `high=20`, two components) records its stability, convergence and inference in
`benchmarks/results/head_evaluation.json` and the table of
`docs/user_guide/evaluation.rst`: stable, and fast to converge.

The gallery example `plot_bounded_integers.py` simulates exam scores out of 100 with two
kinds of students and a ceiling. Over three seeds of the data and the training (0, 1, 2:
the example runs seed 0), the test NLL of the mixture was the lowest of the four heads,
within 0.02 nats of the true model's, then those of the ordinal, beta-binomial and
categorical heads, in that order every time.

## References

1. Salimans, T., Karpathy, A., Chen, X. and Kingma, D. P. (2017). PixelCNN++: improving the
   PixelCNN with discretized logistic mixture likelihood and other modifications. *ICLR*.
   arXiv:1701.05517
2. Austin, J., Johnson, D. D., Ho, J., Tarlow, D. and van den Berg, R. (2021). Structured
   denoising diffusion models in discrete state-spaces. *NeurIPS*. arXiv:2107.03006
