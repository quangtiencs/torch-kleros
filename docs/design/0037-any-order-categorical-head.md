# 0037 — Any-order categorical head: labels that go together

- **Status**: accepted, implemented
- **Date**: 2026-12-24
- **Source**: order-agnostic training of autoregressive models (Uria, Murray and
  Larochelle [1]), its link to absorbing discrete diffusion (Hoogeboom et al. [2]; Ou et
  al. [3]). No code is taken from another library
- **Amends**: `SPEC.md` §9.4 (a `train_nll` that draws an order in training mode), §10.6 (the
  masked term of this joint head), §9.17 (its entropy, and nominal labels without a tail)

The catalog had joint heads for real vectors, shares, directions and matrices, but labels
only one at a time: `IndependentCategorical` and `IndependentBernoulli` multiply one
probability per label. When labels share a cause that the features do not settle (the
tags of one style, the diagnoses of one disease), they are correlated given the features;
an independent head spreads its mass over combinations that never occur and cannot use a
label that is already known. The user asked (2026-12-24), after a discussion of what
discrete diffusion models could bring to the library, for a head with the any-order view
of masked diffusion: one network that gives every conditional of the labels, with an exact
likelihood. Full discrete diffusion models (no exact `log_prob`, iterative generation)
stay outside the scope of `SPEC.md` §1.

## Decisions

- **D1 — The head owns its conditioner.** A conditional `p(y_i | y_S)` depends on the
  observed labels `y_S`, which the network before the head never sees: `forward(raw)` has
  no `y`. So the head owns the part of the network that does, as the ordinal head owns its
  cutpoints and the last-layer heads their last layer (SPEC §4.4). Its one distribution
  parameter is `context`, `(hidden_size,)`, `real`, no role, and `input_size` is
  `hidden_size`. The conditioner is
  `u = silu(context + Σ_j e[j, t_j])`, `v = silu(W₁u + b₁)`, `logits = W₂v + b₂` of shape
  `(E, C)`, with `t_j` the class of an observed label and `C`, "not observed", for the
  others: a two-layer network over `[context, one-hot tokens]`. The embeddings start at
  `N(0, 1/E)`, so that their sum has a variance about 1; the linear layers start as
  `torch.nn.Linear` does. The depth is fixed (one argument fewer, and `params_size` stays
  cheap). Rejected: a conditioner passed by the user, which would make the layout, the
  export and the catalog depend on an arbitrary module.
- **D2 — The distribution is the chain in the order of the labels.**
  `p(y) = Π_i p_θ(y_i | y_1, ..., y_{i−1})` sums to 1 whatever the weights, so `log_prob`
  is exact. Its `E` steps run as one batch: step `i` sees the labels of rank below `i`,
  `E` copies of the conditioner's input, and the output layer evaluates only label `i`'s
  rows for step `i`. Rejected: the average over several orders (Uria et al. evaluate an
  ensemble of orders), exact as a `logsumexp` but `M` times the cost, and with samples that
  must pick an order first. It can be added as an option later.
- **D3 — Training visits the labels in a random order per row.** In training mode
  `train_nll` is `−Σ_k log p_θ(y_{σ_k} | y_{σ_1}, ..., y_{σ_{k−1}})` with `σ` uniform over
  the `E!` orders, drawn from torch's global generator: an unbiased estimate of the
  negative log likelihood averaged over the orders. Every subset of the labels is a prefix
  of some order, so every conditional is trained. Absorbing (masked) diffusion trains the
  same conditionals: its bound is this average over orders [2] [3]. Rejected: one random
  step per row weighted `E/n` (the estimator of [2]), one pass instead of `E` but with a
  larger variance; the head already pays `E` passes for `log_prob`. In eval mode the order
  is that of the labels, so a validation loss is `−log_prob`, exact and deterministic.
  `test_any_order_categorical.py` checks that each row is the chain NLL of one order and
  that the `E!` orders are drawn equally often.
- **D4 — A mask runs the chain over the observed labels.** The marginal of the chain of D2
  over a subset of labels has no closed form (a sum over `C^m` completions of the `m`
  missing labels). The term of a partly observed vector is instead the chain over its
  observed labels, the others "not observed" in every step: in a random order in training
  mode, as D3, and in the order of the labels in eval mode. It is a normalised
  distribution of the observed labels, and the marginal of D2 as far as the conditionals
  agree. `SPEC.md` §10.6, which asks for the exact marginal, names this exception.
- **D5 — Summaries are the conditioner's answers.** `probs` (the default summary) is one
  pass with nothing observed; the eager method `conditional_probs(p, y, observed)` one pass
  given the observed labels, which get probability 1 on their own value. For the first
  label `probs` is the chain's marginal; for the others it is not a sum over the chain,
  and agrees with it as far as training made the conditionals agree. On data both converge
  to the true conditionals; at random weights they need not agree, which is why the
  contract test compares the frequencies of whole sampled vectors with `exp(log_prob)`
  rather than with `probs`. No `mode`: the joint mode has no closed form, and the label-wise
  argmax of `probs` is not it. No entropy (a sum over `C^E` vectors, `SPEC.md` §9.17), KL,
  cdf, quantiles or tail risk (labels have no order).
- **D6 — Samples follow the chain.** `transform_noise` takes `U(0, 1)` noise of shape
  `(E,)` and draws label `i` from its conditional given the labels drawn before it,
  inverting the cdf over the classes as `IndependentCategorical` does: `E` passes in
  sequence, unrolled in an exported graph. Rejected: the parallel samplers of masked
  diffusion (several labels per pass), fewer passes but approximate: they do not sample
  the distribution of D2.
- **D7 — Not done.** Other orders or an ensemble of orders for `log_prob` (D2), a
  different number of classes per label, a conditioner of the user's (D1), sequences of
  labels per time step, where a model of the sequence fits better than one network over
  all steps.
- **D8 — A warning, not a limit, for large one-hot inputs.** `log_prob` and the loss feed
  the conditioner `E` one-hot inputs of `E·(C + 1)` entries per row, so their memory grows
  as `E²·(C + 1)`. The constructor warns above 250,000 entries (about 1 MB per row in
  float32) and builds the head anyway: the cost depends on `E` and `C` together, not on
  `C` alone (`E = 2, C = 1000` is cheap, `E = 50, C = 20` is not), and on the batch and
  the device, which the constructor does not know. A lookup of the embedding rows would
  cost `E²·H` instead, more than the one-hot product for the few classes of multi-label
  data (`C + 1 = 3` against `H = 64`), so the one-hot product stays (decided with the
  user, 2026-12-25).

## Evaluation

The benchmark (`benchmarks/evaluate_heads.py --only AnyOrderCategorical`, three labels of
three classes, `hidden_size=16`) records its stability, convergence and inference in
`benchmarks/results/head_evaluation.json` and the table of
`docs/user_guide/evaluation.rst`: stable, and fast to converge. Its teacher's conditioner
has `N(0, 1)` weights: at its starting weights the teacher's labels were nearly uniform and
independent, the initial excess NLL was 0.016 nats per label, below the noise of 8000
training rows, and the run was rated slow for that reason alone.

The gallery example `plot_joint_labels.py` simulates six binary tags from three hidden
styles, with a fifth of the training tags missing. Over three seeds of the data and the
training (0, 1, 2: the example runs seed 0, and seeds the conditioner's initial weights
too), the joint head's test NLL was within 0.025 nats per item of the true model's, the
independent head's 0.64 to 0.70 nats above it; with two or four tags known, its log loss on
the others was within 0.005 of the true conditionals', while the independent head's did not
move; and its share of samples equal to one style's tags was within 0.02 of the true
model's, against about 0.42 for the independent head.

The gallery example `plot_gene_functions.py` fits both heads to the yeast data of
Elisseeff and Weston (2,417 genes, 103 features, 14 functional classes, from OpenML), with
a random split of 1,300 training, 300 validation and 817 test genes and the best weights by
validation NLL. Over three seeds of the split and the training (0, 1, 2: the example runs
seed 0):

| Seed | Test NLL, independent | Test NLL, any-order | Fill-in loss, 0 known (ind. / any) | Fill-in loss, 12 known (ind. / any) | Draws whose label set occurs in training (test genes / ind. / any) |
|---|---|---|---|---|---|
| 0 | 6.280 | 4.312 | 0.449 / 0.457 | 0.415 / 0.145 | 0.945 / 0.239 / 0.786 |
| 1 | 6.197 | 4.387 | 0.443 / 0.451 | 0.422 / 0.175 | 0.952 / 0.208 / 0.737 |
| 2 | 6.155 | 4.257 | 0.440 / 0.442 | 0.461 / 0.188 | 0.946 / 0.251 / 0.747 |

With no label known the independent head is lower by 0.002 to 0.008 on every seed: the
joint head trains the question with nothing observed at one step in 14 of each gene, the
independent head at every step. Before the example seeded the global generator at its top,
the conditioner's initial weights changed from run to run, and the any-order test NLL of
seed 0 ranged from 4.26 to 4.35 over four runs. Wall time of the example: about 14 s on an
Apple M2 CPU, torch 2.15.0.

## References

1. Uria, B., Murray, I. and Larochelle, H. (2014). A deep and tractable density estimator.
   *ICML*. arXiv:1310.1757
2. Hoogeboom, E., Gritsenko, A. A., Bastings, J., Poole, B., van den Berg, R. and Salimans,
   T. (2022). Autoregressive diffusion models. *ICLR*. arXiv:2110.02037
3. Ou, J., Nie, S., Xue, K., Zhu, F., Sun, J., Li, Z. and Li, C. (2025). Your absorbing
   discrete diffusion secretly models the conditional distributions of clean data. *ICLR*.
   arXiv:2406.03736
4. Elisseeff, A. and Weston, J. (2001). A kernel method for multi-labelled classification.
   *NeurIPS*, 681-687.
