# 0019 — Nested features: a linear layer whose input prefixes each give an output

- **Status**: accepted
- **Prototypes**: measured (appendices A to C, code in `0019/nested.py`, results in
  `0019/results/`); the library in "As implemented"
- **Date**: proposed and accepted 2026-12-12
- **Source**: Matryoshka Representation Learning, Kusupati et al. [1]; its reference code,
  `RAIVNLab/MRL` (MIT), class `MRL_Linear_Layer`, read for the variants; no code is taken
  from it. The ordered features of nested dropout, Rippel et al. [2], are its predecessor
- **Amends**: `SPEC.md` §1 (scope), §2 (terms), §4.0 (namespaces), §6 (a nested dim),
  §11 (`init_bias_`), §13 (catalog); `AGENTS.md` (repository, commit scopes); rows in the
  README, the Agent Skill and `TECHNIQUES.md`

A network maps an input to a vector `z` of size `d`: the features before a head, or the
code of a VAE. Every coordinate of `z` matters: cutting `z` to its first `m < d`
coordinates destroys what is computed from it, and a model that must run with `m`
numbers is a model trained with `m` numbers. When the size that can be afforded is
decided after training (codes or features stored or sent per row, a budget that differs
between uses), one model per size has to be trained, stored and kept in step.

Matryoshka representation learning [1] trains one `z` whose prefixes `z[:m]`, for a few
sizes `m_1 < … < m_g = d` fixed in advance, are each usable: a layer per size reads the
first `m_i` coordinates, and the loss is the sum of the losses of the `g` outputs,

    L = Σ_i c_i ℓ(W_i z[:m_i] + b_i, ·),    c_i = 1 in [1].

The network learns to put the most useful information first. [1] reports, for
classification, that every prefix is about as accurate as a model trained at that size
alone, and that the full size loses little.

## What kleros adds

In [1], `ℓ` is a cross-entropy, and each prefix gives class probabilities. Here `ℓ` is
the loss of any distribution head (`NLLLoss`, `CRPSLoss`), or the negative ELBO of a VAE
whose decoder ends in a head: each prefix gives a full predictive distribution, wider
when it holds less information. MRL needs no other loss: it is the loss of the task,
computed on every prefix. Without a target, as for embeddings trained by a contrastive
loss, it wraps that loss and needs no layer; kleros has no such loss, and that use is out
of its scope.

What MRL does not do, and the documentation says: inside one forward pass, a shorter
prefix saves only the layer that reads it. The network before it computes all of `z`.
The saving is in storing, sending or indexing `z`.

## Decision (user, 2026-12-12)

- Scope: "mình muốn cả hai, tùy trường hợp mà người dùng sẽ sử dụng khác nhau" (the
  supervised and the unsupervised use). Discussed next: MRL adds no loss of its own; a
  VAE is the unsupervised use inside the scope of kleros, its target being the data, and
  the layer goes first in its decoder. Contrastive embeddings stay out (above).
- "Bạn thấy đề xuất đó hợp lí không. Nếu hợp lí thì chúng ta xây MRL. Làm ví dụ với
  MNIST": implemented with the answers below, and a gallery example on MNIST. Q1 and Q2
  were left to the implementation: Q1 by the measurement, Q2 as proposed, with the
  stored prefix accepted for the VAE.

| # | Question | Answer |
|---|---|---|
| Q1 | Tied or separate weights? | **separate**, no flag: measured, appendix A (D4) |
| Q2 | Serving one size? | `select_size_(m)` in place; the layer then takes the stored prefix `[B..., m]` or the full `[B..., in_features]` (D5) |
| Q3 | Scope? | a bullet in `SPEC.md` §1, "Nested features", stated as the general problem |

## Decisions

- **D1. One layer, anywhere a linear layer reads `z`.**
  `kleros.layers.MatryoshkaLinear(*, in_features, out_features, nested_sizes, bias=True)`
  replaces that `nn.Linear`: the first layer of a VAE's decoder, or the projection before
  a head (`out_features=head.input_size`).

  ```python
  sizes = (2, 4, 8, 16)
  nested = kleros.layers.MatryoshkaLinear(in_features=16, out_features=256, nested_sizes=sizes)
  decoder = nn.Sequential(nested, nn.SiLU(), nn.Linear(256, pixels.input_size), pixels)
  z = latent.rsample(q)
  reconstruction = pixels.nll(decoder(z), x[:, None].expand(-1, 4, -1))      # [B, 4]
  kl = latent.kl_divergence(q, prior).cumsum(-1)[:, [m - 1 for m in sizes]]  # [B, 4]
  loss = (reconstruction + kl).mean()
  ```

  `nested_sizes` is required, strictly increasing, positive, and ends at `in_features`;
  [1] uses the powers of two from 8 to `d`. No default: the sizes are a choice about how
  `z` will be cut, not about the model.
- **D2. Shapes.** Like the member dim of an ensemble (§6), the nested dim comes before
  the features: `[B..., in_features]` maps to `[B..., g, out_features]`, and the layers
  and head after it treat `g` as one more batch dim. The target is
  `[B..., g, *event_shape]`, by `expand`. No head changes.
- **D3. Loss.** The losses need no change. `reduction="mean"` over `[B, g]` is the sum of
  [1] with `c_i = 1`, divided by `B g`. Weights `c_i` go through the per-sample `weight`
  of the losses, `[B, g]` (the losses divide the weighted sum by the number of samples).
  A VAE adds the KL of each prefix, the `cumsum` of the per-coordinate KL of a diagonal
  latent against a factorised prior: each size has a valid ELBO with `m_i` latents.
- **D4. Separate weights.** [1] has two variants: *separate* (MRL), `W_i` of shape
  `(m_i, out)` and `b_i` per size, and *tied* (MRL-E), the first `m_i` rows of one `W`
  and one bias, as in `MRL_Linear_Layer(efficient=True)`. With tied weights the output
  of a longer prefix is that of a shorter one plus the term of the added coordinates,
  with the same bias: the same weights must give the wide distribution of the short
  prefix and the narrow one of the long prefix. Appendix A measured it: tied weights are
  2.6 and 1.5 nats per image worse at the sizes 4 and 8 of the VAE, more than twice the
  spread between seeds, and equal within that spread at 2 and 16. Separate weights cost `Σ m_i · out`
  parameters, about twice one `nn.Linear` for sizes in powers of two, and `g` matrix
  products. Only separate weights ship. A third variant, tied weights with a bias per
  size (not in [1]), measured as well as separate weights but is not provided: one
  variant, the one of [1].
- **D5. Serving one size.** `select_size_(m)` keeps `W_i` and `b_i` of size `m`, in place,
  and drops the nested dim. The layer then takes the stored prefix `[B..., m]`, the case
  of a VAE decoding a stored code, or the full `[B..., in_features]`, of which it reads
  the first `m` coordinates, the case of a model run end to end. `export_onnx` and
  `export_pt2` need no change. A second size raises: the other weights are gone.
- **D6. `init_bias_`** accepts a `MatryoshkaLinear`: every size gets the same bias, and
  `zero_weight=True` zeroes the matching columns of every size, as for `LinearEnsemble`.
- **D7. Where.** `src/kleros/layers/matryoshka/linear.py`, re-exported from
  `kleros.layers`; commit scope `matryoshka`; `docs/user_guide/matryoshka.rst`, the
  gallery example `plot_matryoshka_vae.py`, rows in `TECHNIQUES.md` and the README, and
  the Agent Skill.

## Not adopted

- **A projection before a scalar head as the main use** (the first proposal): appendix B
  shows why it brings nothing there. A head with a location and a scale needs two
  numbers, and a backbone trained without nesting puts them into whatever coordinates it
  has; one coordinate gave the best held-out NLL. The prefixes differ only when what
  reads `z` needs many numbers: a decoder of many pixels, a head of many targets.
- **Last-layer heads** (`Variational*`, `SparseGP*`) own their linear layer: a nested
  posterior over prefixes of the features is a design of its own.
- **After an ensemble.** `MatryoshkaLinear` after `TabMBackbone` shares one layer across
  members, unlike `LinearEnsemble`; a per-member variant later, if asked.
- **Choosing the size per row at serving** (a cascade on the predictive `stddev` or
  entropy): within one model all of `z` is computed anyway.
- **Nested dropout** [2] (one random size per step instead of all `g`): it saves the
  layers after the nested one, `g` times per step, at the price of noisier gradients;
  not measured.
- **A helper that expands the target**: one line, documented as for ensembles.
- **Contrastive losses** and a `MatryoshkaLoss` wrapper for them: outside the scope.

## As implemented

`MatryoshkaLinear` stores the `W_i` stacked in one parameter `weight` of shape
`(Σ m_i, out_features)`, `bias` `(g, out_features)`, each size drawn uniform in
`±1/√m_i` as an `nn.Linear(m_i, ...)`. The forward pass runs one `MatMul` per size on
`x[..., :m_i]` and stacks the rows; exported graphs use `Slice`, `MatMul`, `Concat`,
`Add`. After `select_size_(m)`, `weight` is `(m, out_features)`, `bias`
`(out_features,)` and `selected_size = m`. Tests in `tests/layers/matryoshka/`: every
row against an explicit `nn.Linear` on its prefix (float64), gradients that stay within
a size and a prefix, the starts, `select_size_` and `load_state_dict`, the errors, the
loss and its per-size weights, the KL `cumsum`, `init_bias_`, a training that puts the
signal in the first coordinate, and ONNX and `.pt2` round-trips of the full and the
selected layer.

## What the measurements say

On MNIST (appendix A), a VAE with a code of 16 numbers, nested at 2, 4, 8 and 16:

- **The nested code beats the cut code where the cut is deep.** At 2 and 4 numbers it is
  about 100 and 55 nats per image ahead of the plain VAE of 16 numbers cut to its most
  informative coordinates (the largest mean KL), and about 200 ahead of the cut to the
  first coordinates. At 8 it is 4 ahead.
- **The plain VAE already orders itself partly.** Its KL pushes most coordinates to the
  prior, so its 8 most informative coordinates are nearly its whole code: the cut to 8
  costs it 13 nats, against 156 for the cut to 2.
- **The full size pays.** The nested VAE is 4 to 10 nats behind a VAE trained at each
  size alone, 8 at the full size, after 20 epochs. [1] reports no cost for
  classification with wide features; appendix D finds the same in that regime, so the
  cost belongs to the regime of a tight code (below).
- **Tied weights lose** at the middle sizes (D4).

Follow-up (appendix C), asked by the user after these results ("Mình đồng ý nên đo
thêm"), on why the nested VAE pays and how much of it can be removed:

- **Longer training does not close the gap.** After 100 epochs the nested VAE is still
  8, 5, 4.5 and 8 nats behind the VAEs trained at each size alone, as after 20; the cost
  is structural, not slow learning of the later coordinates. Its last 8 coordinates still
  carry only 1 nat of KL (16.9 at 8, 18.0 at 16), against 3.5 for the plain VAE.
- **Per-size weights move the cost, they do not remove it.** Weighting the full size
  more, `c = (1, 1, 1, 4)`, brings it within 2.8 nats of the plain VAE after 100 epochs,
  and puts the smallest size 13 nats behind instead of 8. No weighting was better at every
  size. Weights belong to the user: they say which size matters most.
- **Sharing the layers after the nested one costs 1 to 3 nats.** One whole decoder per
  size, as the classifiers of [1] share nothing, was better at every size after 20 epochs
  (3.0, 1.1, 0.9 and 3.2 nats). The rest of the gap, 3 to 7 nats, most likely comes from
  one encoder serving every size, the price of one code for all sizes; not measured
  further.
- **The cut plain VAE does not improve with training at the small sizes**: 281 and 195
  nats at 2 and 4 numbers after 100 epochs, against 145 and 123 for the nested VAE.

Neither change goes into the layer: weights already pass through `weight=` of the losses
or a per-size factor of the ELBO, and a decoder per size is a model the user builds (a
`MatryoshkaLinear` does not own the layers after it). The documentation states the
trade-off and the numbers, and the gallery example repeats the first comparison after
8 epochs.

Second follow-up (appendix D), asked by the user to tell a fault of the implementation
from a property of the task: the regime of [1], a classifier of MNIST digits whose
backbone ends in 64 features after a ReLU (as after the pooling of a ResNet) or a SiLU,
`MatryoshkaLinear` at 2, 4, ..., 64 before an `IndependentCategorical` head.

- **Accuracy reproduces [1] from 4 features on.** The nested model is as accurate as a
  model trained at each size alone, or slightly more: after 20 epochs 97.8 % and 97.9 %
  against 97.6 % and 97.7 % at 4 features (ReLU, SiLU), 98.1 to 98.2 % against 97.9 to
  98.0 % from 8 on. One model trained in 9 s, the six alone in 45 s.
- **At 2 features one nested seed in 3 falls behind.** Seed 0 reaches 86.9 % (ReLU) and
  86.7 % (SiLU), the two other seeds 96.6 to 96.9 %, as the models alone (96.3 to
  96.8 % when they train). The mean is 93 % against 96.6 % with SiLU. Not studied
  further: one seed, the same with both activations, so a property of that start, not
  of the ReLU.
- **The NLL matches until the models overfit.** After 5 epochs it is equal or better
  from 16 features on (SiLU: 0.079 against 0.084 at 16, 0.079 against 0.082 at 64) and
  worse at 4 (0.161 against 0.130). After 20 epochs every model has overfit (its test
  NLL rose) and the nested one more: 0.124 against 0.100 at 64 (SiLU), 0.135 against
  0.098 (ReLU). Early stopping on held-out rows applies to it as to any model.
- **The cut plain model fails at the small sizes**: 36 to 41 % and 72 to 73 % accuracy
  at 2 and 4 features with a new linear classifier, against 93 % and 98 % nested.
- **A ReLU before 2 features can kill them.** With the ReLU one model of 2 features
  trained alone in 3 predicts one digit only (11 %): both its features are dead (below).
  With the SiLU its 3 seeds reach 96.5 to 96.7 %. A nested model whose first features
  die loses its small sizes the same way.

So the layer behaves as in [1] from 4 features on; the cost on the VAE most likely comes
from its code of 16 numbers that each pay a KL, where a prefix has no spare room, against
64 features for 10 classes here.

## References

1. A. Kusupati, G. Bhatt, A. Rege, M. Wallingford, A. Sinha, V. Ramanujan,
   W. Howard-Snyder, K. Chen, S. Kakade, P. Jain, A. Farhadi. Matryoshka representation
   learning. NeurIPS 2022. arXiv:2205.13147.
2. O. Rippel, M. A. Gelbart, R. P. Adams. Learning ordered representations with nested
   dropout. ICML 2014. arXiv:1402.0915.

## Appendix A — a VAE of MNIST (`nested.py vae`, `nested.py vae --only-alone`)

Code of `d = 16` normal coordinates, standard normal prior; encoder `784–256–256`,
decoder `16–256–256–784` ending in `IndependentBernoulli`, SiLU; pixels binarised by a
fresh draw at every step, the test images by one fixed draw. Adam, learning rate 1e-3,
batches of 128, 20 epochs of the 60 000 training images, 3 seeds. Test negative ELBO in
nats per image (4 codes per image), mean ± standard deviation over seeds.

| Model | m = 2 | m = 4 | m = 8 | m = 16 |
|---|---|---|---|---|
| nested, separate weights | 152.6 ± 1.2 | 127.5 ± 1.0 | 108.1 ± 0.2 | 107.2 ± 1.2 |
| nested, tied weights (MRL-E) | 153.5 ± 1.5 | 130.0 ± 0.2 | 109.6 ± 0.4 | 107.4 ± 0.6 |
| nested, tied weights, a bias per size | 154.3 ± 0.9 | 127.3 ± 0.2 | 108.1 ± 0.3 | 106.9 ± 0.4 |
| plain, trained at size m | 142.8 ± 0.1 | 122.0 ± 0.4 | 104.0 ± 0.2 | 99.2 ± 1.0 |
| plain d = 16, cut to the m of largest KL | 255.1 ± 6.0 | 183.9 ± 5.2 | 112.2 ± 1.8 | 99.2 ± 1.0 |
| plain d = 16, cut to the first m | 347.9 ± 31.4 | 328.3 ± 33.5 | 257.8 ± 33.9 | 99.2 ± 1.0 |

Training time per model, 4 threads on a laptop CPU: 35 to 40 s for a nested VAE, 20 s for
a plain one.

## Appendix B — a scalar head (`nested.py head`)

`y = Σ_j w_j sin(1.5 x_j) + σ(x) ε`, 32 standard normal inputs, `w_j = j^-0.75`,
`σ(x) = 0.1 + 0.4 sigmoid(2 x_1) + 0.2 |x_2|`; MLP `32–128–128–32`, then the nested layer
before `IndependentNormal(event_shape=1)`, sizes `(1, 2, 4, 8, 16, 32)`; 20 000 training
rows, 10 000 test rows, 4 000 Adam steps of 256 rows, 3 seeds. Held-out NLL:

| Model | m = 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| nested, separate | 1.005 | 1.021 | 1.031 | 1.045 | 1.051 | 1.055 |
| nested, tied | 0.994 | 1.033 | 1.068 | 1.070 | 1.071 | 1.071 |
| plain, trained at size m | 1.210 | 1.031 | 1.092 | 1.054 | 1.054 | 1.048 |

One coordinate is enough, and more do not help: the NLL grows slightly with `m`, and the
central 90 % intervals cover 0.79 to 0.83 of the test rows, so the models overfit in
this regime. The measurement says nothing about calibration per size beyond that; it
shows that nesting has nothing to order when the head needs two numbers.

## Appendix C — the cost of nesting (`nested.py extra`)

The VAE of appendix A, nested with separate weights. `weights`: the negative ELBO of
size `i` multiplied by `c_i`, normalised to mean 1 (`--experiment weights`).
`decoders`: one whole decoder `m_i–256–256–784` per size instead of the nested first
layer and shared layers after it (`--experiment decoders`). `long`: 100 epochs instead
of 20 (`--experiment long`, `--weights 1 1 1 4`). Three processes ran at once with 3
threads each. Test negative ELBO, nats per image, mean over 3 seeds (standard deviations
0.1 to 1.2, except the cuts: in `results/`).

20 epochs:

| Model | m = 2 | m = 4 | m = 8 | m = 16 |
|---|---|---|---|---|
| nested, `c = 1` (appendix A) | 152.6 | 127.5 | 108.1 | 107.2 |
| nested, `c = (1, 1, 1, 2)` | 154.3 | 128.8 | 107.3 | 104.5 |
| nested, `c = (1, 1, 1, 4)` | 157.7 | 130.7 | 107.2 | 102.3 |
| nested, `c ∝ m` | 165.6 | 131.7 | 105.8 | 101.9 |
| nested, one decoder per size | 149.7 | 126.4 | 107.3 | 104.0 |
| plain, trained at size m (appendix A) | 142.8 | 122.0 | 104.0 | 99.2 |

100 epochs:

| Model | m = 2 | m = 4 | m = 8 | m = 16 |
|---|---|---|---|---|
| nested, `c = 1` | 145.5 | 123.3 | 104.6 | 102.8 |
| nested, `c = (1, 1, 1, 4)` | 151.0 | 126.5 | 103.8 | 97.5 |
| plain, trained at size m | 137.8 | 118.3 | 100.1 | 94.7 |
| plain d = 16, cut to the m of largest KL | 280.6 | 195.3 | 113.6 | 94.7 |
| plain d = 16, cut to the first m | 400.5 | 369.6 | 281.8 | 94.7 |

KL of the nested VAE with `c = 1` after 100 epochs, nats per image: 6.4, 11.0, 16.9,
18.0; of the plain VAEs: 6.9, 11.0, 17.2, 20.7.

## Appendix D — classification in the regime of [1] (`nested.py classify`)

MNIST digits, 60 000 training and 10 000 test images. Backbone `784–256–256–64` with
SiLU, ReLU after the last layer as after the pooling of a ResNet; then
`kleros.layers.MatryoshkaLinear(in_features=64, out_features=10, nested_sizes=(2, 4, 8,
16, 32, 64))` and `kleros.layers.IndependentCategorical(num_categories=10)`, the loss
`kleros.losses.NLLLoss` averaged over the sizes. Alone: the backbone ends in m features,
then `nn.Linear(m, 10)`. Cut + probe: the model alone at 64, backbone frozen, a new
`nn.Linear(m, 10)` trained for 10 epochs on its first m features (its features are
exchangeable, so the first m stand for any m chosen blind). `--activation silu`: a SiLU
instead of the last ReLU. Adam, learning rate 1e-3, batches of 128, 4 threads; mean over
3 seeds, standard deviations in `results/`. With the ReLU, the
alone model at 2 collapsed on seed 2 (11.35 % accuracy, the share of the most common
digit) and the nested one at 2 reached 86.9 % on seed 0; both enter the means. Retrained,
the collapsed model has both features dead: negative before the ReLU on every test
image (largest values -0.02 and -0.03), so they are 0 for every image, no gradient
reaches them and nothing revives them. The nested model of seed 0 has both features
alive, each 0 on 49 % and 41 % of the test images, against 20 % for the good model
alone of seed 0: a sparser code of 2 numbers, not a dead one.

Test accuracy, %:

| Model | Epochs | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| nested | 5 | 89.5 | 97.0 | 97.6 | 97.6 | 97.7 | 97.6 |
| alone | 5 | 56.5 | 96.9 | 97.3 | 97.4 | 97.6 | 97.6 |
| cut + probe | 5 | 33.9 | 72.2 | 94.9 | 97.1 | 97.8 | 97.6 |
| nested | 20 | 93.5 | 97.8 | 98.2 | 98.2 | 98.1 | 98.1 |
| alone | 20 | 68.1 | 97.6 | 98.0 | 98.0 | 98.0 | 98.0 |
| cut + probe | 20 | 35.8 | 72.6 | 93.8 | 97.7 | 98.2 | 98.0 |
| nested, SiLU | 5 | 88.7 | 96.9 | 97.6 | 97.7 | 97.7 | 97.6 |
| alone, SiLU | 5 | 87.9 | 97.1 | 97.3 | 97.5 | 97.5 | 97.6 |
| cut + probe, SiLU | 5 | 40.0 | 70.1 | 93.9 | 97.2 | 97.8 | 97.6 |
| nested, SiLU | 20 | 93.3 | 97.9 | 98.1 | 98.2 | 98.2 | 98.2 |
| alone, SiLU | 20 | 96.6 | 97.7 | 98.0 | 97.9 | 97.9 | 98.0 |
| cut + probe, SiLU | 20 | 40.9 | 72.1 | 94.1 | 97.6 | 98.2 | 98.0 |

Test NLL, nats per image:

| Model | Epochs | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| nested | 5 | 0.525 | 0.165 | 0.096 | 0.083 | 0.081 | 0.082 |
| alone | 5 | 1.173 | 0.127 | 0.091 | 0.086 | 0.080 | 0.081 |
| cut + probe | 5 | 1.645 | 0.766 | 0.176 | 0.098 | 0.077 | 0.081 |
| nested | 20 | 0.407 | 0.193 | 0.143 | 0.129 | 0.131 | 0.135 |
| alone | 20 | 1.047 | 0.164 | 0.109 | 0.105 | 0.106 | 0.098 |
| cut + probe | 20 | 1.595 | 0.725 | 0.209 | 0.092 | 0.077 | 0.098 |
| nested, SiLU | 5 | 0.562 | 0.161 | 0.094 | 0.079 | 0.077 | 0.079 |
| alone, SiLU | 5 | 0.544 | 0.130 | 0.088 | 0.084 | 0.079 | 0.082 |
| cut + probe, SiLU | 5 | 1.449 | 0.807 | 0.205 | 0.093 | 0.076 | 0.082 |
| nested, SiLU | 20 | 0.427 | 0.198 | 0.141 | 0.123 | 0.121 | 0.124 |
| alone, SiLU | 20 | 0.549 | 0.157 | 0.107 | 0.111 | 0.100 | 0.100 |
| cut + probe, SiLU | 20 | 1.418 | 0.762 | 0.203 | 0.089 | 0.074 | 0.100 |

The probe at 32 features after 20 epochs has a lower NLL than the full model it is cut
from: it is refit for 10 epochs on frozen features, which undoes part of the
overfitting of the classifier.
