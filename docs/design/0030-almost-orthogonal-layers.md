# 0030 — Almost-orthogonal layers

- **Status**: accepted, implemented
- **Date**: proposed and accepted 2026-12-17
- **Source**: the almost-orthogonal Lipschitz (AOL) layers of Prach and Lampert [1], their
  Theorem 1 and Lemma 2. No code is taken from another library; the authors' code (MIT,
  TensorFlow) was read for its constant `ε` and its initialisation only
- **Amends**: `SPEC.md` §1, §2 (a new term, *almost-orthogonal layer*) and §4.0; design
  0006, D8, whose spectral layers bound the Lipschitz constant by an estimate

The spectral layers of design 0006 (D8) bound the Lipschitz constant of a backbone by power
iteration. Their bound is an estimate: it lags the changing weights, approaches `σ` from
below, and for a convolution holds on one input size only, fixed when the layer is built.
Prach and Lampert [1] give a bound that is a theorem instead. They rescale each column of
the weight `P` by `D_ii = (Σ_j |PᵀP|_ij)^(−1/2)`, which gives `‖PD‖₂ ≤ 1` for every `P`
(Theorem 1). For a convolution, the same rescaling of the kernel bounds the operator norm on
inputs of every size (Lemma 2). There is no state and no iteration, and the rescaling is
tight, `PD` orthogonal, when the columns of `P` are orthogonal. In the experiments of [1],
training left the weights close to orthogonal, hence the name.

This design adds `AOLLinear`, `AOLConv1d` and `AOLConv2d` to `layers/spectral/`, next to
the spectral layers they can replace.

## Decisions

- **D1 — A `coeff` multiplier, default 1.** The layers apply `c · P D`, so their Lipschitz
  constant is at most `c` = `coeff`. `coeff=1` is the layer of [1]. A residual block
  `x + g(x)` keeps its lower bound `1 − c` only with `c < 1`: that is the recipe of design
  0006 for distance-aware backbones, and it needs the multiplier. Unlike the spectral
  layers, the bound is hard: `c P D` is not left unchanged when its norm is already below
  `c`, and `coeff` has a default, since the paper's layer is the natural one. The check and
  the message of `coeff` are those of the spectral layers.
- **D2 — `ε = 10⁻⁶` added to each sum before the inverse square root**, as in the authors'
  code. The paper sets `D_ii = 0` for a zero column instead. `ε` only lowers `D`, so the
  bound still holds. It keeps a zero column at zero with a finite gradient, where
  `rsqrt(0)` would give an infinite one, and it needs no branch on tensor values (SPEC
  §8.6). Its effect is relative, `ε / Σ_j |PᵀP|_ij`, at most `10⁻⁶` at the start of D3
  when `out ≥ in`, where every column has norm 1. The layer does not change when `P` is
  multiplied by a positive scalar (a negative one flips its sign), but it does when one
  column alone is rescaled, through the sums of the other columns. `ε` matters only where the sums come near `10⁻⁶`, which
  weight decay, by shrinking the whole of `P`, can bring about.
- **D3 — Orthogonal start, zero bias**, as recommended in [1] (§5) and done in the authors'
  code. `AOLLinear` draws its weight with `torch.nn.init.orthogonal_`, so the layer starts
  as `c` times an isometry when `out_features ≥ in_features`. The convolutions put, per
  group, an orthogonal matrix at the tap `(k − 1) // 2` of every dim and zeros elsewhere.
  With an odd `k`, stride 1 and padding `dilation · (k − 1) // 2` (the "same" convolution)
  that is again an isometry, the identity Jacobian of [1] when the channels are equal. An
  even `k` has no "same" padding: the output is shorter than the input, and the start is
  not an isometry. A Kaiming start, as
  `nn.Linear` has, would make the layers contract: on a Gaussian `n × n` weight the norm of
  `PD` averages 0.86, 0.70 and 0.53 for `n` = 16, 64 and 256 (below).
- **D4 — Recomputed at every forward pass, in `train` and `eval` alike.** The rescaled
  weight depends on the weight only. Caching it in `eval` mode would be hidden state
  (SPEC §4.3) that a `load_state_dict` or an optimiser step could leave stale. Its cost does
  not depend on the batch. In an ONNX graph it acts on constants: the exporter folds
  the autocorrelation of the kernel, and onnxruntime folds the rest (`Abs`, `ReduceSum`,
  `Sqrt`, `Reciprocal`) when it creates the session. The session then runs the same
  convolutions and matrix product as the plain layers (`tests/layers/spectral/test_aol.py`).
  A `.pt2` program without AOTInductor keeps the rescaling and runs it at every call.
  The rescaling runs in at least float32 with autocast off, as in the spectral layers
  (SPEC §8.1, §8.2), and is then rounded to the dtype of the weight. The bound is for the
  exact rescaled weight: rounding moves each entry by at most `u` times itself (`u` the
  unit roundoff), so the norm of an `m × n` weight can grow by up to a factor
  `1 + u √min(m, n)`. That is negligible in float32 (`u = 2⁻²⁴`) but not in bfloat16
  (`2⁻⁸`) or float16 (`2⁻¹¹`); on orthogonal 16 × 16 weights rounded to bfloat16 the
  test measures a norm above `coeff`.
- **D5 — Every argument of the plain convolution**: stride, zero padding of any size,
  dilation and groups. Lemma 2 of [1] scales input channel `i` by
  `d_i = (Σ_j Σ_t |Σ_o (P_oi ⋆ P_oj)(t)|)^(−1/2)`, `t` over the `(2k − 1)^d` offsets. Its
  proof (appendix A.1 of [1]) assumes stride 1 and the maximal padding `k − 1`, and
  extends to less padding by cropping the output; the discussion of the lemma adds
  dilation, a convolution with zeros in its kernel. [1] does not discuss strides or
  groups. Every argument reduces to the maximally padded convolution (derivation below,
  which restates the padding and dilation cases of [1]), so the layers take the
  arguments of `nn.Conv1d` and `nn.Conv2d` except `padding_mode` and string paddings, as
  the spectral convolutions do. They take no `input_size`: the bound holds for every
  input size.
- **D6 — In `layers/spectral/`, under a term of its own.** The package holds the
  drop-in layers with a bounded Lipschitz constant (AGENTS.md), so the checks of
  `_base.py` are shared. *Spectral layer* (SPEC §2) means the division by
  `max(1, σ / coeff)`, which these layers do not do, so they get the term
  *almost-orthogonal layer* instead.

## The convolution bound for every argument

Let `A` be the convolution with stride 1 and full zero padding `k − 1` on inputs of any
size. Lemma 2 of [1] gives `‖A D‖₂ ≤ 1`. Each other argument composes `A D` with a map of
norm at most 1, or splits it into such convolutions:

- **Padding `p`.** With `p ≤ k − 1` the output is a crop of the output of `A`: a
  restriction to a subset of coordinates, of norm 1. With `p > k − 1` the extra outputs
  see only padding and are zero in the linear part.
- **Stride `s`.** The output is the stride-1 output at every `s`-th position: again a
  restriction to a subset of coordinates.
- **Dilation `q`.** The dilated kernel touches only inputs whose positions agree modulo
  `q` in each dim. The input splits into `q^d` interleaved grids, the convolution into one
  dense convolution with the undilated kernel per grid, and its operator norm is the
  largest of theirs. The undilated kernel gives the same sums: its autocorrelation equals
  that of the dilated kernel, without the zeros.
- **Groups `G`.** The map is block diagonal, one block per group, so its norm is the
  largest of the blocks', each bounded by the rescaling of its own kernel.

A `1 × 1` kernel gives the rescaling of `AOLLinear`. Three tests check the claims:
`test_conv_operator_norm_is_bounded_on_every_input_size` builds `A` as an explicit matrix
for strides, paddings, dilations, groups, even kernels and two input sizes, and finds the
norm at most `c(1 + 10⁻¹²)` over random kernels. `test_conv_rescaling_matches_the_explicit_correlations`
checks the sums against explicit loops over the offsets. `test_grouped_conv_is_the_separate_convolutions`
checks the groups.

## Measurements

Apple M2, torch 2.15.0, 4 threads, float32, one SGD step (forward, backward, update) on the
mean square of the output.

| Layer | `nn` plain | `Spectral*` | `AOL*` |
|---|---|---|---|
| linear 256 → 256, batch 256 | 0.30 ms | 0.52 ms | 0.63 ms |
| conv 64 → 64, 3 × 3, padding 1, 32 × 32, batch 64 | 36.2 ms | 37.2 ms | 40.0 ms |

The rescaling costs `O(in² · out)` for a linear layer, a product `PᵀP` the size of the
weight. A convolution needs an autocorrelation of the kernel, `O(in² · out · (2k − 1)^d ·
k^d)`. Neither depends on the batch: they are about 10 % of a step of this convolution and
double a step of the small linear layer.

Norm of `PD` for a Gaussian `n × n` weight, mean over 20 draws: 0.864 (`n` = 16), 0.699
(64), 0.529 (256). The bound is loose for weights far from orthogonal, hence D3.

`examples/plot_certified_robustness.py` measures what the known bound buys: on the
two moons, a network of `AOLLinear` layers with the bound `L = 4` is certified at radius 0.2 on
91.8 % of the test points where a gradient attack still fails on 92.0 %, while the
product of the spectral norms of an `nn.Linear` network (113) certifies none. Trained
`AOLConv1d` layers reach operator norms of 0.94 to 0.995 against their bound of 1.

## Out of scope

- Whether the hard bound costs accuracy on tabular data, and whether AOL backbones beat
  soft spectral normalisation for the OOD scores of design 0006. [1] measures certified
  robustness on images only, and the gallery example of the spectral layers has not been
  rerun with these layers.
- The other 1-Lipschitz layers compared by Prach et al. [2] (BCOP, Cayley, CPL, LOT, SLL,
  SOC), and the MaxMin activation and the concatenation pooling of the architecture in [1].

## References

1. B. Prach and C. H. Lampert, "Almost-orthogonal layers for efficient general-purpose
   Lipschitz networks", ECCV 2022. arXiv:2208.03160
2. B. Prach, F. Brau, G. Buttazzo and C. H. Lampert, "1-Lipschitz layers compared:
   memory, speed, and certifiable robustness", 2023. arXiv:2311.16833
