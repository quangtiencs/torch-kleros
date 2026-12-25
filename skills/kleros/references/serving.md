# Serving

Three formats compute the same named outputs from the model inputs:

| Format | Function | Runs on | Choose it when |
|---|---|---|---|
| ONNX | `kleros.serving.export_onnx` | any ONNX runtime | the server is not PyTorch (C#, Java, JS, TensorRT) |
| `.pt2` program | `kleros.serving.export_pt2` | PyTorch | the server runs PyTorch; results equal eager exactly |
| AOTInductor | `kleros.serving.export_pt2(..., aoti=True)` | PyTorch or C++ libtorch | latency matters, or C++ without Python |

## ONNX

`kleros.serving.export_onnx` exports a model that ends in a head as a **deterministic** ONNX
graph computing summaries and quantiles straight from the model inputs. It needs the extra:
`pip install "torch-kleros[export]"`.

```python
import os
import tempfile

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

import kleros

head = kleros.layers.IndependentNormal(event_shape=1)
model = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, head.input_size), head)
path = os.path.join(tempfile.mkdtemp(), "model.onnx")
kleros.serving.export_onnx(
    model,
    torch.randn(8, 4),  # example input; batch size >= 2, the batch dim stays dynamic
    path,
    summaries=("mean", "stddev"),
    quantiles=(0.05, 0.5, 0.95),
)

session = ort.InferenceSession(path)
names = [o.name for o in session.get_outputs()]
outputs = dict(zip(names, session.run(None, {"x": np.random.randn(3, 4).astype(np.float32)})))
assert names == ["mean", "stddev", "p5", "p50", "p95"]
assert outputs["p50"].shape == (3, 1)
```

## Outputs

- One output per summary, named as the summary (`"mean"`, `"stddev"`, `"probs"`, ...).
  `summaries=None` serves `head.default_summaries()`; it must be a subset of
  `head.supported_summaries()`.
- One output per quantile level: `"p"` plus the level in percent, `_` as decimal point
  (`0.5` gives `"p50"`, `0.025` gives `"p2_5"`). `quantiles=None` serves
  `head.default_quantiles()`.
- `upper_cvar=(0.95, 0.99)` and `lower_cvar=(0.05,)` add one output per level, named like
  quantiles: `"upper_cvar95"`, `"upper_cvar99"`, `"lower_cvar5"`. Only for heads with
  `head.has_cvar`; pass a sequence, even for one level. `"entropy"` is a summary of every
  head with `head.has_entropy`.
- `include_params=True` adds `"params.<name>"` for every distribution parameter.
- `noise_input=True` adds the input `"noise"` (multi-part noise: `"noise.<part>"`, for example
  `"noise.eps"` and `"noise.u"` for mixtures) and the output `"sample"`. The caller draws the
  noise, shape `(S, batch, *event_shape)`; in Python, `head.base_noise(params, (S,))` draws it
  with the right parts and shapes. `IndependentTweedie` has no quantiles and no noise, so it
  serves neither: export it with the defaults (`mean`) or `summaries=`.
- The metadata key `"kleros"` holds JSON with the head's class and constructor arguments, the
  input and output names and shapes, the exact levels of the quantiles and tail means, and
  the library versions.

## Requirements and pitfalls

- The head must be the **last module** and the model must return its params dict. If the head
  is not found automatically, pass `head=`.
- Several inputs need `input_names=(...)`; one input is named `"x"`.
- With `dynamic_batch=True` (the default), example inputs need a batch size of at least 2
  (`torch.export` specialises size-1 dims); a static batch takes any size.
- The exporter switches the model to `eval()` under `torch.no_grad()` and restores it after.
- Standardisation statistics are baked into the graph: call `estimate_target_stats_` before export,
  and outputs are in original units.
- Heads whose quantiles need a root finder unroll its steps per level into the graph, one cdf
  evaluation each: 6 Newton steps for the gamma and hurdle gamma heads, 5 Halley steps for
  the beta, Dirichlet and power spherical heads, 6 Newton steps for von Mises below a
  concentration of 50 (closed form above), 2 for the Poisson, binomial and negative binomial
  heads (after Newton on a signed root, without a cdf; the negative binomial heads first take
  the 6 Newton steps of a gamma quantile), `bisection_steps` for mixtures. When the graph is
  too large or slow, serve fewer levels, serve `mean`/`stddev` only, or build a mixture with
  a smaller `bisection_steps` (fewer steps mean less accurate quantiles).
- Validate a new export once: run the session on held-out inputs and compare with the eager
  `head.mean(model(x))` and `head.quantiles(...)` (tolerances about `rtol=1e-4`).

## PyTorch programs

`kleros.serving.export_pt2` takes every argument of `export_onnx` (same output names, noise
inputs and metadata) and needs no extra. `kleros.serving.load_pt2` returns a
`kleros.serving.ServedProgram` that takes tensors by input name and returns a dict by output
name.

```python
import os
import tempfile

import torch
import torch.nn as nn

import kleros

head = kleros.layers.IndependentNormal(event_shape=1)
model = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, head.input_size), head)
path = os.path.join(tempfile.mkdtemp(), "model.pt2")
kleros.serving.export_pt2(model, torch.randn(8, 4), path, quantiles=(0.05, 0.5, 0.95))

program = kleros.serving.load_pt2(path)  # either format, detected from the file
out = program(torch.randn(3, 4))  # one input: a tensor; several: {"name": tensor}
assert program.output_names == ("mean", "p5", "p50", "p95")
assert program.metadata["format"] == "exported_program"
```

- `aoti=True` compiles with AOTInductor: the fastest format, also loadable from C++ through
  `AOTIModelPackageLoader` (metadata JSON under the key `"kleros"` of `get_metadata()`). It
  needs a C++ compiler at export, takes seconds to a minute, may differ from eager in the last
  digits, and runs only on the same kind of machine (CPU architecture or CUDA device).
- Compile for the serving device: example inputs on CUDA give a CUDA package.
- Both formats are tied to the torch version that exported them: export again after upgrading
  torch. Keep ONNX for runtimes outside PyTorch.
