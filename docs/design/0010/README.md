# Prototypes of design 0010

Code written to measure design 0010 (appendices A, B and C), not library code. `proto.py`
holds the candidate formulas and both parameterisations that the design compares. Run from
this folder with the repository's environment.

| Script | Measures | Output |
|---|---|---|
| `proto.py` | the quantile function, cdf, density, mean, variance and CRPS of a piecewise-linear quantile function with exponential tails; fixed and learned levels; the CRPS formula of GluonTS, restated | — |
| `accuracy.py` | A1–A6: the closed forms against quadrature, round trips, float32 against float64, a large location, gradients at large raw values, the CRPS against the GluonTS formula | `results/accuracy.json` |
| `fit.py` | B: fits on five synthetic tasks with known conditional quantiles, against `IndependentNormal`, `IndependentJohnsonSU` and `IndependentMixtureNormal` | `results/fit.json` |
| `cost.py` | C: ONNX graph size and latency (onnxruntime and eager, one thread) | `results/cost.json` |
| `tables.py` | prints the tables of appendices B and C from the result files | — |

```bash
../../../.venv/bin/python accuracy.py results/accuracy.json
../../../.venv/bin/python fit.py results/fit.json                        # about 40 minutes
../../../.venv/bin/python fit.py results/fit.json "task=normal" "model=spline K=9"   # a selection, merged
../../../.venv/bin/python cost.py results/cost.json                      # idle machine
../../../.venv/bin/python tables.py
```

`fit.py` and `cost.py` import the installed `kleros` for the heads they compare with.
