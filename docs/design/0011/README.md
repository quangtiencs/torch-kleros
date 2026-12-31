# Prototypes of design 0011

Code written to measure design 0011 (appendices A, B and C), not library code. `proto.py`
restates the published closed forms that the design compares the library's centred forms
with. Run from this folder with the repository's environment.

| Script | Measures | Output |
|---|---|---|
| `proto.py` | the published CRPS of each family, as its source prints it | — |
| `accuracy.py` | A1–A6: the closed forms against quadrature, float32 against float64, narrow distributions against the published forms, a large location, gradients at large raw values | `results/accuracy.json` |
| `fit.py` | B: fits on nineteen synthetic tasks with known conditional quantiles, with `NLLLoss`, `CRPSLoss`, the score from samples and the pinball loss on 19 levels | `results/fit.json`, `results/lr-*.json` |
| `gamma_floor.py` | the addendum: the float32 gamma score at a relative spread of 0.01 against the rounding of `y` | `results/gamma_floor.json` |
| `cost.py` | C: the time of one loss and its backward pass, per head and loss (one thread) | `results/cost.json` |
| `tables.py` | prints the tables of appendices B and C from the result files | — |

```bash
../../../.venv/bin/python accuracy.py results/accuracy.json              # about 5 minutes
../../../.venv/bin/python accuracy.py results/accuracy.json LogNormal    # a selection, merged
../../../.venv/bin/python fit.py results/fit.json                        # about 3 hours on one core
../../../.venv/bin/python fit.py results/fit.json "task=normal" "loss=CRPS"   # a selection, merged
../../../.venv/bin/python fit.py results/lr-0.01.json lr=1e-2 loss=NLL loss=CRPS
../../../.venv/bin/python gamma_floor.py results/gamma_floor.json
../../../.venv/bin/python cost.py results/cost.json                      # idle machine
../../../.venv/bin/python tables.py
```

`task=` selects the tasks whose name starts with the value, `loss=` a loss by its exact
name. The learning-rate files are named `lr-<rate>.json`, which `tables.py` reads the rate
from; `fit.json` holds the rate 3e-3. All scripts import the installed `kleros`.
