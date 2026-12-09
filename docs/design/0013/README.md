# Prototypes of design 0013

Code written to measure design 0013 (appendices A and B), not library code. `proto.py`
holds the candidate formulas: the bounded log link of `ν`, the normalising constant with
its series, the log density and the three scale links A, B and C. Run from this folder
with the repository's environment.

| Script | Measures | Output |
|---|---|---|
| `proto.py` | the candidate formulas | — |
| `fisher.py` | F1: correlation of the estimates of `log scale` and `ν` under A, B, C. F2: the series of `C(ν)` against mpmath. F3: float32 errors of `C(ν)`. F4: the gradient of the branch split of `log(1 + t²)` | `results/fisher.json` |
| `fit.py` | G: training an MLP with each link on Student-t and normal data, three seeds | `results/fit.json` |
| `summary.py` | the table of appendix B from `results/fit.json` | `results/fit_summary.json` |

```bash
../../../.venv/bin/python fisher.py results/fisher.json
../../../.venv/bin/python fit.py results/fit.json            # about 1 minute
../../../.venv/bin/python summary.py results/fit.json results/fit_summary.json
```
