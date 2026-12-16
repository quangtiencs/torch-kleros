# Prototypes of design 0028

Code written to measure design 0028, not library code. Run from the repository root with
its environment; mpmath and scipy come with the `dev` extra.

| Script | Measures | Output |
|---|---|---|
| `ref.py` | the mpmath reference: Nolan's integral in θ at 30 digits, `mp.quad` split where its exponent crosses fixed levels; the closed form at `x = ζ` | — |
| `make_grid.py` | random `(α, β, x)` with the reference log density, cdf and survival function: α near 1, near 2 and small; `β` uniform, 0, ±1 or tiny; `x` in the bulk, the far tails and around `ζ` | `results/grid_ref.json` (four seeds of 100 points) |
| `make_grid2.py` | the same around `ζ` for `α` near 1 | — |
| `near1_ref.py` | a lattice near the Cauchy distribution: `\|α − 1\|` from 1e-6 to 3e-2, `\|β\|` from 0 to 3e-2, seven `x` | `results/near1_ref.json` |
| `final_eval.py` | the error budget of appendix A: float64 against mpmath, float32 against float64 on 20 000 random points | `results/error_budget.txt` |
| `scipy_compare.py` | appendix B: `scipy.stats.levy_stable` and kleros against the same references | `results/scipy_compare.json` |
| `fit.py` | appendix C: `α` and `β` learned by Adam on 4000 draws, from both starts | `results/fit.txt` |

```bash
.venv/bin/python docs/design/0028/final_eval.py docs/design/0028/results
.venv/bin/python docs/design/0028/scipy_compare.py docs/design/0028/results docs/design/0028/results/scipy_compare.json
.venv/bin/python docs/design/0028/fit.py            # about 20 minutes
python make_grid.py 100 1 grid_1.json               # mpmath, about 70 ms a point
```
