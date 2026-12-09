"""Summarise results/fit.json: steps to converge, per link and true nu (mean of 3 seeds)."""

import json
import math
import sys
from collections import defaultdict

res = json.load(open(sys.argv[1]))
every = res["every"]
table = defaultdict(list)
for r in res["runs"]:
    nll, nu = r["nll"], r["nu"]
    final_nll, final_nu = nll[-1], nu[-1]
    s_nll = next(i for i, v in enumerate(nll) if all(w - final_nll < 0.01 for w in nll[i:]))
    s_nu = next(
        i for i, v in enumerate(nu) if all(abs(math.log(w / final_nu)) < 0.1 for w in nu[i:])
    )
    nu1000 = nu[1000 // every]
    table[(r["true_nu"], r["link"])].append(
        (s_nll * every, s_nu * every, final_nll, final_nu, nu1000)
    )
out = []
for (true_nu, link), rows in table.items():
    k = len(rows)
    row = {
        "true_nu": true_nu,
        "link": link,
        "steps_nll_within_0.01": sum(r[0] for r in rows) / k,
        "steps_nu_within_10pct": sum(r[1] for r in rows) / k,
        "final_nll": sum(r[2] for r in rows) / k,
        "final_nu": [round(r[3], 1) for r in rows],
        "nu_at_1000": [round(r[4], 1) for r in rows],
    }
    out.append(row)
    print(row)
json.dump(out, open(sys.argv[2], "w"), indent=1, allow_nan=True)
