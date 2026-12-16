"""Random (alpha, beta, x) points with mpmath log-density and cdf, cached as JSON."""
import json, math, random, sys
import mpmath as mp
import ref

random.seed(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
n = int(sys.argv[1])
out = []
for i in range(n):
    kind = random.random()
    if kind < 0.15:
        a = 1 + random.choice([-1, 1]) * 10 ** random.uniform(-6, -1)
    elif kind < 0.25:
        a = 2 - 10 ** random.uniform(-5, -0.5)
    elif kind < 0.35:
        a = random.uniform(0.2, 0.6)
    else:
        a = random.uniform(0.5, 2.0)
    b = random.uniform(-1, 1) if random.random() < 0.7 else random.choice([-1, 1, 0, 10 ** random.uniform(-6, -1)])
    xk = random.random()
    if xk < 0.5:
        x = random.uniform(-5, 5)
    elif xk < 0.85:
        x = random.choice([-1, 1]) * 10 ** random.uniform(0.5, 12)
    else:
        zeta = -b * math.tan(math.pi * a / 2) if a != 1 else 0.0
        x = zeta + random.choice([-1, 1]) * 10 ** random.uniform(-8, 0)
    try:
        lp = float(mp.log(ref.pdf(a, b, x)))
        F = ref.cdf(a, b, x) if a != 1 else None
        rec = dict(a=a, b=b, x=x, lp=lp)
        if F is not None:
            rec["cdf"] = float(F)
            rec["sf"] = float(1 - F)
        out.append(rec)
    except Exception as e:  # noqa: BLE001
        print("fail", a, b, x, e, file=sys.stderr)
    if i % 20 == 0:
        print(i, file=sys.stderr, flush=True)
json.dump(out, open(sys.argv[3], "w"))
