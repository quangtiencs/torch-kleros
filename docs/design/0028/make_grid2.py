"""Targeted points: alpha near 1, x around zeta (the cliff of the S1 bulk)."""
import json, math, random, sys
import mpmath as mp
import ref
random.seed(7)
out = []
for i in range(int(sys.argv[1])):
    e = random.choice([-1, 1]) * 10 ** random.uniform(-6, -1)
    a = 1 + e
    b = random.choice([-1, 1]) * random.uniform(0.05, 1.0)
    zeta = -b * math.tan(math.pi * a / 2)
    x = zeta + random.choice([-1, 1]) * 10 ** random.uniform(-2, math.log10(abs(zeta)) + 0.3)
    try:
        lp = float(mp.log(ref.pdf(a, b, x)))
        if lp < -700:
            continue
        out.append(dict(a=a, b=b, x=x, lp=lp))
    except Exception as ex:
        print('fail', a, b, x, ex, file=sys.stderr)
json.dump(out, open(sys.argv[2], 'w'))
