"""Cost of the ported scores through the head API: 4000 elements, float32, one thread."""
import torch
import kleros
from common import time_ms

torch.set_num_threads(1)
print("| head | nll | crps | ratio |")
print("|---|---|---|---|")
for name in ("IndependentWeibull", "IndependentBeta", "IndependentZeroOneInflatedBeta"):
    head = getattr(kleros.layers, name)()
    g = torch.Generator().manual_seed(0)
    raw = torch.randn(4000, head.input_size, generator=g)
    p = {k: v.detach().clone().requires_grad_() for k, v in head(raw).items()}
    with torch.no_grad():
        y = head.sample(p, generator=g)
    params = list(p.values())
    t_nll = time_ms(lambda: head.nll(p, y), params)
    t_c = time_ms(lambda: head.crps(p, y), params)
    print(f"| {name} | {t_nll:.2f} ms | {t_c:.2f} ms | {t_c / t_nll:.0f}x |")
