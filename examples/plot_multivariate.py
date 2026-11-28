"""
Correlated targets: independent against multivariate normal
===========================================================

Two neighbouring sensors read the same quantity with noise that is correlated, and the
correlation changes with the operating point. An independent normal head fits each
reading well but ignores the correlation, so any quantity that combines the two readings,
such as their difference, gets the wrong uncertainty. The multivariate normal head
:class:`kleros.layers.MultivariateNormalTriL` learns the full covariance through its
Cholesky factor.
"""

# %%
# Two readings with input-dependent correlation
# ---------------------------------------------
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)


def make_data(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 1) * 2 - 1
    rho = 0.9 * torch.tanh(2 * x[:, 0])  # from -0.9 to 0.9
    sigma = torch.stack([0.5 + 0.3 * x[:, 0], torch.full((n,), 0.6)], -1)
    z1, z2 = torch.randn(n), torch.randn(n)
    noise = torch.stack([z1, rho * z1 + torch.sqrt(1 - rho**2) * z2], -1) * sigma
    signal = torch.cat([torch.sin(3 * x), torch.sin(3 * x) + 0.5], -1)
    return x, signal + noise


x_train, y_train = make_data(6000)
x_test, y_test = make_data(6000)


# %%
# Fit both heads
# --------------
def fit(head: kleros.layers.DistributionHead) -> nn.Module:
    head.fit_target_stats_(y_train)
    model = nn.Sequential(
        nn.Linear(1, 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, head.input_size),
        head,
    )
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(1500):
        optimizer.zero_grad()
        loss_fn(model(x_train), y_train).backward()
        optimizer.step()
    return model.eval()


heads = {
    "Independent normal": kleros.layers.IndependentNormal(event_shape=2),
    "Multivariate normal": kleros.layers.MultivariateNormalTriL(event_shape=2),
}
models = {name: fit(head) for name, head in heads.items()}

# %%
# Joint test NLL and the interval of the difference
# -------------------------------------------------
# The 90 % interval of ``y[0] - y[1]`` comes from joint samples. It is only right when
# the head knows the correlation; averaged over all inputs the errors cancel, so the
# coverage is reported where the correlation is strongly negative and strongly positive.
negative, positive = x_test[:, 0] < -0.5, x_test[:, 0] > 0.5
print(f"{'head':20} {'test NLL':>9} {'coverage, rho < -0.7':>21} {'rho > 0.7':>10}")
widths = {}
with torch.no_grad():
    for name, model in models.items():
        head, params = heads[name], model(x_test)
        nll = kleros.losses.NLLLoss(head)(params, y_test)
        samples = head.sample(params, (400,))
        diff = samples[..., 0] - samples[..., 1]
        lo, hi = torch.quantile(diff, torch.tensor([0.05, 0.95]), dim=0)
        true_diff = y_test[:, 0] - y_test[:, 1]
        covered = ((true_diff >= lo) & (true_diff <= hi)).float()
        widths[name] = hi - lo
        print(
            f"{name:20} {nll:9.3f} {covered[negative].mean():21.3f} "
            f"{covered[positive].mean():10.3f}"
        )

# %%
# Width of the interval against the input
# ---------------------------------------
# Where the readings are positively correlated their difference is precise; where they are
# negatively correlated it is not. The independent head cannot tell the two apart.
order = x_test[:, 0].argsort()
fig, ax = plt.subplots(figsize=(6, 3.6))
for name, width in widths.items():
    ax.plot(x_test[order, 0], width[order], label=name)
ax.set_xlabel("input x (correlation grows from -0.9 to 0.9)")
ax.set_ylabel("width of the 90% interval of y0 - y1")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
