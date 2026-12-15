"""Numerical embeddings against rtdl_num_embeddings itself, when it is installed.

rtdl_num_embeddings is not a dependency: these tests run where it happens to be installed
(``pip install rtdl_num_embeddings``) and are skipped elsewhere. The parameter names are
the same, so the weights of its linear and periodic embeddings load into the kleros
layers; the piecewise-linear weight needs its rows moved around the padding.
"""

import warnings

import pytest
import torch

import kleros

rtdl = pytest.importorskip("rtdl_num_embeddings")
L = kleros.layers
F = 4


def _train() -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    n = 2000
    return torch.stack(
        [
            torch.randn(n, generator=g, dtype=torch.float64) * 1e3 + 2.5e5,
            torch.randint(0, 5, (n,), generator=g).double(),
            torch.randn(n, generator=g, dtype=torch.float64).exp(),
            (torch.arange(n) >= n - 100).double(),  # a single bin
        ],
        1,
    )


def _x() -> torch.Tensor:
    x = _train()[:64]
    return torch.cat([x, 3 * x - 7])


@pytest.fixture(autouse=True)
def _float64():
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)  # upstream builds its weights in the default dtype
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # single-bin and version warnings
            yield
    finally:
        torch.set_default_dtype(default)


def test_linear_embeddings_equal_upstream() -> None:
    for ours, theirs in [
        (L.LinearEmbeddings(num_features=F, embedding_dim=8), rtdl.LinearEmbeddings(F, 8)),
        (L.LinearReLUEmbeddings(num_features=F, embedding_dim=8), rtdl.LinearReLUEmbeddings(F, 8)),
    ]:
        ours.load_state_dict(theirs.state_dict())
        torch.testing.assert_close(ours(_x()), theirs(_x()), rtol=0, atol=0)


@pytest.mark.parametrize(("lite", "activation"), [(True, True), (False, True), (False, False)])
def test_periodic_embeddings_equal_upstream(lite: bool, activation: bool) -> None:
    kwargs = {"frequency_init_scale": 0.3, "activation": activation, "lite": lite}
    theirs = rtdl.PeriodicEmbeddings(F, 16, n_frequencies=12, **kwargs)
    ours = L.PeriodicEmbeddings(num_features=F, embedding_dim=16, num_frequencies=12, **kwargs)
    ours.load_state_dict(theirs.state_dict())
    x = (_x() - _train().mean(0)) / _train().std(0)
    torch.testing.assert_close(ours(x), theirs(x), rtol=0, atol=0)


@pytest.mark.parametrize("num_bins", [2, 7, 48])
def test_bins_equal_upstream(num_bins: int) -> None:
    theirs = rtdl.compute_bins(_train(), n_bins=num_bins)
    ours = L.PiecewiseLinearEncoding(num_features=F, num_bins=num_bins).double()
    ours.estimate_bins_(_train())
    for i, edges in enumerate(theirs):
        assert int(ours.bin_counts[i]) == len(edges) - 1
        torch.testing.assert_close(ours.bin_edges[i, : len(edges)], edges, rtol=1e-12, atol=0)


def _layout(counts: list[int], num_bins: int) -> torch.Tensor:
    """Components of each feature that upstream keeps: the first count - 1 and the last."""
    keep = torch.zeros(F, num_bins, dtype=torch.bool)
    for i, c in enumerate(counts):
        keep[i, : c - 1] = True
        keep[i, -1] = True
    return keep


@pytest.mark.parametrize("num_bins", [2, 7, 48])
def test_encoding_equals_upstream_without_padding(num_bins: int) -> None:
    bins = rtdl.compute_bins(_train(), n_bins=num_bins)
    ours = L.PiecewiseLinearEncoding(num_features=F, num_bins=num_bins).double()
    ours.estimate_bins_(_train())
    keep = _layout([len(b) - 1 for b in bins], num_bins).flatten()
    got = ours(_x())
    # Upstream's x / w - b / w loses the digits of x that the centred form keeps.
    want = rtdl.PiecewiseLinearEncoding(bins)(_x())
    torch.testing.assert_close(got[:, keep], want, rtol=1e-9, atol=1e-9)
    assert (got[:, ~keep] == 0).all()


@pytest.mark.parametrize("version", ["A", "B"])
@pytest.mark.parametrize("activation", [False, True])
def test_embeddings_equal_upstream(version: str, activation: bool) -> None:
    num_bins, dim = 8, 6
    bins = rtdl.compute_bins(_train(), n_bins=num_bins)
    counts = [len(b) - 1 for b in bins]
    theirs = rtdl.PiecewiseLinearEmbeddings(bins, dim, activation=activation, version=version)
    ours = L.PiecewiseLinearEmbeddings(
        num_features=F, embedding_dim=dim, num_bins=num_bins, activation=activation,
        version=version,
    ).double()  # fmt: skip
    ours.estimate_bins_(_train())
    torch.nn.init.normal_(ours.linear.weight)
    # Upstream's weight has max(counts) rows; ours num_bins, with padding rows between.
    keep = _layout(counts, num_bins)
    weight = torch.zeros(F, max(counts), dim)
    for i in range(F):
        rows = ours.linear.weight[i][keep[i]]
        weight[i, : len(rows) - 1], weight[i, -1] = rows[:-1], rows[-1]
    state = {k: v for k, v in ours.state_dict().items() if k.startswith("linear")}
    state["linear.weight"] = weight
    theirs.load_state_dict({**theirs.state_dict(), **state})
    torch.testing.assert_close(ours(_x()), theirs(_x()), rtol=1e-9, atol=1e-9)
