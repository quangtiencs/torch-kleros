"""Same weights and same numbers as ``tabm`` 0.0.3, when it is installed."""

import pytest
import torch

import kleros

tabm = pytest.importorskip("tabm")

L = kleros.layers
D, K, H = 10, 5, 16


@pytest.mark.parametrize(("sharing", "arch_type"), [("batch", "tabm"), ("mini", "tabm-mini")])
@pytest.mark.parametrize(
    ("feature_sizes", "scaling_init"), [((1,) * D, "random-signs"), ((4, 2, 4), "normal")]
)
def test_backbone_matches_tabm(
    sharing: str, arch_type: str, feature_sizes: tuple[int, ...], scaling_init: str
) -> None:
    torch.manual_seed(0)
    upstream = tabm.make_tabm_backbone(
        d_in=D,
        n_blocks=3,
        d_block=H,
        dropout=0.1,
        k=K,
        arch_type=arch_type,
        start_scaling_init=scaling_init,
        start_scaling_init_chunks=list(feature_sizes),
    ).double()
    torch.manual_seed(0)
    ours = L.TabMBackbone(
        in_features=D, feature_sizes=feature_sizes, ensemble_size=K, hidden_size=H, sharing=sharing
    ).double()
    theirs = upstream.state_dict()
    assert theirs.keys() == ours.state_dict().keys()
    for name, value in ours.state_dict().items():  # a seed draws the same weights
        assert torch.equal(value, theirs[name]), name

    for p in upstream.parameters():
        torch.nn.init.normal_(p)
    ours.load_state_dict(upstream.state_dict())
    x = 3 * torch.randn(64, D, dtype=torch.float64)
    want = upstream.eval()(x[:, None].expand(-1, K, -1))
    torch.testing.assert_close(ours.eval()(x), want, rtol=0, atol=0)

    per_member = L.TabMBackbone(
        in_features=D,
        feature_sizes=feature_sizes,
        ensemble_size=K,
        hidden_size=H,
        sharing=sharing,
        dropout=0.0,
        per_member_batches=True,
    ).double()
    per_member.load_state_dict(upstream.state_dict())
    rows = torch.randn(64, K, D, dtype=torch.float64)
    torch.testing.assert_close(per_member.train()(rows), upstream(rows), rtol=0, atol=0)


def test_linear_ensemble_matches_tabm() -> None:
    torch.manual_seed(1)
    upstream = tabm.LinearEnsemble(H, 3, k=K)
    torch.manual_seed(1)
    ours = L.LinearEnsemble(in_features=H, out_features=3, ensemble_size=K)
    for name, value in ours.state_dict().items():
        assert torch.equal(value, upstream.state_dict()[name]), name
    x = torch.randn(64, K, H)
    torch.testing.assert_close(ours(x), upstream(x), rtol=0, atol=0)
