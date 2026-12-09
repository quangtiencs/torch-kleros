"""Tests specific to Wishart and InverseWishart."""

import pytest
import torch

import kleros


def test_constructor_validation() -> None:
    for cls in (kleros.layers.Wishart, kleros.layers.InverseWishart):
        with pytest.raises(ValueError, match=r"\(p, p\)"):
            cls(event_shape=(3,), df=5.0)
        with pytest.raises(ValueError, match=r"\(p, p\)"):
            cls(event_shape=(2, 3), df=5.0)
        with pytest.raises(ValueError, match=r"\(p, p\)"):
            cls(event_shape=(1, 1), df=5.0)
        with pytest.raises(ValueError, match="df > p - 1"):
            cls(event_shape=(3, 3), df=2.0)


def test_inverse_wishart_moment_existence() -> None:
    # For p = 2: mean exists for df > 3, stddev for df > 5.
    h3 = kleros.layers.InverseWishart(event_shape=(2, 2), df=3.0)
    assert h3.supported_summaries() == ()
    assert h3.default_summaries() == ()
    p3 = h3(torch.zeros(2, h3.input_size))
    with pytest.raises(ValueError, match="mean"):
        h3.mean(p3)
    with pytest.raises(ValueError, match="stddev"):
        h3.stddev(p3)

    h4 = kleros.layers.InverseWishart(event_shape=(2, 2), df=4.0)
    assert h4.supported_summaries() == ("mean",)
    assert h4.default_summaries() == ("mean",)
    p4 = h4(torch.zeros(2, h4.input_size))
    assert torch.isfinite(h4.mean(p4)).all()
    with pytest.raises(ValueError, match="stddev"):
        h4.stddev(p4)


def test_non_spd_and_asymmetric_targets_get_minus_inf() -> None:
    for cls in (kleros.layers.Wishart, kleros.layers.InverseWishart):
        head = cls(event_shape=(2, 2), df=6.0)
        p = head(torch.zeros(3, head.input_size, dtype=torch.float64))
        bad = torch.stack(
            [
                torch.tensor([[1.0, 2.0], [2.0, 1.0]]),  # indefinite
                torch.tensor([[1.0, 0.5], [0.0, 1.0]]),  # asymmetric
                torch.tensor([[-1.0, 0.0], [0.0, -1.0]]),  # negative definite
            ]
        ).double()
        lp = head.log_prob(p, bad)
        assert torch.all(lp == -torch.inf)


def test_wishart_and_inverse_wishart_kl_symmetry_and_consistency() -> None:
    g = torch.Generator().manual_seed(0)
    w = kleros.layers.Wishart(event_shape=(3, 3), df=7.0)
    iw = kleros.layers.InverseWishart(event_shape=(3, 3), df=7.0)
    p = w(torch.randn(5, w.input_size, generator=g, dtype=torch.float64))
    q = w(torch.randn(5, w.input_size, generator=g, dtype=torch.float64))
    # KL(IW(df, L1 L1^T) || IW(df, L2 L2^T)) == KL(W(df, L2 L2^T) || W(df, L1 L1^T)).
    torch.testing.assert_close(iw.kl_divergence(p, q), w.kl_divergence(q, p))
    # Verify Wishart KL against Monte Carlo expectation.
    s = w.sample(p, (20_000,), generator=torch.Generator().manual_seed(1))
    wide_p = {"scale_tril": p["scale_tril"].expand(20_000, -1, -1, -1)}
    wide_q = {"scale_tril": q["scale_tril"].expand(20_000, -1, -1, -1)}
    mc = (w.log_prob(wide_p, s) - w.log_prob(wide_q, s)).mean(0)
    torch.testing.assert_close(w.kl_divergence(p, q), mc, rtol=5e-2, atol=5e-2)


def test_partial_mask_is_out_of_support() -> None:
    head = kleros.layers.Wishart(event_shape=(2, 2), df=5.0)
    p = head(torch.zeros(2, head.input_size, dtype=torch.float64))
    y = torch.eye(2, dtype=torch.float64).expand(2, 2, 2)
    partial_mask = torch.tensor([[[True, False], [True, True]], [[True, True], [True, True]]])
    loss_fn = kleros.losses.NLLLoss(head, validate=True)
    with pytest.raises(ValueError, match="outside the support"):
        loss_fn(p, y, mask=partial_mask)
