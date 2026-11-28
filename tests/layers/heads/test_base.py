import math

import numpy as np
import pytest
import torch

import kleros


def test_paramspec_validates() -> None:
    with pytest.raises(ValueError, match="unknown constraint"):
        kleros.layers.ParamSpec((1,), "bounded")
    with pytest.raises(ValueError, match="role"):
        kleros.layers.ParamSpec((1,), "real", role="shape")
    with pytest.raises(ValueError, match="positive ints"):
        kleros.layers.ParamSpec((0,), "real")


def test_heads_without_roles_take_no_stats() -> None:
    class Logits(kleros.layers.DistributionHead):
        def param_specs(self) -> dict[str, kleros.layers.ParamSpec]:
            return {"logits": kleros.layers.ParamSpec(self.event_shape + (3,), "logits_softmax")}

    head = Logits()
    assert not hasattr(head, "target_loc")
    with pytest.raises(TypeError, match="no target_loc or target_scale"):
        Logits(target_loc=1.0)
    with pytest.raises(TypeError, match="no target stats"):
        head.estimate_target_stats_(torch.ones(4))


def test_role_shapes_must_start_with_event_shape() -> None:
    class Bad(kleros.layers.DistributionHead):
        def param_specs(self) -> dict[str, kleros.layers.ParamSpec]:
            return {"loc": kleros.layers.ParamSpec((5,), "real", role="location")}

    with pytest.raises(ValueError, match="must start with event_shape"):
        Bad(event_shape=2)


def test_event_shape_and_min_positive_validated() -> None:
    for bad in (0, (2, 0), -1, (True,)):
        with pytest.raises(ValueError, match="event_shape"):
            kleros.layers.IndependentNormal(event_shape=bad)
    with pytest.raises(ValueError, match="min_positive"):
        kleros.layers.IndependentNormal(min_positive=0.0)


class _Exponential(kleros.layers.DistributionHead):
    """A scale-only test head: one positive scale, no location (support y > 0)."""

    def param_specs(self) -> dict[str, kleros.layers.ParamSpec]:
        return {"scale": kleros.layers.ParamSpec(self.event_shape, "positive", role="scale")}

    def _log_prob(self, p, y):
        return -torch.log(p["scale"]) - y / p["scale"]


def test_scale_only_buffers_and_constructor() -> None:
    head = _Exponential(event_shape=2, target_scale=3.0)
    assert sorted(dict(head.named_buffers())) == ["target_scale"]
    assert not hasattr(head, "target_loc")
    with pytest.raises(TypeError, match="scale-only"):
        _Exponential(target_loc=1.0)


def test_scale_only_fit_uses_the_mean() -> None:
    y = torch.tensor([[0.0, 2.0], [4.0, 6.0], [float("nan"), 10.0]])
    head = _Exponential(event_shape=2).estimate_target_stats_(y)
    torch.testing.assert_close(head.target_scale, torch.tensor([2.0, 6.0]))
    with pytest.raises(ValueError, match="mean of y"):
        _Exponential(event_shape=2).estimate_target_stats_(torch.zeros(3, 2))


def test_scale_only_forward_init_and_nll_offset() -> None:
    unit, head = _Exponential(event_shape=2), _Exponential(event_shape=2, target_scale=5.0)
    raw = torch.randn(4, 2, dtype=torch.float64)
    torch.testing.assert_close(head(raw)["scale"], 5.0 * unit(raw)["scale"])
    y = torch.rand(4, 2, dtype=torch.float64) * 10
    expected = unit.nll(unit(raw), y / 5.0) + 2 * math.log(5.0)
    torch.testing.assert_close(head.nll(head(raw), y), expected)
    proj = torch.nn.Linear(3, head.input_size)
    head.init_bias_(proj, zero_weight=True, scale=7.0)
    torch.testing.assert_close(
        head(proj(torch.randn(2, 3)))["scale"].detach(), torch.full((2, 2), 7.0)
    )


def test_robust_target_stats_match_numpy_quantiles() -> None:
    torch.manual_seed(0)
    y = torch.distributions.StudentT(1.0).sample((1001, 2))  # Cauchy: extreme values
    y[0, 0] = float("nan")
    mask = torch.ones(1001, 2, dtype=torch.bool)
    mask[1:5, 1] = False
    head = kleros.layers.IndependentNormal(event_shape=2)
    head.estimate_target_stats_(y, mask=mask, robust=True)
    for j in range(2):
        v = y[:, j][mask[:, j] & ~torch.isnan(y[:, j])].double().numpy()
        q25, q50, q75 = np.quantile(v, [0.25, 0.5, 0.75])
        assert head.target_loc[j].item() == pytest.approx(q50, rel=1e-6)
        assert head.target_scale[j].item() == pytest.approx((q75 - q25) / 1.3489795, rel=1e-6)
    # Transformed heads take the statistics of log y; scale-only heads refuse.
    y_pos = torch.exp(torch.randn(500, generator=torch.Generator().manual_seed(1)) * 2 + 3)
    log_head = kleros.layers.IndependentLogNormal().estimate_target_stats_(y_pos, robust=True)
    assert log_head.target_loc.item() == pytest.approx(float(np.median(np.log(y_pos.numpy()))))
    with pytest.raises(TypeError, match="robust=True applies to heads with a location role"):
        kleros.layers.IndependentGamma().estimate_target_stats_(y_pos, robust=True)
    with pytest.raises(ValueError, match="zero spread.*robust=False"):
        kleros.layers.IndependentNormal().estimate_target_stats_(
            torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0, 2.0]), robust=True
        )
