import math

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
