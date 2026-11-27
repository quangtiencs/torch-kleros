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
        head.fit_target_stats_(torch.ones(4))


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
