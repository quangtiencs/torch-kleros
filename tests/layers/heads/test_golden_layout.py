"""Pinned raw layouts (SPEC §5, §15). A change here is a breaking change: update this file first."""

import torch

import kleros


def _positions(head: kleros.layers.DistributionHead) -> dict[str, list[int]]:
    """Feed raw = [0, 1, 2, ...] through identity constraints and read back the indices."""
    raw = torch.arange(head.input_size, dtype=torch.float64)[None]
    out = {}
    for name, _, offset, size in head._layout:
        out[name] = raw[0, offset : offset + size].long().tolist()
    return out


def test_normal_family_layout() -> None:
    for cls in (
        kleros.layers.IndependentNormal,
        kleros.layers.IndependentLaplace,
        kleros.layers.IndependentLogNormal,
    ):
        head = cls(event_shape=3)
        assert list(head.param_specs()) == ["loc", "scale"]
        assert _positions(head) == {"loc": [0, 1, 2], "scale": [3, 4, 5]}
    head = kleros.layers.IndependentStudentT(event_shape=3, df=4.0)
    assert _positions(head) == {"loc": [0, 1, 2], "scale": [3, 4, 5]}


def test_loc_values_follow_the_layout() -> None:
    head = kleros.layers.IndependentNormal(event_shape=(2, 2))
    raw = torch.arange(8, dtype=torch.float64)[None]
    p = head(raw)
    assert p["loc"].tolist() == [[[0.0, 1.0], [2.0, 3.0]]]
