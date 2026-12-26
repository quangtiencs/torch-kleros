import logging
import os
import sys
from pathlib import Path

import pytest
import torch

# Make the package tests/layers/heads/cases importable as "cases".
sys.path.insert(0, str(Path(__file__).parent / "layers" / "heads"))

# The dynamo ONNX exporter logs one warning per optional torchvision op.
logging.getLogger("torch.onnx._internal.exporter._registration").setLevel(logging.ERROR)

# Under pytest-xdist ("-n auto") every worker is one process on one core: torch's own
# thread pool would make the workers compete for the same cores.
if "PYTEST_XDIST_WORKER" in os.environ:
    torch.set_num_threads(1)

# Cheap tests run first, so that "-x" stops on a logic error within seconds instead of
# after the export round-trips; the order within a tier is the collection order.
_TIERS = ("pt2", "onnx", "aoti")


def _tier(item: pytest.Item) -> int:
    return max((i + 1 for i, m in enumerate(_TIERS) if item.get_closest_marker(m)), default=0)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Order the tests by cost: unmarked, then .pt2, ONNX and AOTInductor round-trips."""
    items.sort(key=_tier)
