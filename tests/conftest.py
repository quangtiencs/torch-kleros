import logging
import sys
from pathlib import Path

# Make tests/layers/heads/cases.py importable as "cases".
sys.path.insert(0, str(Path(__file__).parent / "layers" / "heads"))

# The dynamo ONNX exporter logs one warning per optional torchvision op.
logging.getLogger("torch.onnx._internal.exporter._registration").setLevel(logging.ERROR)
