"""conv1d_tm_blocked's weight layout: conv1d_tm's own (``conv1d_tm_weights``,
kernels/convolutions/conv1d_tm/pack.py), rows (output tile, tap, input channel)."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "conv1d_tm_pack_blocked", Path(__file__).resolve().parent.parent / "conv1d_tm" / "pack.py"
)
_pack = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pack)

conv1d_tm_weights = _pack.conv1d_tm_weights
