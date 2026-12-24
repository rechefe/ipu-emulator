"""conv_transpose1d_tm_blocked's weight layout: conv_transpose1d_tm's own
(``conv_transpose1d_tm_weights``, kernels/convolutions/conv_transpose1d_tm/pack.py),
rows (parity, output tile, tap, input channel)."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "conv_transpose1d_tm_pack_blocked",
    Path(__file__).resolve().parent.parent / "conv_transpose1d_tm" / "pack.py",
)
_pack = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pack)

conv_transpose1d_tm_weights = _pack.conv_transpose1d_tm_weights
