"""gemm_tm_blocked's weight and bias layouts: gemm_tm's own (``gemm_weights``,
``gemm_bias``; kernels/linear/gemm_tm/pack.py), whose row order the blocks
walk a stretch at a time."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "gemm_tm_pack_blocked", Path(__file__).resolve().parent.parent / "gemm_tm" / "pack.py"
)
_pack = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pack)

gemm_weights = _pack.gemm_weights
gemm_bias = _pack.gemm_bias
