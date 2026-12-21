"""maxpool2d_cm_cps's case data, loaded by path (``generator = "gen.py:signed"``):
an image uniform in [-1, 1] (so the -inf padding matters: a 0 pad would
win), laid out as x by pack.py's to_sub."""

import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "maxpool2d_cm_cps_gen_pack", Path(__file__).parent / "pack.py"
)
_PACK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_PACK)


def signed(plan, rng):
    p = plan.params
    img = rng.uniform(-1.0, 1.0, (p["c"], 2 * p["h"], 4 * p["w"])).astype(np.float32)
    return {"x": _PACK.to_sub(img, p)}
