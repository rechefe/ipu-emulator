"""Case data and R_MASK images: attn_scores_win/gen.py (one family-shared module, loaded by path)."""

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parent.parent / "attn_scores_win" / "gen.py"
_SPEC = importlib.util.spec_from_file_location("attn_win_gen", _PATH)
_GEN = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_GEN)

pv = _GEN.pv
tile_masks = _GEN.tile_masks
