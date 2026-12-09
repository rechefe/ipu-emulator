"""Case data: attn_scores_frames/gen.py (one shared module, loaded by path)."""

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parent.parent / "attn_scores_frames" / "gen.py"
_SPEC = importlib.util.spec_from_file_location("attn_frames_gen", _PATH)
_GEN = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_GEN)

yv = _GEN.yv
