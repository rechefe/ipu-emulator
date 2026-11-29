"""Case data: attn_scores_tm/gen.py's generators (one family-shared module, loaded by path)."""

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parent.parent / "attn_scores_tm" / "gen.py"
_SPEC = importlib.util.spec_from_file_location("attn_tm_gen", _PATH)
_GEN = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_GEN)

scores = _GEN.scores
negative_scores = _GEN.negative_scores
pv = _GEN.pv
