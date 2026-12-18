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

#: R_MASK image: slot 0 every lane, slot 1 lanes 0..63, slot 2 lanes 64..127,
#: the rest every lane (16 bytes a slot, bit i = lane i).
MASK_SLOTS = (b"\xff" * 16, b"\xff" * 8 + b"\x00" * 8, b"\x00" * 8 + b"\xff" * 8) + (
    b"\xff" * 16,
) * 5


def lane_masks(plan):
    """attn_v_tm's mask row: the eight R_MASK slots, then zeros."""
    return b"".join(MASK_SLOTS).ljust(512, b"\x00")
