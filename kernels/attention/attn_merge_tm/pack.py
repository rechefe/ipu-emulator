"""attn_merge_tm's inputs from the per-chunk results: ``stack`` puts C
chunk tensors of one layout (attn_v's O, attn_softmax_tm's maxv / rv rows)
one after another, chunk c at rows c n .. c n + n - 1, the layout of
``oc`` / ``mc`` / ``rc`` (the chunk calls' output regions placed
back to back in XMEM)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def stack(chunks: Sequence[Any]) -> np.ndarray:
    """[n, w] x C -> [C n, w], float32."""
    return np.concatenate([np.asarray(x, np.float32) for x in chunks], axis=0)
