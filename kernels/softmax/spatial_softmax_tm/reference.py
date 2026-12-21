"""spatial_softmax_tm's golden: robomimic's SpatialSoftmax, float64.

``softmax(x / temperature)`` over the pixels of each channel (``x`` is
``[H * W, C]``, pixel-major), then the expected keypoint ``(E[x], E[y])``
under the host's grid ``pos``; ``1 / temperature = l2e / log2(e)``.
"""

from __future__ import annotations

import math

import torch


def reference(
    x: torch.Tensor, pos: torch.Tensor, *, l2e: float, **_params: object
) -> dict[str, torch.Tensor]:
    s = torch.softmax(x * (l2e / math.log2(math.e)), dim=0)
    return {"y": pos @ s}
