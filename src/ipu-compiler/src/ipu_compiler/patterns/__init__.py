"""ATen subgraphs as kernel queries: one :class:`Pattern` a registry op.

The framework is :mod:`.core` (read its docstring first); each other module
holds one family's patterns and registers them on import, in this order (the
order breaks ties between candidates fusing as many nodes):

* :mod:`.temporal`: the time-major 1-d kernels (DP3's U-Net);
* :mod:`.linear`: the token-major Linear;
* :mod:`.norm`: LayerNorm and softmax over token rows;
* :mod:`.elementwise`: an add, a product with one factor a channel and
  SwiGLU's gate over token rows;
* :mod:`.affine`: ``act(s x + c)``, an activation on its own included;
* :mod:`.concat`: a concatenation (selection asks it itself);
* :mod:`.conv2d`: 2-d convolutions with BatchNorm folded, pooling;
* :mod:`.sampling`: bilinear resizing, a transposed 2-d convolution;
* :mod:`.attention`: the IPU's attention ops (:mod:`ipu_compiler.rewrite` makes them);
* :mod:`.rope`: rotary position embedding, token- and channel-major.

A new kernel op is a new pattern here: the planner, capture (the ops kept
whole) and the report pick it up from :data:`PATTERNS`.
"""

from __future__ import annotations

from ipu_compiler.patterns import (
    affine,
    attention,
    concat,
    conv2d,
    elementwise,
    linear,
    norm,
    rope,
    sampling,
    temporal,
)
from ipu_compiler.patterns.core import (
    ACT,
    PATTERNS,
    Binding,
    Match,
    Pattern,
    Reject,
    candidates,
    preserved,
)

__all__ = [
    "ACT", "PATTERNS", "Binding", "Match", "Pattern", "Reject", "affine", "attention", "candidates", "concat",
    "conv2d", "elementwise", "emitted", "linear", "norm", "preserved", "rope", "sampling",
    "temporal",
]  # fmt: skip


def emitted() -> frozenset[str]:
    """Every registry op the compiler queries: each pattern's (``emits``) and
    the concatenation's (:mod:`.concat`, which selection asks itself)."""
    return frozenset({o for p in PATTERNS for o in p.emits} | set(concat.OPS))
