"""What the host computes: one node on host tensors.

A leaf module: :mod:`ipu_compiler.rewrite` evaluates index ops with it, the
planner folds constants with it and the executor runs host ops with it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from ipu_compiler.capture import Node

__all__ = ["host_eval", "random"]

#: Ops the host runs as another with the same values.
_HOST_TARGET: dict[Callable[..., Any], Callable[..., Any]] = {
    torch.ops.aten.view.default: torch.ops.aten.reshape.default,
    torch.ops.aten._unsafe_view.default: torch.ops.aten.reshape.default,
}


def host_eval(node: Node, values: dict[str, torch.Tensor]) -> torch.Tensor:
    """Run ``node`` on the host, its tensor arguments from ``values``. A view
    runs as a reshape: the same values, and its input may be a permute's
    (non-contiguous) result once capture removed the ``clone`` between."""

    def bind(a: Any) -> Any:
        if isinstance(a, str) and type(a) is not str:  # a value reference
            return values[str(a)]
        if isinstance(a, list | tuple):
            return type(a)(bind(x) for x in a)
        return a

    target = _HOST_TARGET.get(node.target, node.target)
    out = target(*bind(node.args), **{k: bind(v) for k, v in node.kwargs.items()})
    return out if node.item is None else out[node.item]


def random(node: Node) -> bool:
    """Whether ``node`` draws random numbers (``randn``, ``rand``,
    ``bernoulli``): a new draw on every run, never a constant."""
    tags = getattr(node.target, "tags", ())
    return torch.Tag.nondeterministic_seeded in tags
