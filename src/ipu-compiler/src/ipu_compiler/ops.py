"""The IPU's own ops: ATen ops the IPU computes in more than one program,
split at the programs' boundaries (:mod:`ipu_compiler.rewrite` makes them).

Each is a torch custom op (``torch.ops.ipu.*``) with a reference
implementation, so a graph that holds them still runs on the host: a step
the registry refuses becomes a host op like any other, and a rewritten graph
can be checked against the original by running both.

Attention is ``attn_v(attn_softmax(attn_scores(q, k), scale), v)``: the
kernels' contract (attn_scores_hd -> attn_softmax_tm -> attn_v_hd), the
scale folded into the softmax's exponent and the normalisation into P.V.
Heads are ``[B, H, L, D]``; ``k`` and ``v`` may have fewer heads than ``q``
(grouped-query attention: query head ``h`` reads KV head ``h // (H / KV)``).

``cache_write`` is a cache with new keys (or values) at a run of positions:
a kernel writes them into the cache's own rows (:mod:`ipu_compiler.caches`).

``relayout`` is the identity: the same tensor, its rows stored in another order
(:mod:`ipu_compiler.relayout` inserts it).
"""

from __future__ import annotations

import torch

__all__ = [
    "MASKED",
    "attn_scores",
    "attn_softmax",
    "attn_v",
    "cache_write",
    "causal_bias",
    "relayout",
]

#: The score a masked key gets (the kernels' mask bias): its exponent underflows to 0.
MASKED = -1e30


def causal_bias(lq: int, lk: int) -> torch.Tensor:
    """``[lq, lk]``: 0 where query ``i`` may read key ``j`` (``j <= i``, as
    ``scaled_dot_product_attention(is_causal=True)``), :data:`MASKED` else."""
    allowed = torch.ones(lq, lk, dtype=torch.bool).tril()
    return torch.zeros(lq, lk, dtype=torch.float64).masked_fill(~allowed, MASKED)


def _per_query_head(kv: torch.Tensor, heads: int) -> torch.Tensor:
    return kv.repeat_interleave(heads // kv.shape[-3], dim=-3)


@torch.library.custom_op("ipu::attn_scores", mutates_args=())
def attn_scores(
    q: torch.Tensor, k: torch.Tensor, causal: bool, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """``q k^T`` per head, unscaled, plus the causal mask's bias and ``bias``
    (a mask's, every head's): ``[B, H, Lq, Lk]``."""
    s = q @ _per_query_head(k, q.shape[-3]).transpose(-1, -2)
    if causal:
        s = s + causal_bias(q.shape[-2], k.shape[-2]).to(s.dtype)
    return s if bias is None else s + bias.reshape(s.shape[-2:]).to(s.dtype)


@attn_scores.register_fake
def _(
    q: torch.Tensor, k: torch.Tensor, causal: bool, bias: torch.Tensor | None = None
) -> torch.Tensor:
    return q.new_empty((*q.shape[:-1], k.shape[-2]))


@torch.library.custom_op("ipu::attn_softmax", mutates_args=())
def attn_softmax(s: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The softmax of ``scale * s`` over the keys, unnormalised:
    ``e = exp(scale (s - max))`` and ``rv = 1 / sum(e)`` (``[B, H, Lq]``)."""
    e = torch.exp(scale * (s - s.amax(dim=-1, keepdim=True)))
    return e, 1.0 / e.sum(dim=-1)


@attn_softmax.register_fake
def _(s: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    return s.new_empty(s.shape), s.new_empty(s.shape[:-1])


@torch.library.custom_op("ipu::attn_v", mutates_args=())
def attn_v(e: torch.Tensor, rv: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """``(e @ v) * rv`` per head: ``[B, H, Lq, D]``."""
    return (e @ _per_query_head(v, e.shape[-3])) * rv.unsqueeze(-1)


@attn_v.register_fake
def _(e: torch.Tensor, rv: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return e.new_empty((*e.shape[:-1], v.shape[-1]))


@torch.library.custom_op("ipu::cache_write", mutates_args=())
def cache_write(cache: torch.Tensor, new: torch.Tensor, at: torch.Tensor, dim: int) -> torch.Tensor:
    """``cache`` with ``new`` at the places ``at`` along ``dim``."""
    return cache.index_copy(dim, at.long(), new.to(cache.dtype))


@cache_write.register_fake
def _(cache: torch.Tensor, new: torch.Tensor, at: torch.Tensor, dim: int) -> torch.Tensor:
    return cache.new_empty(cache.shape)


@torch.library.custom_op("ipu::relayout", mutates_args=())
def relayout(x: torch.Tensor) -> torch.Tensor:
    """``x``."""
    return x.clone()


@relayout.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    return x.new_empty(x.shape)
