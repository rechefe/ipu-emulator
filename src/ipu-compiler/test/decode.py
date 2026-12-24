"""Decode-step models with KV caches, random weights, plain torch: what the
compiler's KV-cache support is held to (test_decode_models.py proves them in
torch alone, test_decode.py runs them on the emulator).

A call takes ``n`` tokens ``x`` [1, n, D] and their position (an integer
tensor, [n] or, for GPT-2, []), writes their K and V at that position of
caches [1, kv heads, max_len, head dim] in place, and attends over all
``max_len`` keys, those past the position hidden by a mask of the position.
The caches are inputs (``forward(x, pos, k_cache, v_cache)``) or buffers
(``forward(x, pos)``). ``full(x)`` is the same model over a whole sequence
without a cache.

How the cache update appears in the exported graph (torch 2.11,
``torch.export.export``; ``test_decode_models.py`` asserts it):

* The exported program keeps the writes in place and its signature names no
  mutation yet. ``cache.index_copy_(2, pos, k)`` on an input is
  ``aten.index_copy_(k_cache, 2, pos, k)``; ``cache[:, :, pos] = k`` is ``k``
  flattened to [kv heads * n, head dim] (``aten.view``), then
  ``aten.index_put_(k_cache, [None, None, pos], it)``. The attention reads the
  in-place node's result.
* After ``run_decompositions`` (the compiler's ``from_program``) both are the
  functional ``aten.index_put`` (``index_copy`` too, unless preserved), and
  the signature gets a leading output ``USER_INPUT_MUTATION`` with target
  ``k_cache``.
* On a registered buffer: the same nodes on a ``BUFFER`` placeholder
  (``b_k_cache``), after decomposition an output ``BUFFER_MUTATION`` with
  target ``k_cache``, named in ``graph_signature.buffers_to_mutate``.
* The mask is ``aten.arange`` and ``aten.le.Tensor`` of it with the position
  (``unsqueeze``-d), given to ``scaled_dot_product_attention`` as a bool
  ``attn_mask``; GPT-2's is a number (``masked_fill``), -inf where hidden.
* The rotary rows are ``aten.index_select(cos, 0, pos)``; the block computes
  them from the position instead (``_to_copy``, ``mul``, ``cos``, ``sin``);
  the learned position is ``aten.embedding(weight, pos)``.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

__all__ = [
    "D", "HEADS", "HEAD_DIM", "KV_HEADS", "MODELS",
    "FourLayers", "GPT2", "LlamaAttention", "LlamaBlock", "LlamaBuffers", "TwoLayers",
    "build", "cache_rows",
]  # fmt: skip

D, HEADS, KV_HEADS = 128, 4, 2
HEAD_DIM = D // HEADS


def _rotary_tables(max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin [max_len, head dim], as LLaMA's (the halves repeated)."""
    inv_freq = 1.0 / 10000.0 ** (torch.arange(0, HEAD_DIM, 2).double() / HEAD_DIM)
    angles = torch.outer(torch.arange(max_len).double(), inv_freq)
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos().float(), angles.sin().float()


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    low, high = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-high, low), dim=-1) * sin


def _heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    return x.view(1, x.shape[1], heads, HEAD_DIM).transpose(1, 2)


def _repeat_kv(x: torch.Tensor) -> torch.Tensor:
    """[1, kv heads, L, hd] as [1, heads, L, hd], each KV head for its group."""
    _, kv_heads, length, dim = x.shape
    group = HEADS // kv_heads
    wide = x[:, :, None].expand(1, kv_heads, group, length, dim)
    return wide.reshape(1, kv_heads * group, length, dim)


def _visible(max_len: int, pos: torch.Tensor) -> torch.Tensor:
    """[1, 1, n, max_len], bool: the keys each of the ``n`` queries sees."""
    return (torch.arange(max_len) <= pos[:, None])[None, None]


def _causal(n: int) -> torch.Tensor:
    return torch.ones(n, n, dtype=torch.bool).tril()[None, None]


def _write(cache: torch.Tensor, pos: torch.Tensor, new: torch.Tensor, how: str) -> None:
    if how == "index_copy":
        cache.index_copy_(2, pos, new)
    else:
        cache[:, :, pos] = new


class _Decode(nn.Module):
    """What the tests ask of a model."""

    #: The caches, in the order ``forward`` takes them (inputs) or by buffer name.
    cache_names: tuple[str, ...] = ("k_cache", "v_cache")
    #: The caches are buffers of the module, not inputs.
    buffered = False
    #: The position is a scalar (shape []): one token a call.
    scalar_pos = False
    max_len: int
    cache_heads = KV_HEADS

    def position(self, start: int, n: int = 1) -> torch.Tensor:
        """The position input of a call of ``n`` tokens from ``start``."""
        if self.scalar_pos:
            assert n == 1
            return torch.tensor(start)
        return torch.arange(start, start + n)

    def initial_caches(self, seed: int = 1) -> list[torch.Tensor]:
        """Caches as they are before the first call, in :attr:`cache_names`
        order: random, so a key that is written or read when it should not be
        shows."""
        if self.buffered:
            return [self.get_buffer(name).detach().clone() for name in self.cache_names]
        gen = torch.Generator().manual_seed(seed)
        shape = (1, self.cache_heads, self.max_len, HEAD_DIM)
        return [torch.randn(shape, generator=gen) for _ in self.cache_names]


class _Attention(nn.Module):
    """GQA with RoPE: the projections and the rotary tables of one layer."""

    def __init__(self, max_len: int) -> None:
        super().__init__()
        self.q = nn.Linear(D, D, bias=False)
        self.k = nn.Linear(D, KV_HEADS * HEAD_DIM, bias=False)
        self.v = nn.Linear(D, KV_HEADS * HEAD_DIM, bias=False)
        self.o = nn.Linear(D, D, bias=False)
        cos, sin = _rotary_tables(max_len)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def project(self, x, cos, sin):
        q = _rotate(_heads(self.q(x), HEADS), cos, sin)
        k = _rotate(_heads(self.k(x), KV_HEADS), cos, sin)
        return q, k, _heads(self.v(x), KV_HEADS)

    def rows(self, pos):
        cos = self.cos.index_select(0, pos)[None, None]
        return cos, self.sin.index_select(0, pos)[None, None]

    def attend(self, q, k, v, mask):
        out = F.scaled_dot_product_attention(q, _repeat_kv(k), _repeat_kv(v), attn_mask=mask)
        return self.o(out.transpose(1, 2).reshape(1, q.shape[2], D))

    def step(self, x, pos, k_cache, v_cache, mask, how="index_copy"):
        q, k, v = self.project(x, *self.rows(pos))
        _write(k_cache, pos, k, how)
        _write(v_cache, pos, v, how)
        return self.attend(q, k_cache, v_cache, mask)

    def full(self, x):
        n = x.shape[1]
        q, k, v = self.project(x, *self.rows(torch.arange(n)))
        return self.attend(q, k, v, _causal(n))


class LlamaAttention(_Decode):
    """LLaMA-style attention, the caches inputs written by ``index_copy_``
    (``how="index_put"``: by indexed assignment)."""

    def __init__(self, max_len: int, how: str = "index_copy") -> None:
        super().__init__()
        self.max_len, self.how = max_len, how
        self.attn = _Attention(max_len)

    def forward(self, x, pos, k_cache, v_cache):
        return self.attn.step(x, pos, k_cache, v_cache, _visible(self.max_len, pos), self.how)

    def full(self, x):
        return self.attn.full(x)


class LlamaBuffers(_Decode):
    """The same, the caches registered buffers the module writes."""

    buffered = True

    def __init__(self, max_len: int) -> None:
        super().__init__()
        self.max_len = max_len
        self.attn = _Attention(max_len)
        gen = torch.Generator().manual_seed(1)
        for name in self.cache_names:
            shape = (1, KV_HEADS, max_len, HEAD_DIM)
            self.register_buffer(name, torch.randn(shape, generator=gen))

    def forward(self, x, pos):
        mask = _visible(self.max_len, pos)
        return self.attn.step(x, pos, self.k_cache, self.v_cache, mask)

    def full(self, x):
        return self.attn.full(x)


class GPT2(_Decode):
    """GPT-2 style: a learned position added to the token, LayerNorm, one
    projection to Q, K and V, a mask of numbers, every head its own key."""

    scalar_pos = True
    cache_heads = HEADS

    def __init__(self, max_len: int) -> None:
        super().__init__()
        self.max_len = max_len
        self.wpe = nn.Embedding(max_len, D)
        self.norm = nn.LayerNorm(D)
        self.c_attn = nn.Linear(D, 3 * D)
        self.c_proj = nn.Linear(D, D)

    def project(self, x):
        return [_heads(part, HEADS) for part in self.c_attn(self.norm(x)).split(D, dim=-1)]

    def attend(self, x, q, k, v, hidden):
        # of x's dtype: torch's attention misreads a float32 mask with float64 scores
        bias = torch.zeros(hidden.shape, dtype=x.dtype).masked_fill(hidden, float("-inf"))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[None, None])
        return x + self.c_proj(out.transpose(1, 2).reshape(1, x.shape[1], D))

    def forward(self, x, pos, k_cache, v_cache):
        at = pos.reshape(1)
        x = x + self.wpe(at)[None]
        q, k, v = self.project(x)
        k_cache.index_copy_(2, at, k)
        v_cache.index_copy_(2, at, v)
        hidden = torch.arange(self.max_len)[None] > at[:, None]
        return self.attend(x, q, k_cache, v_cache, hidden)

    def full(self, x):
        n = x.shape[1]
        x = x + self.wpe(torch.arange(n))[None]
        return self.attend(x, *self.project(x), ~torch.ones(n, n, dtype=torch.bool).tril())


class _RMSNorm(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(D))

    def forward(self, x):
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5))


class LlamaBlock(_Decode):
    """A full LLaMA block: RMSNorm, attention, RMSNorm, SwiGLU MLP, both with
    their skips; the rotary rows computed from the position."""

    def __init__(self, max_len: int) -> None:
        super().__init__()
        self.max_len = max_len
        self.attn = _Attention(max_len)
        self.norm1, self.norm2 = _RMSNorm(), _RMSNorm()
        self.gate = nn.Linear(D, 2 * D, bias=False)
        self.up = nn.Linear(D, 2 * D, bias=False)
        self.down = nn.Linear(2 * D, D, bias=False)
        self.register_buffer("inv_freq", 1.0 / 10000.0 ** (torch.arange(0, HEAD_DIM, 2) / HEAD_DIM))

    def rows(self, pos):
        angles = pos[:, None].to(self.inv_freq.dtype) * self.inv_freq
        angles = torch.cat((angles, angles), dim=-1)
        return angles.cos()[None, None], angles.sin()[None, None]

    def block(self, x, attention):
        x = x + attention(self.norm1(x))
        y = self.norm2(x)
        return x + self.down(F.silu(self.gate(y)) * self.up(y))

    def forward(self, x, pos, k_cache, v_cache):
        def attention(h):
            q, k, v = self.attn.project(h, *self.rows(pos))
            k_cache.index_copy_(2, pos, k)
            v_cache.index_copy_(2, pos, v)
            return self.attn.attend(q, k_cache, v_cache, _visible(self.max_len, pos))

        return self.block(x, attention)

    def full(self, x):
        n = x.shape[1]

        def attention(h):
            q, k, v = self.attn.project(h, *self.rows(torch.arange(n)))
            return self.attn.attend(q, k, v, _causal(n))

        return self.block(x, attention)


class TwoLayers(_Decode):
    """Two attention layers with their skips, one position and one mask."""

    cache_names = ("k0", "v0", "k1", "v1")

    def __init__(self, max_len: int) -> None:
        super().__init__()
        self.max_len = max_len
        self.a, self.b = _Attention(max_len), _Attention(max_len)

    def forward(self, x, pos, k0, v0, k1, v1):
        mask = _visible(self.max_len, pos)
        x = x + self.a.step(x, pos, k0, v0, mask)
        return x + self.b.step(x, pos, k1, v1, mask)

    def full(self, x):
        x = x + self.a.full(x)
        return x + self.b.full(x)


class FourLayers(_Decode):
    """Four attention layers with their skips, one position and one mask: at a
    long max_len its caches are more rows than the 16 banks hold."""

    cache_names = ("k0", "v0", "k1", "v1", "k2", "v2", "k3", "v3")

    def __init__(self, max_len: int) -> None:
        super().__init__()
        self.max_len = max_len
        self.layers = nn.ModuleList(_Attention(max_len) for _ in range(4))

    # Each cache is an input of its own name.
    def forward(self, x, pos, k0, v0, k1, v1, k2, v2, k3, v3):  # noqa: PLR0913
        mask = _visible(self.max_len, pos)
        caches = ((k0, v0), (k1, v1), (k2, v2), (k3, v3))
        for layer, (k_cache, v_cache) in zip(self.layers, caches, strict=True):
            x = x + layer.step(x, pos, k_cache, v_cache, mask)
        return x

    def full(self, x):
        for layer in self.layers:
            x = x + layer.full(x)
        return x


def cache_rows(model: _Decode) -> int:
    """The XMEM rows of ``model``'s caches kept channel-major (a row a head
    dimension of 128 keys): 2 * layers * KV heads * head dim * ceil(max_len / 128)."""
    return len(model.cache_names) * model.cache_heads * HEAD_DIM * -(-model.max_len // 128)


MODELS: dict[str, Callable[[int], _Decode]] = {
    "llama": LlamaAttention,
    "llama_index_put": lambda max_len: LlamaAttention(max_len, how="index_put"),
    "llama_buffers": LlamaBuffers,
    "gpt2": GPT2,
    "llama_block": LlamaBlock,
    "two_layers": TwoLayers,
    "four_layers": FourLayers,
}


def build(name: str, max_len: int) -> _Decode:
    """``MODELS[name]`` with weights of a fixed seed, in eval mode."""
    with torch.random.fork_rng():
        torch.manual_seed(0)
        return MODELS[name](max_len).eval()
