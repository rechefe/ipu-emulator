"""SmolVLA's structure with random weights, plain torch: what a VLA model asks
of the compiler (test_vla_models.py proves the split in torch alone,
test_vla.py runs it on the emulator).

The structure is that of ``docs/content/kernels/physical-ai/guides/smolvla.md``
and ``tools/pai_mapping``; the sizes are :class:`Sizes`. Three parts, a plan
each:

* :class:`Vision`, a call a camera: patch embedding and position embedding,
  LayerNorm / attention / GELU-tanh layers, then the connector (pixel shuffle
  into fewer tokens, a Linear to the prefix's width).
* :class:`Prefix`, once a chunk: the image tokens, the text embeddings
  (prepared ahead) and the state token through RMSNorm / RoPE / grouped-query
  attention / SwiGLU layers. It writes what the expert reads: a self-attention
  layer's K and V into the first ``prefix`` keys of that layer's cache, and,
  for a cross-attention layer, that layer's own projections of the prefix's K
  and V (done once, not at every flow step).
* :class:`Expert`, once a flow step: layers alternate self-attention (its K and
  V appended to the cache after the prefix's, in place) and cross-attention to
  the prefix.

:class:`VLA` holds the three and :meth:`VLA.whole` is the same model in one
piece, without a cache. The caches are inputs, by the names
:data:`CACHES`, the same in the prefix and the expert: a session takes another's
caches over by name.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

__all__ = [
    "CACHES", "CAMERAS", "REAL", "SMALL", "STEPS", "VLA", "Expert", "Prefix",
    "Sizes", "Vision", "build", "time_embedding",
]  # fmt: skip

#: Flow-matching steps of one action chunk.
STEPS = 10


CAMERAS, LAYERS = 3, 2
#: K and V of each layer, the expert's and the prefix's arguments of these
#: names: layer 0 attends to itself (the expert appends its keys), layer 1 to
#: the prefix (read only).
CACHES = ("k0", "v0", "cross_k1", "cross_v1")


def is_self(layer: int) -> bool:
    return layer % 2 == 0


@dataclass(frozen=True)
class Sizes:
    """The model's sizes; the defaults are the small ones the emulator runs."""

    image: int = 64
    patch: int = 8
    shuffle: int = 2
    vision_width: int = 128
    vision_heads: int = 2
    vision_mlp: int = 512
    vision_layers: int = 2
    width: int = 192
    heads: int = 3
    kv_heads: int = 1
    head_dim: int = 64
    mlp: int = 512
    text: int = 84
    expert_width: int = 144
    expert_mlp: int = 384
    actions: int = 10
    action_dim: int = 32

    @property
    def camera_tokens(self) -> int:
        return (self.image // self.patch // self.shuffle) ** 2

    @property
    def prefix(self) -> int:
        """Prefix keys: the images', the text's and the state's."""
        return CAMERAS * self.camera_tokens + self.text + 1

    def is_self(self, layer: int) -> bool:
        return layer % 2 == 0

    def cache_shape(self, name: str) -> tuple[int, int, int, int]:
        keys = self.prefix + (0 if name.startswith("cross_") else self.actions)
        return (1, self.kv_heads, keys, self.head_dim)


SMALL = Sizes()
#: SmolVLA's prefix and expert sizes (lerobot/smolvla_base), two of the 16 layers.
REAL = Sizes(
    image=512, patch=16, shuffle=4, vision_width=768, vision_heads=12, vision_mlp=3072,
    width=960, heads=15, kv_heads=5, mlp=2560, text=48,
    expert_width=720, expert_mlp=2048, actions=50,
)  # fmt: skip


def _heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    return x.view(1, x.shape[1], heads, x.shape[2] // heads).transpose(1, 2)


def _merge(x: torch.Tensor) -> torch.Tensor:
    return x.transpose(1, 2).reshape(1, x.shape[2], x.shape[1] * x.shape[3])


def _attend(q, k, v, mask):
    """Attention of ``q`` [1, heads, n, hd] over ``k``, ``v`` [1, kv heads, L, hd],
    each KV head serving its group, ``mask`` bool [1, 1, n, L]."""
    _, kv_heads, length, dim = k.shape
    group = q.shape[1] // kv_heads

    def wide(x):
        x = x[:, :, None].expand(1, kv_heads, group, length, dim)
        return x.reshape(1, kv_heads * group, length, dim)

    return _merge(F.scaled_dot_product_attention(q, wide(k), wide(v), attn_mask=mask))


class _RMSNorm(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.weight


class _SwiGLU(nn.Module):
    def __init__(self, width: int, inner: int) -> None:
        super().__init__()
        self.gate = nn.Linear(width, inner, bias=False)
        self.up = nn.Linear(width, inner, bias=False)
        self.down = nn.Linear(inner, width, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class _Rotary(nn.Module):
    """RoPE: ``x`` [1, heads, n, hd] turned to the positions ``pos`` [n]."""

    def __init__(self, dim: int, length: int) -> None:
        super().__init__()
        rates = 10000.0 ** (-torch.arange(0, dim, 2).double() / dim)
        angles = torch.outer(torch.arange(length).double(), rates).repeat(1, 2)
        self.register_buffer("cos", angles.cos().float())
        self.register_buffer("sin", angles.sin().float())

    def forward(self, x, pos):
        low, high = x.chunk(2, dim=-1)
        turned = torch.cat((-high, low), dim=-1)
        cos = self.cos.index_select(0, pos)[None, None]
        return x * cos + turned * self.sin.index_select(0, pos)[None, None]


# --- vision ---------------------------------------------------------------------------


class _VisionLayer(nn.Module):
    def __init__(self, s: Sizes) -> None:
        super().__init__()
        w = s.vision_width
        self.heads = s.vision_heads
        self.norm1, self.norm2 = nn.LayerNorm(w), nn.LayerNorm(w)
        self.q, self.k, self.v, self.o = (nn.Linear(w, w) for _ in "qkvo")
        self.fc1, self.fc2 = nn.Linear(w, s.vision_mlp), nn.Linear(s.vision_mlp, w)

    def forward(self, x):
        h = self.norm1(x)
        q, k, v = (_heads(p(h), self.heads) for p in (self.q, self.k, self.v))
        x = x + self.o(_merge(F.scaled_dot_product_attention(q, k, v)))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x)), approximate="tanh"))


class Vision(nn.Module):
    """One camera's image [1, 3, H, W] to its tokens [1, camera tokens, width]."""

    def __init__(self, s: Sizes) -> None:
        super().__init__()
        self.sizes = s
        w, grid = s.vision_width, s.image // s.patch
        self.patches = nn.Conv2d(3, w, s.patch, s.patch)
        self.position = nn.Parameter(torch.randn(1, grid * grid, w) * 0.02)
        self.layers = nn.ModuleList(_VisionLayer(s) for _ in range(s.vision_layers))
        self.norm = nn.LayerNorm(w)
        self.connector = nn.Linear(w * s.shuffle**2, s.width, bias=False)

    def forward(self, image):
        x = self.patches(image).flatten(2).transpose(1, 2) + self.position
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        s, grid, r = self.sizes, self.sizes.image // self.sizes.patch, self.sizes.shuffle
        # pixel shuffle: each r x r block of patches is one token, r*r times as wide
        x = x.reshape(1, grid // r, r, grid // r, r, s.vision_width)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(1, s.camera_tokens, r * r * s.vision_width)
        return self.connector(x)


# --- prefix ---------------------------------------------------------------------------


class _PrefixLayer(nn.Module):
    def __init__(self, s: Sizes) -> None:
        super().__init__()
        inner, kv = s.heads * s.head_dim, s.kv_heads * s.head_dim
        self.heads, self.kv_heads = s.heads, s.kv_heads
        self.norm1, self.norm2 = _RMSNorm(s.width), _RMSNorm(s.width)
        self.q = nn.Linear(s.width, inner, bias=False)
        self.k = nn.Linear(s.width, kv, bias=False)
        self.v = nn.Linear(s.width, kv, bias=False)
        self.o = nn.Linear(inner, s.width, bias=False)
        self.ffn = _SwiGLU(s.width, s.mlp)

    def forward(self, x, rotary, pos, mask):
        """The layer's output, and the K and V it attended over."""
        h = self.norm1(x)
        q = rotary(_heads(self.q(h), self.heads), pos)
        k = rotary(_heads(self.k(h), self.kv_heads), pos)
        v = _heads(self.v(h), self.kv_heads)
        x = x + self.o(_attend(q, k, v, mask))
        return x + self.ffn(self.norm2(x)), k, v


class Prefix(nn.Module):
    """The image tokens of each camera, the text embeddings [1, text, width], the
    state [1, 1, action dim], which keys are not padding (bool [1, prefix]), each
    token's RoPE position [prefix] and the caches. Returns the last hidden states
    and writes the caches."""

    def __init__(self, s: Sizes) -> None:
        super().__init__()
        self.sizes = s
        self.state = nn.Linear(s.action_dim, s.width)
        self.layers = nn.ModuleList(_PrefixLayer(s) for _ in range(LAYERS))
        kv = s.kv_heads * s.head_dim
        # The cross-attention layers' projections of the prefix's K and V.
        self.cross_k = nn.ModuleList(nn.Linear(kv, kv, bias=False) for _ in range(LAYERS // 2))
        self.cross_v = nn.ModuleList(nn.Linear(kv, kv, bias=False) for _ in range(LAYERS // 2))
        self.rotary = _Rotary(s.head_dim, 2 * (s.prefix + s.actions))

    def mask(self, valid):
        """Every token sees the valid keys; only the state token sees itself."""
        n = self.sizes.prefix
        state = torch.arange(n) == n - 1
        return (valid[:, None, :] & (~state[None, None, :] | state[None, :, None]))[None]

    def cross(self, proj, x):
        """A cross-attention layer's own K or V of the prefix's [1, kv heads, L, hd]."""
        return _heads(proj(_merge(x)), self.sizes.kv_heads)

    def read(self, images, text, state, valid, pos):
        """The hidden states, and each layer's K and V as the expert reads them."""
        x = torch.cat((*images, text, self.state(state)), dim=1)
        mask = self.mask(valid)
        held = []
        for i, layer in enumerate(self.layers):
            x, k, v = layer(x, self.rotary, pos, mask)
            if not is_self(i):
                k, v = self.cross(self.cross_k[i // 2], k), self.cross(self.cross_v[i // 2], v)
            held += [k, v]
        return x, held

    def forward(self, img0, img1, img2, text, state, valid, pos, k0, v0, cross_k1, cross_v1):  # noqa: PLR0913
        x, held = self.read((img0, img1, img2), text, state, valid, pos)
        for cache, new in zip((k0, v0, cross_k1, cross_v1), held, strict=True):
            cache[:, :, : self.sizes.prefix] = new
        return x


# --- expert ---------------------------------------------------------------------------


class _ExpertLayer(nn.Module):
    def __init__(self, s: Sizes, *, own: bool) -> None:
        super().__init__()
        w, inner, kv = s.expert_width, s.heads * s.head_dim, s.kv_heads * s.head_dim
        self.heads, self.kv_heads, self.own = s.heads, s.kv_heads, own
        self.norm1, self.norm2 = _RMSNorm(w), _RMSNorm(w)
        self.q = nn.Linear(w, inner, bias=False)
        if own:
            self.k = nn.Linear(w, kv, bias=False)
            self.v = nn.Linear(w, kv, bias=False)
        self.o = nn.Linear(inner, w, bias=False)
        self.ffn = _SwiGLU(w, s.expert_mlp)

    def queries(self, x, rotary, pos):
        """Q, and for a self-attention layer the action tokens' own K and V."""
        h = self.norm1(x)
        q = rotary(_heads(self.q(h), self.heads), pos)
        if not self.own:
            return q, None, None
        k = rotary(_heads(self.k(h), self.kv_heads), pos)
        return q, k, _heads(self.v(h), self.kv_heads)

    def rest(self, x, q, k, v, mask):
        x = x + self.o(_attend(q, k, v, mask))
        return x + self.ffn(self.norm2(x))


class Expert(nn.Module):
    """The noisy actions [1, actions, action dim], the flow time's embedding [1,
    1, expert width], the prefix's valid keys, the action tokens' RoPE positions
    [actions] and the caches. Returns the velocity and writes the action keys into the self-attention
    layers' caches, after the prefix's."""

    def __init__(self, s: Sizes) -> None:
        super().__init__()
        self.sizes = s
        w = s.expert_width
        self.action_in = nn.Linear(s.action_dim, w)
        self.time_in = nn.Linear(2 * w, w)
        self.time_out = nn.Linear(w, w)
        self.layers = nn.ModuleList(_ExpertLayer(s, own=is_self(i)) for i in range(LAYERS))
        self.norm = _RMSNorm(w)
        self.action_out = nn.Linear(w, s.action_dim)
        self.rotary = _Rotary(s.head_dim, 2 * (s.prefix + s.actions))

    def embed(self, noisy, time):
        x = self.action_in(noisy)
        x = torch.cat((x, time.expand(1, self.sizes.actions, self.sizes.expert_width)), dim=-1)
        return self.time_out(F.silu(self.time_in(x)))

    def masks(self, valid):
        """Self: the valid prefix, then causal among the actions. Cross: the
        valid prefix."""
        n = self.sizes.actions
        prefix = valid[:, None, :].expand(1, n, self.sizes.prefix)
        causal = torch.ones(n, n, dtype=torch.bool).tril()[None]
        return torch.cat((prefix, causal), dim=-1)[None], prefix[None]

    def forward(self, noisy, time, valid, pos, k0, v0, cross_k1, cross_v1):  # noqa: PLR0913
        caches = (k0, v0, cross_k1, cross_v1)
        x = self.embed(noisy, time)
        own_mask, cross_mask = self.masks(valid)
        for i, layer in enumerate(self.layers):
            k_cache, v_cache = caches[2 * i], caches[2 * i + 1]
            q, k, v = layer.queries(x, self.rotary, pos)
            if layer.own:
                k_cache[:, :, self.sizes.prefix :] = k
                v_cache[:, :, self.sizes.prefix :] = v
            x = layer.rest(x, q, k_cache, v_cache, own_mask if layer.own else cross_mask)
        return self.action_out(self.norm(x))


# --- the whole model ------------------------------------------------------------------


def time_embedding(t: float, width: int) -> torch.Tensor:
    """[1, 1, width]: the sinusoidal embedding of flow time ``t``, prepared on
    the host ahead of the step."""
    half = width // 2
    rates = torch.exp(-math.log(10000.0) * torch.arange(half).double() / half)
    angles = 1000.0 * t * rates
    return torch.cat((angles.sin(), angles.cos()))[None, None].float()


class VLA(nn.Module):
    def __init__(self, s: Sizes) -> None:
        super().__init__()
        self.sizes = s
        self.vision, self.prefix, self.expert = Vision(s), Prefix(s), Expert(s)

    def inputs(self, seed: int = 2, padding: int = 20) -> dict[str, object]:
        """One observation and the noise, float32: ``padding`` text tokens are
        padding (the text's last ones)."""
        s = self.sizes
        gen = torch.Generator().manual_seed(seed)

        def noise(*shape):
            return torch.randn(shape, generator=gen)

        valid = torch.ones(1, s.prefix, dtype=torch.bool)
        valid[0, s.prefix - 1 - padding : s.prefix - 1] = False
        return {
            "images": [noise(1, 3, s.image, s.image) for _ in range(CAMERAS)],
            "text": noise(1, s.text, s.width),
            "state": noise(1, 1, s.action_dim),
            "valid": valid,
            "prefix_pos": (valid[0].cumsum(0) - 1).clamp(min=0),
            "action_pos": int(valid.sum()) + torch.arange(s.actions),
            "noise": noise(1, s.actions, s.action_dim),
        }

    def initial_caches(self, seed: int = 1) -> list[torch.Tensor]:
        """Random, so a key read or written when it should not be shows."""
        gen = torch.Generator().manual_seed(seed)
        s = self.sizes
        return [torch.randn(s.cache_shape(name), generator=gen) for name in CACHES]

    def whole(self, images, text, state, valid, prefix_pos, action_pos, noise):  # noqa: PLR0913
        """The action chunk in one piece: no cache, K and V concatenated."""
        s, expert = self.sizes, self.expert
        tokens = [self.vision(image) for image in images]
        _, held = self.prefix.read(tokens, text, state, valid, prefix_pos)
        own_mask, cross_mask = expert.masks(valid)
        x_t = noise
        for step in range(STEPS):
            time = time_embedding(1 - step / STEPS, s.expert_width).to(noise.dtype)
            x = expert.embed(x_t, time)
            for i, layer in enumerate(expert.layers):
                k_prefix, v_prefix = held[2 * i], held[2 * i + 1]
                q, k, v = layer.queries(x, expert.rotary, action_pos)
                if layer.own:
                    k_all = torch.cat((k_prefix, k), dim=2)
                    v_all = torch.cat((v_prefix, v), dim=2)
                    x = layer.rest(x, q, k_all, v_all, own_mask)
                else:
                    x = layer.rest(x, q, k_prefix, v_prefix, cross_mask)
            x_t = x_t - expert.action_out(expert.norm(x)) / STEPS
        return x_t


def build(sizes: Sizes = SMALL) -> VLA:
    """The model with weights of a fixed seed, in eval mode."""
    with torch.random.fork_rng():
        torch.manual_seed(0)
        return VLA(sizes).eval()
