"""Blocks of robot policies and world models the tests share: :data:`CASES`
(each fully on kernels) and :data:`HOST` (ops near them that no kernel does);
each makes a module and its inputs. A library, not a test module."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["CASES", "HOST"]


class Fn(nn.Module):
    """``f(self, *x)`` with the given submodules and buffers."""

    def __init__(self, f: Callable[..., Any], **held: Any) -> None:
        super().__init__()
        self.f = f
        for name, value in held.items():
            if isinstance(value, nn.Module):
                setattr(self, name, value)
            else:
                self.register_buffer(name, value)

    def forward(self, *x: torch.Tensor) -> Any:
        return self.f(self, *x)


def _heads(x: torch.Tensor, h: int) -> torch.Tensor:
    b, n, d = x.shape
    return x.view(b, n, h, d // h).transpose(1, 2)


def _merge(x: torch.Tensor) -> torch.Tensor:
    b, h, n, d = x.shape
    return x.transpose(1, 2).reshape(b, n, h * d)


class Attention(nn.Module):
    """Multi-head attention; ``norm`` (a head's width -> a module) on q and k."""

    def __init__(self, d: int = 128, heads: int = 4, norm: Any = nn.Identity) -> None:
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in "qkvo")
        self.nq, self.nk = norm(d // heads), norm(d // heads)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        q, k, v = (_heads(p(x), self.h) for p in (self.q, self.k, self.v))
        return self.o(
            _merge(F.scaled_dot_product_attention(self.nq(q), self.nk(k), v, attn_mask=mask))
        )


class RMSNorm(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.randn(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w


class DiT(nn.Module):
    """A diffusion transformer's block: adaLN-Zero from the condition ``c``."""

    def __init__(self, d: int = 128) -> None:
        super().__init__()
        self.n1, self.n2 = (nn.LayerNorm(d, elementwise_affine=False) for _ in range(2))
        self.a, self.m = Attention(d), nn.Linear(d, 6 * d)
        self.f = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU("tanh"), nn.Linear(2 * d, d))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        s1, c1, g1, s2, c2, g2 = self.m(F.silu(c))[:, None].chunk(6, -1)
        x = x + g1 * self.a(self.n1(x) * (1 + c1) + s1)
        return x + g2 * self.f(self.n2(x) * (1 + c2) + s2)


class LSTM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.r = nn.LSTMCell(64, 128)

    def forward(self, x: torch.Tensor, h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.r(x, (h, c))[0]


class Patches(nn.Module):
    """A ViT's patch and position embedding, of two cameras."""

    def __init__(self, d: int = 128) -> None:
        super().__init__()
        self.p, self.pos = nn.Conv2d(3, d, 16, 16), nn.Parameter(torch.randn(1, 16, d))
        self.n, self.l = nn.LayerNorm(d), nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.l(self.n(self.p(x).flatten(2).transpose(1, 2) + self.pos))


def _spatial_softmax(s: Any, x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    return (F.softmax(x.view(b * c, h * w), -1) @ s.grid).view(b, 2 * c)


def _geglu(s: Any, x: torch.Tensor) -> torch.Tensor:
    u, g = s.i(x).chunk(2, -1)
    return s.o(u * F.gelu(g))


def _gaussian(s: Any, x: torch.Tensor) -> torch.Tensor:
    mean, log_std = s.l(x).chunk(2, -1)
    return torch.tanh(mean + torch.exp(log_std.clamp(-5, 2)) * 0.1)


def _prefix(n: int, seen: int) -> torch.Tensor:
    """A prefix-LM mask: all read the prefix, the rest causally."""
    mask = torch.ones(n, n, dtype=torch.bool).tril()
    mask[:, :seen] = True
    return mask


class Eager(nn.Module):
    """Attention written out, ``bias`` (one a head, or given with the call) on its scores."""

    def __init__(self, bias: torch.Tensor | None = None, d: int = 128, heads: int = 4) -> None:
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in "qkvo")
        self.register_buffer("bias", bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        q, k, v = (_heads(p(x), self.h) for p in (self.q, self.k, self.v))
        scores = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
        scores = scores + (self.bias if mask is None else mask)
        return self.o(_merge(torch.softmax(scores, -1) @ v))


class Rotary(Attention):
    """Causal attention, q and k rotated by position."""

    def __init__(self, d: int = 128, heads: int = 4, n: int = 12) -> None:
        super().__init__(d, heads)
        rates = 1e4 ** (-torch.arange(0, d // heads, 2) / (d // heads))
        angles = (torch.arange(n)[:, None] * rates).repeat(1, 2)
        self.register_buffer("cos", angles.cos())
        self.register_buffer("sin", angles.sin())

    def turned(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, -1)
        return x * self.cos + torch.cat([-b, a], -1) * self.sin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = (_heads(p(x), self.h) for p in (self.q, self.k, self.v))
        q, k = self.turned(q), self.turned(k)
        return self.o(_merge(F.scaled_dot_product_attention(q, k, v, is_causal=True)))


class LayerNorm2d(nn.Module):
    """A map's LayerNorm over its channels (ConvNeXt, SAM's neck)."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.w, self.b = nn.Parameter(torch.randn(d)), nn.Parameter(torch.randn(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = x.mean(1, keepdim=True)
        x = (x - m) / torch.sqrt((x - m).pow(2).mean(1, keepdim=True) + 1e-6)
        return self.w[:, None, None] * x + self.b[:, None, None]


def _shuffle(s: Any, x: torch.Tensor) -> torch.Tensor:
    """ShuffleNet's unit: half the channels convolved, then the halves interleaved."""
    b, c, h, w = x.shape
    kept, moved = s.i(x).chunk(2, 1)
    joined = torch.cat([kept, F.relu(s.c(moved))], 1)
    return s.o(joined.view(b, 2, c // 2, h, w).transpose(1, 2).reshape(b, c, h, w).chunk(2, 1)[1])


def _windows(s: Any, x: torch.Tensor) -> torch.Tensor:
    """Swin's shifted windows: attention in the 4 x 4 windows of a rolled 8 x 8 map."""
    b, n, d = x.shape
    x = torch.roll(x.view(b, 8, 8, d), (-2, -2), (1, 2)).view(b, 2, 4, 2, 4, d)
    x = s.a(x.permute(0, 1, 3, 2, 4, 5).reshape(4 * b, 16, d)).view(b, 2, 2, 4, 4, d)
    x = x.permute(0, 1, 3, 2, 4, 5).reshape(b, 8, 8, d)
    return torch.roll(x, (2, 2), (1, 2)).reshape(b, n, d)


def _mlp(*layers: nn.Module) -> nn.Sequential:
    return nn.Sequential(*layers)


R = torch.randn
L = nn.Linear

CASES: dict[str, Callable[[], tuple[nn.Module, tuple[torch.Tensor, ...]]]] = {
    "DiT": lambda: (DiT(), (R(1, 16, 128), R(1, 128))),
    "DiT, a batch": lambda: (DiT(), (R(2, 16, 128), R(2, 128))),
    "prefix-LM mask": lambda: (
        Fn(lambda s, x: s.a(x, s.m), a=Attention(), m=_prefix(12, 5)), (R(1, 12, 128),)),
    "a query that reads nothing": lambda: (
        Fn(lambda s, x: s.a(x, s.m), a=Attention(), m=_prefix(12, 5) & (torch.arange(12) != 3)[:, None]),
        (R(1, 12, 128),)),
    "float mask at run time": lambda: (Attention(), (R(1, 12, 128), R(1, 1, 12, 12))),
    "LayerNorm a head": lambda: (Attention(norm=nn.LayerNorm), (R(1, 12, 128),)),
    "RMSNorm a head": lambda: (Attention(norm=RMSNorm), (R(1, 12, 128),)),
    "GRU": lambda: (nn.GRUCell(64, 128), (R(1, 64), R(1, 128))),
    "LSTM": lambda: (LSTM(), (R(1, 64), R(1, 128), R(1, 128))),
    "two cameras' patches": lambda: (Patches(), (R(2, 3, 64, 64),)),
    "two cameras' feature maps": lambda: (nn.Conv2d(3, 32, 3, padding=1), (R(2, 3, 16, 16),)),
    "spatial softmax": lambda: (Fn(_spatial_softmax, grid=R(64, 2)), (R(1, 32, 8, 8),)),
    "GEGLU": lambda: (Fn(_geglu, i=L(128, 512), o=L(256, 128)), (R(1, 12, 128),)),
    "QuickGELU": lambda: (Fn(lambda s, x: x * torch.sigmoid(1.702 * x)), (R(1, 12, 128),)),
    "MLP, ELU, tanh": lambda: (
        _mlp(L(48, 256), nn.ELU(), L(256, 12), nn.Tanh()), (R(1, 48),)),
    "MLP, leaky ReLU": lambda: (_mlp(L(48, 256), nn.LeakyReLU(), L(256, 12)), (R(1, 48),)),
    "MLP, hard swish": lambda: (
        _mlp(L(48, 256), nn.Hardswish(), L(256, 12), nn.Hardsigmoid()), (R(1, 48),)),
    "MLP, BatchNorm": lambda: (
        _mlp(L(48, 128), nn.BatchNorm1d(128), nn.ReLU(), L(128, 12)), (R(1, 48),)),
    "features and state": lambda: (
        Fn(lambda s, a, b, c: s.o(F.mish(s.l(torch.cat([a, b, c], -1)))), l=L(103, 128), o=L(128, 7)),
        (R(1, 64), R(1, 9), R(1, 30))),
    "mean token": lambda: (Fn(lambda s, x: s.l(x.mean(1)), l=L(128, 32)), (R(1, 12, 128),)),
    "largest token": lambda: (Fn(lambda s, x: s.l(x.max(1)[0]), l=L(128, 32)), (R(1, 12, 128),)),
    "normalize": lambda: (Fn(lambda s, x: F.normalize(x, dim=-1)), (R(1, 12, 128),)),
    "normalize, its norm spelled out": lambda: (
        Fn(lambda s, x: x / x.pow(2).sum(-1, keepdim=True).pow(0.5).clamp(min=1e-12)),
        (R(1, 12, 128),),
    ),
    "normalize, a root of its squares": lambda: (
        Fn(lambda s, x: x / x.pow(2).sum(-1, keepdim=True).sqrt().clamp(min=1e-12)),
        (R(1, 12, 128),),
    ),
    "bilinear": lambda: (
        _mlp(nn.Conv2d(32, 32, 1), nn.Upsample(scale_factor=2, mode="bilinear")), (R(1, 32, 8, 8),)),
    "nearest": lambda: (
        _mlp(nn.Conv2d(32, 32, 1), nn.Upsample(scale_factor=2), nn.Conv2d(32, 16, 3, padding=1)),
        (R(1, 32, 8, 8),)),
    "transposed convolution": lambda: (
        _mlp(nn.ConvTranspose2d(64, 32, 2, 2), nn.BatchNorm2d(32), nn.ReLU()), (R(1, 64, 8, 8),)),
    "average pooling": lambda: (nn.AvgPool2d(2), (R(1, 32, 8, 8),)),
    "clamped action": lambda: (Fn(lambda s, x: s.l(x).clamp(-1, 1), l=L(128, 14)), (R(1, 16, 128),)),
    "unnormalized action": lambda: (
        Fn(lambda s, x: (x + 1) / 2 * (s.hi - s.lo) + s.lo, hi=R(14), lo=R(14)), (R(1, 16, 14),)),
    "DDIM step": lambda: (
        Fn(lambda s, x, e: ((x - 0.6 * e) / 0.8).clamp(-1, 1) * 0.9 + 0.3 * e),
        (R(1, 16, 14), R(1, 16, 14))),
    "Gaussian head": lambda: (Fn(_gaussian, l=L(128, 28)), (R(1, 128),)),
    "a bias a head": lambda: (Eager(R(4, 12, 12)), (R(1, 12, 128),)),
    "a bias at run time": lambda: (Eager(), (R(1, 12, 128), R(1, 1, 12, 12))),
    "a bias a head at run time": lambda: (Eager(), (R(1, 12, 128), R(1, 4, 12, 12))),
    "shifted windows": lambda: (Fn(_windows, a=Attention()), (R(1, 64, 128),)),
    "a map's LayerNorm": lambda: (
        _mlp(nn.Conv2d(32, 32, 1), LayerNorm2d(32), nn.Conv2d(32, 32, 1)), (R(1, 32, 8, 8),)),
    "rotary attention, a batch": lambda: (Rotary(), (R(2, 12, 128),)),
    "narrow skip connection": lambda: (
        Fn(lambda s, x: s.o(torch.cat([s.a(x), s.b(x)], 1)),
           a=nn.Conv2d(32, 48, 1), b=nn.Conv2d(32, 40, 1), o=nn.Conv2d(88, 32, 3, padding=1)),
        (R(1, 32, 8, 8),)),
    "narrow features joined": lambda: (
        Fn(lambda s, x, y: torch.cat([F.relu(x), F.relu(y)], -1)), (R(1, 12, 48), R(1, 12, 100))),
    "three scales joined": lambda: (
        Fn(lambda s, a, b, c: s.l(torch.cat([a, b, c], 1)), l=L(128, 64)),
        (R(1, 5, 128), R(1, 7, 128), R(1, 3, 128))),
    "features from the middle": lambda: (
        Fn(lambda s, x: F.relu(s.n(x)[..., 48:90]), n=nn.LayerNorm(128)), (R(1, 12, 128),)),
    "channel shuffle": lambda: (
        Fn(_shuffle, i=nn.Conv2d(48, 48, 1), c=nn.Conv2d(24, 24, 1), o=nn.Conv2d(24, 24, 1)),
        (R(1, 48, 8, 8),)),
    "grouped convolution": lambda: (nn.Conv2d(64, 64, 3, padding=1, groups=4), (R(1, 64, 8, 8),)),
    "dilated convolution": lambda: (
        nn.Conv2d(32, 32, 3, padding=2, dilation=2), (R(1, 32, 8, 8),)),
    "convolution of 200 channels": lambda: (nn.Conv2d(200, 64, 3, padding=1), (R(1, 200, 6, 6),)),
    "unequal padding": lambda: (
        Fn(lambda s, x: s.c(F.pad(x, (0, 1, 0, 1))), c=nn.Conv2d(16, 32, 3, 2)), (R(1, 16, 8, 8),)),
    "valid padding by name": lambda: (
        nn.Conv2d(3, 128, 16, 16, padding="valid"), (R(1, 3, 32, 32),)),
}  # fmt: skip

HOST: dict[str, Callable[[], tuple[nn.Module, tuple[torch.Tensor, ...]]]] = {
    "clamp by a tensor": lambda: (Fn(lambda s, x, y: torch.clamp(x, min=y)), (R(2, 8), R(2, 8))),
    "clamp far out": lambda: (Fn(lambda s, x: x.clamp(-1e8, 0.5)), (R(2, 8),)),
    "clamp of nothing": lambda: (Fn(lambda s, x: x.clamp(1, -1)), (R(2, 8),)),
    "nearest by a fraction": lambda: (nn.Upsample(size=(12, 12)), (R(1, 4, 8, 8),)),
    "bilinear, other scales": lambda: (
        Fn(lambda s, x: F.interpolate(x, scale_factor=1.3, mode="bilinear")), (R(1, 4, 8, 8),)),
    "bilinear, smaller": lambda: (
        Fn(lambda s, x: F.interpolate(x, size=(4, 4), mode="bilinear")), (R(1, 4, 8, 8),)),
    "padding not counted": lambda: (
        nn.AvgPool2d(3, 1, 1, count_include_pad=False), (R(1, 4, 8, 8),)),
    "normalize, a large eps": lambda: (Fn(lambda s, x: F.normalize(x, eps=10.0)), (R(2, 8),)),
    "the largest token's index": lambda: (
        Fn(lambda s, x: x.max(1)[0] + x.max(1)[1]), (R(1, 12, 8),)),
    "a mask of each batch's own": lambda: (
        Attention(), (R(2, 4, 128), torch.ones(2, 1, 4, 4).tril().bool())),
}  # fmt: skip
