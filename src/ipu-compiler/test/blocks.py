"""The small blocks of the zoo's op families the tests share (:data:`CASES`):
a CNN block (BatchNorm folded, a residual, depthwise, pooling), a transformer
MLP block, a MobileViT block (timm's ``MobileVitBlock`` in plain torch), a ViT
attention block, LLaMA's grouped-query causal attention, a whole LLaMA decoder
layer, ViT's patch embedding, a squeeze-excite, two concatenations and attention
over stacked batches (:data:`STACKED`); each with its input
shape and the kernels its plan runs. A library, not a test module: the
targets that import it do not run :mod:`test_blocks_run`'s tests."""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["CASES", "HOST", "STACKED"]


class CNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(8, 16, 3, padding=1), nn.BatchNorm2d(16)
        self.c2, self.b2 = nn.Conv2d(16, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16)
        self.dw = nn.Conv2d(16, 16, 3, padding=1, groups=16)
        self.pool, self.fc = nn.MaxPool2d(3, 2, 1), nn.Linear(16, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.relu(self.b1(self.c1(x)))
        y = torch.relu(self.b2(self.c2(y)) + y)
        y = self.pool(nn.functional.silu(self.dw(y)))
        return self.fc(y.mean((2, 3)))


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ln, self.fc1, self.fc2 = nn.LayerNorm(128), nn.Linear(128, 256), nn.Linear(256, 128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.fc2(nn.functional.gelu(self.fc1(self.ln(x)))) + x, -1)


def _conv_bn(cin: int, cout: int, k: int, act: bool = True) -> nn.Sequential:
    layers = [nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout)]
    return nn.Sequential(*layers, *([nn.SiLU()] if act else []))


class MobileViT(nn.Module):
    """timm's ``MobileVitBlock`` (2x2 patches, one transformer layer, fusion)."""

    def __init__(self, c: int = 32, d: int = 64, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.kxk, self.c1x1 = _conv_bn(c, c, 3), nn.Conv2d(c, d, 1, bias=False)
        self.n1, self.qkv, self.proj = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.n2, self.fc1, self.fc2 = nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.Linear(2 * d, d)
        self.norm, self.proj_out = nn.LayerNorm(d), _conv_bn(d, c, 1)
        self.fusion = _conv_bn(2 * c, c, 3)

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        y = nn.functional.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(b, n, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        y = self.c1x1(self.kxk(x))
        _, d, h, w = y.shape
        # unfold: [1, d, h, w] -> [4 patch positions, h*w/4 patches, d]
        y = y.reshape(d * h // 2, 2, w // 2, 2).transpose(1, 2)
        y = y.reshape(1, d, h * w // 4, 4).transpose(1, 3).reshape(4, -1, d)
        y = y + self.attention(self.n1(y))
        y = self.norm(y + self.fc2(nn.functional.silu(self.fc1(self.n2(y)))))
        # fold: the inverse
        y = y.reshape(1, 4, h * w // 4, d).transpose(1, 3).reshape(d * h // 2, w // 2, 2, 2)
        y = self.proj_out(y.transpose(1, 2).reshape(1, d, h, w))
        return self.fusion(torch.cat((shortcut, y), 1))


class Attention(nn.Module):
    """A pre-norm ViT attention block: one q|k|v Linear, 2 heads of 64."""

    def __init__(self, d: int = 128, heads: int = 2) -> None:
        super().__init__()
        self.heads = heads
        self.ln, self.qkv, self.proj = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(self.ln(x)).reshape(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        y = nn.functional.scaled_dot_product_attention(*qkv.unbind(0))
        return x + self.proj(y.transpose(1, 2).reshape(b, n, d))


class GQACausal(nn.Module):
    """LLaMA's attention: q, k, v projections, 4 query heads over 2 KV heads
    of 32, causal, an explicit scale."""

    def __init__(self, d: int = 128, heads: int = 4, kv: int = 2) -> None:
        super().__init__()
        self.heads, self.kv, self.hd = heads, kv, d // heads
        self.q, self.o = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.k, self.v = (
            nn.Linear(d, kv * self.hd, bias=False),
            nn.Linear(d, kv * self.hd, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q = self.q(x).view(b, n, self.heads, self.hd).transpose(1, 2)
        k = self.k(x).view(b, n, self.kv, self.hd).transpose(1, 2)
        v = self.v(x).view(b, n, self.kv, self.hd).transpose(1, 2)
        y = nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, scale=0.2, enable_gqa=True
        )
        return x + self.o(y.transpose(1, 2).reshape(b, n, d))


def _rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """LlamaRMSNorm's six ops."""
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class LlamaLayer(nn.Module):
    """A LLaMA decoder layer as HF writes it: RMSNorm, RoPE (a table of the
    positions), GQA causal attention, SwiGLU MLP, two residuals."""

    def __init__(self, d: int = 128, heads: int = 4, kv: int = 2, ffn: int = 256) -> None:
        super().__init__()
        self.heads, self.kv, self.hd = heads, kv, d // heads
        self.w1, self.w2 = (
            nn.Parameter(1 + 0.1 * torch.randn(d)),
            nn.Parameter(1 + 0.1 * torch.randn(d)),
        )
        self.q, self.o = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, kv * self.hd, bias=False)
        self.v = nn.Linear(d, kv * self.hd, bias=False)
        self.gate, self.up = nn.Linear(d, ffn, bias=False), nn.Linear(d, ffn, bias=False)
        self.down = nn.Linear(ffn, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        freqs = torch.arange(n, dtype=torch.float32)[:, None] * 10000.0 ** (
            -torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd
        )
        angles = torch.cat((freqs, freqs), dim=-1)
        cos, sin = angles.cos()[None, None], angles.sin()[None, None]
        h = _rms_norm(x, self.w1)
        q = self.q(h).view(b, n, self.heads, self.hd).transpose(1, 2)
        k = self.k(h).view(b, n, self.kv, self.hd).transpose(1, 2)
        v = self.v(h).view(b, n, self.kv, self.hd).transpose(1, 2)
        q, k = q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin
        y = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        x = x + self.o(y.transpose(1, 2).reshape(b, n, d))
        h = _rms_norm(x, self.w2)
        return x + self.down(nn.functional.silu(self.gate(h)) * self.up(h))


class PatchEmbed(nn.Module):
    """ViT's patch embedding: a 16x16 stride-16 convolution, the patches as tokens."""

    def __init__(self) -> None:
        super().__init__()
        self.proj, self.ln = nn.Conv2d(3, 128, 16, 16), nn.LayerNorm(128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(self.proj(x).flatten(2).transpose(1, 2))


class SqueezeExcite(nn.Module):
    """EfficientNet's MBConv tail: squeeze-excite with a sigmoid gate, then a
    projection rescaled per channel (layer scale)."""

    def __init__(self, c: int = 144, r: int = 16) -> None:
        super().__init__()
        self.dw, self.bn = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False), nn.BatchNorm2d(c)
        self.down, self.up = nn.Conv2d(c, r, 1), nn.Conv2d(r, c, 1)
        self.proj, self.gamma = nn.Conv2d(c, c, 1), nn.Parameter(torch.rand(c, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = nn.functional.silu(self.bn(self.dw(x)))
        s = self.up(nn.functional.silu(self.down(y.mean((2, 3), keepdim=True))))
        return self.proj(y * torch.sigmoid(s)) * self.gamma


class CatIn(nn.Module):
    """``x``, the model's input, read by a kernel and concatenated with
    ``fc1(x)`` (the host writes it once for each)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(128, 128), nn.Linear(128, 128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.cat([x, self.fc1(x)], 0))


class CatSame(nn.Module):
    """One value as both blocks of a concatenation."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(128, 128), nn.Linear(128, 128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        return self.fc2(torch.cat([h, h], 0))


#: Attention over stacked batches, as MobileViT's over its patches' 4 pixel
#: positions: heads of 36 and 60 (straddling a Q row's 128 lanes), one and two
#: key tiles, grouped-query and causal.
STACKED = {
    "stacked_attention_36": (lambda: Attention(144, 4), (4, 10, 144)),
    "stacked_attention_60": (lambda: Attention(240, 4), (4, 16, 240)),
    "stacked_attention_2_tiles": (lambda: Attention(72, 2), (2, 130, 72)),
    "stacked_gqa_causal": (lambda: GQACausal(144, 4, 2), (3, 9, 144)),
}


def base(kernel: str) -> str:
    """The name :data:`CASES` lists a step's kernel by: a ``_blocked`` twin runs
    the same step, and which of the two is a few cycles faster is the plan
    goldens' to pin."""
    return kernel.removesuffix("_blocked")


#: A pre-norm attention block's kernels, and grouped-query attention's.
_ATTENTION = ["layernorm_rows", "gemm_tm", "gemm_tm", "gemm_tm", "attn_scores_hd",
              "attn_softmax_tm", "attn_v_hd", "gemm_tm"]  # fmt: skip
_GQA = _ATTENTION[1:]

CASES = {
    "cnn": (CNN, (1, 8, 8, 8), ["conv2d_tm", "conv2d_tm_agg", "cm_tm_convert_bf", "dwconv2d_cm",
                                "cm_tm_convert_bf", "maxpool2d_tm_ct", "global_avgpool_tm",
                                "gemm_tm"]),
    "mlp": (MLP, (1, 6, 128), ["layernorm_rows", "gemm_tm", "gemm_tm", "softmax_rows"]),
    "mobilevit": (MobileViT, (1, 32, 16, 16), ["conv2d_cm_s1", "cm_tm_convert_bf", "conv2d_tm",
                                               "permute_rows", "layernorm_rows",
                                               "gemm_tm", "gemm_tm", "gemm_tm", "attn_scores_hd",
                                               "attn_softmax_tm", "attn_v_hd", "regroup_rows",
                                               "permute_rows", "gemm_tm", "permute_rows",
                                               "layernorm_rows", "gemm_tm", "gemm_tm",
                                               "layernorm_rows", "permute_rows", "conv2d_tm",
                                               "cm_tm_convert_bf", "concat_rows", "conv2d_cm_s1"]),
    "attention": (Attention, (1, 20, 128), _ATTENTION),
    "gqa_causal": (GQACausal, (1, 9, 128), _GQA),
    **{name: (make, shape, _GQA if "gqa" in name else _ATTENTION)
       for name, (make, shape) in STACKED.items()},
    "llama": (LlamaLayer, (1, 9, 128), ["rmsnorm_rows", "gemm_tm", "gemm_tm", "gemm_tm", "rope_tm",
                                        "rope", "attn_scores_hd", "attn_softmax_tm", "attn_v_hd",
                                        "gemm_tm", "rmsnorm_rows", "gemm_tm", "gemm_tm",
                                        "swiglu_gate", "gemm_tm"]),
    "patch_embed": (PatchEmbed, (1, 3, 32, 32), ["gemm_tm", "layernorm_rows"]),
    "squeeze_excite": (SqueezeExcite, (1, 144, 8, 8), [
        "dwconv2d_tm", "global_avgpool_tm", "conv1x1_tm_c64", "conv2d_tm", "channel_scale_rows",
        "conv2d_tm", "affine_act_rows"]),
    "cat_in": (CatIn, (4, 128), ["gemm_tm", "concat_rows", "gemm_tm"]),
    "cat_same": (CatSame, (4, 128), ["gemm_tm", "concat_rows", "gemm_tm"]),
}  # fmt: skip

#: The host ops a block leaves.
HOST: dict[str, int] = {}
