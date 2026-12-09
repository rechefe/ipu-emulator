import math

import torch
import torch.nn.functional as F

POINTS, LEVELS, D = 4, 3, 32


def reference(
    off: torch.Tensor,
    ref: torch.Tensor,
    attn: torch.Tensor,
    v: torch.Tensor,
    *,
    heads: int,
    **p: int,
) -> dict[str, torch.Tensor]:
    """Deformable DETR's ms_deform_attn_core_pytorch with RT-DETR's 4-d
    reference boxes: loc = ref[:2] + off / points * ref[2:] * 0.5, then
    grid_sample (bilinear, zeros, align_corners=False) per level, weighted
    by attn and summed over levels and points. ``v`` is value^T, level l's
    keys (y w + x) from tile tb_l."""
    q = off.shape[0]
    loc = (
        ref[:, None, None, None, :2]
        + off.view(q, heads, LEVELS, POINTS, 2) / POINTS * ref[:, None, None, None, 2:] * 0.5
    )
    grids = 2 * loc - 1
    w = attn.view(q, heads, LEVELS, POINTS)
    out = torch.zeros(q, heads, D, dtype=v.dtype)
    tb = 0
    for lvl, (h, wd) in enumerate(((p["h0"], p["w0"]), (p["h1"], p["w1"]), (p["h2"], p["w2"]))):
        val = v[:, tb * 128 : tb * 128 + h * wd].reshape(heads, D, h, wd)
        g = grids[:, :, lvl].permute(1, 0, 2, 3)
        s = F.grid_sample(val, g, mode="bilinear", padding_mode="zeros", align_corners=False)
        out += (s * w[:, :, lvl].permute(1, 0, 2)[:, None]).sum(-1).permute(2, 0, 1)
        tb += math.ceil(h * wd / 128)
    return {"out": out.reshape(q, heads * D)}
