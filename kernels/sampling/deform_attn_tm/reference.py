import math

import torch
import torch.nn.functional as F

D = 32


def reference(
    off: torch.Tensor,
    ref: torch.Tensor,
    attn: torch.Tensor,
    v: torch.Tensor,
    *,
    heads: int,
    padding_mode: str = "zeros",
    **p: int,
) -> dict[str, torch.Tensor]:
    """Deformable DETR's ms_deform_attn_core_pytorch. Boxes (ref_groups 0,
    RT-DETR): loc = ref[:2] + off / points * ref[2:] * 0.5. Points (ref_groups
    g, Deformable DETR / BEVFormer): loc = ref[l g + p % g] + off / (W_l,
    H_l). Then grid_sample (bilinear, zeros, align_corners=False) per level,
    weighted by attn and summed over levels and points. ``v`` is value^T,
    level l's keys (y w + x) from tile tb_l. ``padding_mode`` is grid_sample's
    (the kernel's is "zeros"; a test compares against "border")."""
    levels, points, ref_groups = p.get("levels", 3), p.get("points", 4), p.get("ref_groups", 0)
    q = off.shape[0]
    shapes = [(p["h0"], p["w0"]), (p["h1"], p["w1"]), (p["h2"], p["w2"])][:levels]
    off = off.view(q, heads, levels, points, 2)
    if ref_groups == 0:
        loc = ref[:, None, None, None, :2] + off / points * ref[:, None, None, None, 2:] * 0.5
    else:
        norm = torch.tensor([[w, h] for h, w in shapes], dtype=off.dtype)
        r = ref.view(q, levels, ref_groups, 2)
        idx = torch.arange(points) % ref_groups
        loc = r[:, None, :, idx, :] + off / norm[None, None, :, None, :]
    grids = 2 * loc - 1
    w = attn.view(q, heads, levels, points)
    out = torch.zeros(q, heads, D, dtype=v.dtype)
    tb = 0
    for lvl, (h, wd) in enumerate(shapes):
        val = v[:, tb * 128 : tb * 128 + h * wd].reshape(heads, D, h, wd)
        g = grids[:, :, lvl].permute(1, 0, 2, 3)
        s = F.grid_sample(val, g, mode="bilinear", padding_mode=padding_mode, align_corners=False)
        out += (s * w[:, :, lvl].permute(1, 0, 2)[:, None]).sum(-1).permute(2, 0, 1)
        tb += math.ceil(h * wd / 128)
    return {"out": out.reshape(q, heads * D)}
