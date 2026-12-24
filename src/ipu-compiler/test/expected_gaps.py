"""What the zoo's graph files are expected to cover: per model, the kernel
steps and every op the host runs, by (ATen op, why) (``Plan.gaps``).

``test_zoo`` holds each plan to this exactly, both ways: a new host op fails
(a regression), and so does a gap that closed (the entry must shrink with the
work: torch-mlir's ``xfail_sets.py`` discipline). Comments say why each gap is
open; a new kernel or pattern edits this file in the same change.
"""

from __future__ import annotations

from typing import NamedTuple


class Zoo(NamedTuple):
    steps: int
    host: dict[tuple[str, str], int]


EXPECTED: dict[str, Zoo] = {
    "dp3_unet": Zoo(
        # Each FiLM encoder split in its scale and bias Linears (the bias half
        # would be a table past its buffer's first row); the [step embedding |
        # observation feature] concat is concat_rows', the two up-path skip
        # concats (whole rows a step) are concat_groups'.
        steps=102,
        host={
            # The sinusoidal timestep embedding: t * freqs, then sin, cos (no
            # sin/cos on the IPU); splice_lanes joins the two.
            ("aten.mul.Tensor", "rejected"): 1,
            ("aten.sin.default", "no_pattern"): 1,
            ("aten.cos.default", "no_pattern"): 1,
        },
    ),
    # regroup_rows between the stem and the 64-channel convolutions (two pixels a row).
    "resnet18": Zoo(steps=24, host={}),
    "vit_tiny": Zoo(
        # The 16x16 stride-16 patch embedding as patches (written by the host
        # in gemm_tm's rows) and a Linear; each block's attention: the q|k|v
        # Linear split by its readers (K and V written token-major, transposed
        # by cm_tm_convert_bf: fewer cycles than gemm_tm's cm_out), then
        # attn_scores_hd -> attn_softmax_tm -> attn_v_hd, in place; the
        # class token prepended to the patch tokens by concat_rows.
        steps=161,
        host={},
    ),
    "mobilevit_s": Zoo(
        # The MobileViT block's fusion (concat of its input and the
        # transformer's, then a 3x3 conv) runs channel-major (pwconv2d_cm,
        # concat_rows, conv2d_cm_s1) or, deeper in the network where it takes
        # fewer cycles, pixel-major (splice_lanes or concat_groups). Its
        # attention (heads of 36, 48 and 60 over 4 stacked pixel positions)
        # runs in place between its Linears. Its patch unfolds and folds are
        # permute_rows steps, its changes between channel-major and pixel-major
        # convolutions cm_tm_convert's (relayout.py).
        steps=157,
        host={},
    ),
    "llama_layer": Zoo(
        # RMSNorm, the projections, RoPE (Q token-major, K channel-major),
        # GQA causal attention, o_proj + residual, RMSNorm, gate / up, SwiGLU,
        # down_proj + residual: every op a kernel's.
        steps=17,
        host={
            # The RoPE table from the position ids (the rope kernels take
            # cos / sin computed on the host): positions x inv_freq, cos, sin
            # (their attention scaling, 1.0, is no op); splice_lanes joins the angles.
            ("aten._to_copy.default", "no_pattern"): 1,
            ("aten.mul.Tensor", "rejected"): 1,
            ("aten.cos.default", "no_pattern"): 1,
            ("aten.sin.default", "no_pattern"): 1,
        },
    ),
}
