"""The registry's kernels the compiler does not reach, and why.

``test_kernels`` runs selection over the zoo's graph files and the test
blocks; every routed kernel either appears there as a claim's variant or is
listed here, never both. A kernel a change makes reachable leaves this file in
the same change (shrink-only, like ``expected_gaps.py``); a new kernel the
compiler cannot reach comes in with its reason.
"""

from __future__ import annotations

#: Each group's reason, then its kernels.
GROUPS: dict[str, tuple[str, ...]] = {
    # Reachable through a pattern, at sizes no corpus graph has.
    "reachable, not in the corpus": (
        "conv1d_tm_c64", "softmax_columns", "softmax_columns_packed", "softmax_rows_long",
    ),
    # Superseded: an op the compiler covers, in an older layout or under
    # tensor names no pattern binds (issue #362: are they still needed?).
    "superseded (#362)": (
        "conv1x1", "conv3x3_relu", "conv3x3_relu_cin1", "conv_first_layer",
        "conv_universal", "conv_universal_bias", "conv_universal_bn_activation",
        "conv_universal_wide384", "pointwise_conv_unified", "pointwise_conv_unified_bias",
        "pointwise_conv_unified_bn_activation",
        "depthwise_conv_universal", "depthwise_conv_universal_bias",
        "depthwise_conv_universal_bn_activation", "depthwise_conv_universal_relu",
        "depthwise_conv_stride2_128", "depthwise_conv_stride2_16", "depthwise_conv_stride2_narrow",
        "attn_scores_tm", "attn_v_tm", "groupnorm_mish",
        "residual_add", "residual_add_16x240", "residual_add_256x144", "residual_add_64x192",
        "matmul_128x128", "matmul_128x64x128", "matmul_128x64x64", "matmul_64x64x64",
        "matmul_144x144_x128", "matmul_144x288_x128", "matmul_192x192_x128",
        "matmul_192x384_x128", "matmul_240x240_x128", "matmul_240x480_x128",
        "matmul_288x144_x128", "matmul_384x192_x128", "matmul_432x144_x128",
        "matmul_480x240_x128", "matmul_576x192_x128", "matmul_720x240_x128",
    ),
    # MobileViT's hand-ported fixed shapes (#362); the compiler runs MobileViT
    # through the generic kernels. proj_*_p4 hold an NX8 variant.
    "mobilevit fixed shapes (#362)": (
        "attn_scores_km_16x60", "attn_scores_km_256x36", "attn_scores_km_64x48",
        "attn_v_16x60", "attn_v_256x36", "attn_v_64x48",
        "attn_v_bcast_36", "attn_v_bcast_48", "attn_v_bcast_60",
        "qk_scores_16x60", "qk_scores_256x36", "qk_scores_64x48",
        "fold_16x16x192", "fold_32x32x144", "fold_8x8x240",
        "unfold_16x16x192", "unfold_32x32x144", "unfold_8x8x240",
        "layernorm_128x16", "layernorm_16x240", "layernorm_256x144", "layernorm_64x192",
        "packed_layernorm_192x64", "packed_layernorm_240x16",
        "packed_output_linear_192", "packed_output_linear_240",
        "packed_output_linear_silu_192", "packed_output_linear_silu_240",
        "packed_pack_192x64", "packed_pack_240x16", "packed_unpack_192x64",
        "packed_unpack_240x16", "packed_residual_add_192x64", "packed_residual_add_240x16",
        "proj_ffn1_144_p4", "proj_ffn1_192_p4", "proj_ffn1_240_p4",
        "proj_ffn2_144_p4", "proj_ffn2_192_p4", "proj_ffn2_240_p4",
        "proj_outproj_144_p4", "proj_outproj_192_p4", "proj_outproj_240_p4",
        "proj_qkv_144_p4", "proj_qkv_192_p4", "proj_qkv_240_p4",
        "concat_16x16x128x128", "concat_32x32x96x96", "concat_8x8x160x160",
    ),
    # Channel-major kernels no pattern offers yet: a padded output plane
    # (smallcout), no 2-d GroupNorm / SE / cm max-pool pattern, and the
    # converters into a stride-2 grid or its phases (relayout.py's are routed).
    "channel-major, not adapted": (
        "conv2d_cm_smallcout", "groupnorm_cm", "se_cm", "maxpool2d_cm_cps",
        "cm_decimate", "cm_phase_split",
        "rmsnorm", "gqa_scores", "gqa_attn_v",
    ),
    # Wanted soon: the KV cache (P5), weight tables (P4), DP3's point encoder,
    # the ResNet stem, and patterns still to write.
    "planned": (
        "attn_decode_hd", "gather_rows", "pointnet_layer",
        "conv2d_tm_c3", "maxpool2d_tm", "patchify_tm", "attn_merge_tm",
    ),
    # Ops of model families with no graph in the zoo yet.
    "no model yet": (
        "attn_scores_dot", "attn_v_dot", "attn_scores_frames", "attn_v_frames",
        "attn_scores_win", "attn_v_win", "deform_attn_tm",
        "sample_descriptors", "sample_descriptors_separable", "channel_peak",
        "score_threshold", "pfn_pillar", "selective_scan_tm",
        "rnn_cell_tm", "softmax_groups_tm", "spatial_softmax_tm", "onehot_gather",
        "rmsnorm_heads_tm", "l2_normalize_channels", "depth_to_space",
        "maxpool2d_nms7", "maxpool2d_nms9", "maxpool2d_stride2", "maxpool2d_stride2_tail",
        "maxpool2d_window",
    ),
    # Infrastructure: conformance, NX8 and Cache Unit references (the crm
    # family), not a model's op.
    "infrastructure": (
        "identity", "scale", "fully_connected", "vector_tour",
        "handoff", "scratchpad", "crm_stream_matmul", "crm_repeat_fits",
        "crm_repeat_spills", "crm_strided_pages", "crm_stream_2x", "crm_repeat_2x",
    ),
}  # fmt: skip

#: Each kernel the compiler does not reach, with its group's reason.
UNREACHED: dict[str, str] = {k: why for why, kernels in GROUPS.items() for k in kernels}
