"""The kernel families, their kernels, and the only declared cross-family use (E06-18).

    load("//kernels:families.bzl", "FAMILY_DEPS", "KERNELS")

A family is one Bazel package, //kernels/<family>, declared with
ipu_kernel_family(); each kernel is a subpackage, //kernels/<family>/<name>,
declared with ipu_kernel(). Bazel cannot glob into subpackages, so KERNELS
names them; //kernels:test_families checks it against the kernel.toml folders.
"""

#: Each family's kernels, by folder name.
KERNELS = {
    "attention": [
        "attn_scores_km_16x60",
        "attn_scores_km_256x36",
        "attn_decode_hd",
        "attn_scores_hd",
        "attn_scores_km_64x48",
        "attn_scores_tm",
        "attn_softmax_tm",
        "attn_v_16x60",
        "attn_v_256x36",
        "attn_v_64x48",
        "attn_v_bcast_36",
        "attn_v_bcast_48",
        "attn_v_bcast_60",
        "attn_v_hd",
        "attn_v_tm",
        "gqa_attn_v",
        "gqa_scores",
        "qk_scores_16x60",
        "qk_scores_256x36",
        "qk_scores_64x48",
    ],
    "conformance": ["vector_tour"],
    "convolutions": [
        "conv1d_tm",
        "conv1x1",
        "cm_tm_convert",
        "conv2d_cm_smallcout",
        "conv2d_tm",
        "conv2d_tm_c3",
        "conv2d_tm_c64",
        "conv2d_tm_c64b",
        "conv3x3_relu",
        "conv3x3_relu_cin1",
        "conv_first_layer",
        "conv_transpose1d_tm",
        "conv_universal_tpl",
        "conv_universal_wide384",
        "depthwise_conv_stride2_128",
        "depthwise_conv_stride2_16",
        "depthwise_conv_stride2_narrow",
        "depthwise_conv_tpl",
        "dwconv2d_cm",
        "dwconv2d_tm",
        "dwconv2d_tm_c64",
        "pointwise_conv_tpl",
        "pwconv2d_cm",
        "se_cm",
    ],
    "detect": ["channel_peak", "score_threshold"],
    "elementwise": ["channel_scale_rows", "gated_residual_rows", "residual_add", "residual_add_rows", "rnn_cell_tm", "rope", "rope_tm", "scale", "swiglu_gate"],
    "linear": ["fully_connected", "gather_rows", "gemm_tm", "gemv_act", "onehot_gather", "patchify_tm", "pointnet_layer"],
    "matmul": [
        "matmul_small",
        "matmul_x128_2tg_c2",
        "matmul_x128_2tg_c3",
        "matmul_x128_c2",
        "matmul_x128_c2_qkv",
        "matmul_x128_c3",
        "matmul_x128_c4",
    ],
    "mobilevit": [],
    "normalize": [
        "groupnorm_cm",
        "groupnorm_mish",
        "groupnorm_mish_tm",
        "l2_normalize_channels",
        "layernorm",
        "layernorm_rows",
        "packed_layernorm",
        "rmsnorm",
        "rmsnorm_heads_tm",
        "rmsnorm_rows",
    ],
    "pooling": [
        "global_avgpool_tm",
        "maxpool2d_nms",
        "maxpool2d_stride2",
        "maxpool2d_stride2_tail",
        "maxpool2d_tm",
        "maxpool2d_tm_ct",
        "maxpool2d_window",
        "maxpool_points",
    ],
    "projections": [
        "packed_output_linear",
        "packed_output_linear_p4",
        "proj_p4",
        "proj_p4_2tg",
        "proj_p4_2tg_silu",
    ],
    "reshape": [
        "concat",
        "depth_to_space",
        "fold_16x16x192",
        "fold_32x32x144",
        "fold_8x8x240",
        "identity",
        "packed_pack",
        "packed_unpack",
        "unfold_16x16x192",
        "unfold_32x32x144",
        "unfold_8x8x240",
    ],
    "sampling": ["sample_descriptors", "sample_descriptors_separable"],
    "softmax": [
        "softmax_columns",
        "softmax_columns_packed",
        "softmax_groups_tm",
        "softmax_rows",
        "softmax_rows_long",
        "softmax_rows_partial",
        "spatial_softmax_tm",
    ],
}

#: The families each family may use: import from (ipu_kernels.<other>) or refer
#: to the files of (kernels/<other>/...). A use not listed here fails
#: //kernels:test_families. A family adds an edge here when it needs one, for
#: example attention uses softmax's layouts.
FAMILY_DEPS = {
    "attention": ["softmax", "linear", "elementwise"],
    "convolutions": ["linear", "normalize"],
    "elementwise": ["linear", "normalize", "pooling"],
    "linear": ["pooling"],
    "normalize": ["linear"],
}
