# Perception

Perception models used by robot stacks: depth, segmentation and detection.

Cycles are the pinned kernel formulas at the model's shapes, SOL is
MACs / 128, and **[M]** / **[E]** mark a config taken from memory and an
estimate no kernel pins (see [Method](../index.md#method)). The
kernels are described in the [catalogue](../kernels.md); what is still open
is on [Open items](../open-items.md).

## Depth Anything V2-S

- **Depth Anything V2-S (518 px; 266 px)**: 478.2 M (was 482.0 M before `conv2d_tm_agg` on layer_rn; `layer2_rn` / `layer3_rn` on `conv2d_cm_s1`); 98.2 M cycles a run, 94.0; 93.9% of SOL. Rate: 2.1 / 10.2 fps (perception, 10 to 30 Hz). Fits 512 MiB: yes, about 95 MiB weights + up to 300 MiB activations.

**Layer to kernel:**

- ViT-S encoder on `gemm_tm` and the `_hd` pair; DPT head: `conv2d_tm_agg` for layer2/3/4_rn (3x3 -> 64: 9.01 M to 5.36 M); `resize_bilinear_tm` upsamples (1.21 M, estimate was 1.92 M); cout < 128 transposed convs stay on `gemm_tm` + regroup.

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- depth_anything_v2` (tools/pai_mapping)

## SAM 2 (Hiera-T video tracking)

- **SAM 2 Hiera-T video tracking (1024^2, 7 memory frames; **[M]**)**: 2,959 M (memory attention 57%, key-chunked + `attn_merge_tm`: +0.17 M; cross-attention V folded into out_proj (1 head, kv_in_dim 64, rows of P sum to 1: `(W_o W_v)(P m) + W_o b_v + b_o`), P.V at head_dim 64 on the memory bank's channel-major copy: -748.6 M, `test_attn_key_chunks_chain.py`; windowed attention on `attn_scores_win` / `attn_v_win`: -24.0 M, pooled-query blocks -16.8 M, block counts **[M]**; one plain block beside each pooled block in stages 2 and 4, and the memory encoder's channel-major V^T copy, +9.8 M; mask downsampler on cm, -1.1 M) cycles a run, 93.5% of SOL. Rate: 0.34 fps against 10 to 30. Fits 512 MiB: yes, 149 MiB weights, peak about 444 MiB untiled (memory bank also kept channel-major, 1 MiB a frame).

**Layer to kernel:**

- Hiera windowed attention on `attn_scores_win` / `attn_v_win` (stages 1 / 2 / 4: 1.24x / 1.68x / 1.06x a block, -24.0 M a frame; pooled-query blocks b1 / b3 1.18x / 1.58x, -16.8 M a frame); stage 3 and b10 (196 keys) stay on `attn_scores_hd`.
- Memory attention: 4096 queries x 28,736 keys in 4 chunks, `attn_scores_hd` -> `attn_softmax_tm` -> `attn_v_hd` per chunk plus `attn_merge_tm` (21,895 cycles for a 2048-query block); the cross-attention V is folded into out_proj.
- Memory encoder / bank: `gemm_tm`, with the bank also kept channel-major.

**Open items:**

- Host contract: a channel-major copy of the memory bank (see the open items).
- Not done: a cross-K cache over frames (-25 M, 0.7%) and a self-attention V fold (-8.5 M, needs a transpose).

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- sam2` (tools/pai_mapping)

## YOLOv8n

- **YOLOv8n (640^2; **[M]**)**: 38.6 M (was 54.1 M; SiLU in `conv2d_tm_c3` / `conv2d_tm_c64b`, `conv2d_cm_s2` for the three stride-2 convs, `conv2d_tm_agg` for the Detect convs with cin 128 / 256, `conv2d_cm_s1` for the 80x80 Detect convs and cls @40; the backbone stem to C2f 64 chained on cm planes with no converts between) cycles a run, 87.4% of SOL. Rate: 25.9 fps against 30. Fits 512 MiB: yes, 12 MiB.

**Layer to kernel:**

- Stem and stride-2 convs 3 -> 16 -> 32 -> 64: `conv2d_cm_s2` + `cm_phase_split` (504,224 / 998,830 / 1,001,805 cycles), SiLU in `conv2d_tm_c3` / `conv2d_tm_c64b`.
- Detect head: `conv2d_tm_agg` for cin 128 / 256 (-2.31 M), `conv2d_cm_s1` + `pwconv2d_cm` for cls @80 and cls @40, box @80 (94.5% MAC use on the cls @80 64 -> 80 3x3); box @40 / @20 and cls @20 stay on `conv2d_tm_agg`.

**Open items:**

- Concat, nearest upsample and the 5x5 stride-1 maxpool are not built: the cm `reshape` and `maxpool2d_window` kernels cover them (about 1.7% of the model, estimates **[E]**).

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- yolov8n` (tools/pai_mapping)

## RT-DETR-R18

- **RT-DETR-R18 (640^2; **[M]**)**: 363.4 M (was 377.3 M before `deform_attn_tm`; value_proj into V^T assumed **[E]**; backbone and CCFM convs routed to `conv2d_tm_agg` and the cm kernels, -1.6 M) cycles a run, 90.0% of SOL. Rate: 2.8 fps against 30. Fits 512 MiB: yes, about 76 MiB.

**Layer to kernel:**

- Decoder sampling on `deform_attn_tm` (7.68 M a layer: 300 queries, one measured at 25,616); value_proj into V^T via `gemm_tm` `cm_out` is assumed **[E]**; the ResNet-18 backbone on the `conv2d_tm` family.

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- rtdetr_r18` (tools/pai_mapping)
