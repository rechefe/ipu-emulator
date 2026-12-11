# 3-D, driving and keyframe manipulation

Point-cloud, multi-camera and keyframe policies.

Cycles are the pinned kernel formulas at the model's shapes, SOL is
MACs / 128, and **[M]** / **[E]** mark a config taken from memory and an
estimate no kernel pins (see [Method](../index.md#method)). The
kernels are described in the [catalogue](../kernels.md); what is still open
is on [Open items](../open-items.md).

## BEVFormer-tiny

- **BEVFormer-tiny (6 cameras 480x800, ResNet-50, BEV 50x50, 3 + 6 layers; **[M]**)**: 1,835 M (ResNet-50 x 6 cameras 81%, layer1 on `conv2d_cm_cps` / `pwconv2d_cm` -9.7 M, the 7x7 stem as `pwconv2d_cm` over host patches -8.0 M, its pool on `maxpool2d_cm_cps` -4.9 M; `deform_attn_tm` 11% with exact levels / points / point references, was 1,940 M padded; SCA 800 hit queries a camera **[E]**) cycles a run, 86.4% of SOL. Rate: 0.55 fps against 12. Fits 512 MiB: yes, about 123 MiB weights, peak about 404 MiB.

**Layer to kernel:**

- ResNet-50 x 6 cameras (81%): layer1 on `conv2d_cm_cps` / `pwconv2d_cm` (44.72 M to 43.11 M a camera), the 7x7 stem as `pwconv2d_cm` over host patches, its pool on `maxpool2d_cm_cps` (1,095,780 to 281,287 a camera for stem to layer1).
- TSA, SCA and the decoder on `deform_attn_tm` (levels 1..3, points 1..8, point references): TSA 40.2 M, decoder 7.26 M a layer (word-exact counts from `tables.py`, one query of each form measured on the emulator).

**Open items:**

- Host contract: the stem patch order (see the open items). 4 levels are blocked by the CR budget; TSA + SCA (277 M at 12 to 14% of SOL) need a data -> LR move to reach about 36 M.

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- bevformer_tiny` (tools/pai_mapping)

## PointPillars

- **PointPillars (KITTI, 12,000 pillars x 32 points (OpenPCDet's `MAX_POINTS_PER_VOXEL`; the paper's N is 100), 496x432 BEV; **[M]**)**: 289 M (2-D backbone 85%, neck deconvs on `conv_transpose2d_tm` 24.70 M; pillar feature net on `pfn_pillar` 4.0 M, 1.4%; voxelization and NMS on the host) cycles a run, 92.0 (the PFN fold drops MACs the count includes)% of SOL. Rate: 3.5 fps against 10. Fits 512 MiB: yes, 18 MiB weights, peak about 200 MiB (PFN input streamed).

**Layer to kernel:**

- Pillar feature net on `pfn_pillar` (12,000 pillars x 64: 4,008,011 against 18,051,516 on `gemm_tm` + an `ACC.MAX` word a row, 4.5x).
- 2-D backbone (85%) on `conv2d_tm` / `conv2d_tm_agg` / `conv1x1_tm_c64`; the neck deconvs on `conv_transpose2d_tm` (128->128 k2 @124x108: 6,965,085; 256->128 k4 @62x54: 13,876,225; neck 24.70 M).

**Open items:**

- Host contract: the `pfn_pillar` input layout (see the open items). Voxelization and NMS are on the host; BEV rows wider than 126 are outside the cm kernels.

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- pointpillars` (tools/pai_mapping)

## PerAct

- **PerAct (keyframe)**: 4,551 M as run; about 3.4 G with the new small-`cout` conv **[E]** cycles a run, 60.5 as run% of SOL. Rate: 0.22 inf/s, keyframe policy (no fixed rate). Fits 512 MiB: weights 159 MB; the voxel phase needs depth-slab streaming.

**Layer to kernel:**

- Voxel decoder `trans_decoder` (3x3x3, 64 to 1 at 100^3, 25% of the keyframe) on `conv2d_cm_smallcout` in depth-tap calls (14.1 M, 95.9%); the attention phase on the `_hd` pair in head groups of 2 to 4.

**PerAct** `trans_decoder` (3x3x3, 64 to 1 at 100^3, 25% of the keyframe at 1.2% utilization): 14.1 M cycles at 95.9%. The PerAct total in the [overview table](../index.md#all-models) is the run before this kernel; the re-estimate is not a new pinned run.

**Open items:**

- The overview-table total is the run before `conv2d_cm_smallcout` (about 3.4 G with it **[E]**); relu is substituted for `leaky_relu`; the 3-D global max / argmax over 1M voxels (about 1M cycles each) has no kernel.

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- peract` (tools/pai_mapping)

## RVT-2

- **RVT-2 (both stages; host renderer not counted)**: 507.4 M (9-tap softmax now pinned; gap 1.33 M to 0.24 M **[E]**, not in the total) cycles a run, 97.8% of SOL. Rate: 1.97 inf/s (keyframe). Fits 512 MiB: yes, 376 MB.

**Layer to kernel:**

- Convex upsample on `softmax_groups_tm` at `G` 9 (4096 px: 10,718); the transformer stages on `gemm_tm` and the `_hd` pair.

**Open items:**

- Point-cloud rendering (scatter and z-buffer, twice an inference, 6 MB a stage) is on the host: ISA-blocked.

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- rvt2` (tools/pai_mapping)

## 3D Diffuser Actor

- **3D Diffuser Actor (4 cameras, 100 DDPM steps; config **[M]**)**: 134.6 M (C = 192, 8 heads of 24, FFN 768 as in the official PerAct / GNFactor scripts; ResNet-50 trunk 67%) cycles a run, 89.1% of SOL. Rate: 7.4 Hz (keyframe); CALVIN uses 25 diffusion steps, not 100. Fits 512 MiB: yes, about 31 MiB (trunk 1.45 M, FPN 0.43 M and 12 attention + FFN layers 5.31 M parameters at C = 192, FP32).

**Layer to kernel:**

- ResNet-50 trunk (67%): `conv1x1_tm_c64` for the 1x1 256 -> 64 (-3.9%), `conv2d_tm` family; the attention on the `_hd` pair.

**Open items:**

- The 3-D relative rotary tables change every diffusion step and come from the host (needs `ACTIVATE` sin / cos): a host round trip a step.

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- diffuser_actor_3d` (tools/pai_mapping)
