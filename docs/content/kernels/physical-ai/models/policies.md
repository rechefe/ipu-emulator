# Robot policies

Diffusion, transformer, state-space and recurrent policies, and the ResNet / EfficientNet encoders they use.

Cycles are the pinned kernel formulas at the model's shapes, SOL is
MACs / 128, and **[M]** / **[E]** mark a config taken from memory and an
estimate no kernel pins (see [Method](../index.md#method)). The
kernels are described in the [catalogue](../kernels.md); what is still open
is on [Open items](../open-items.md).

## DP3

- **DP3**: 71.3 M cycles a run, 98.9% of SOL. Rate: 14 inf/s. Fits 512 MiB: not costed.

DP3 runs at batch 1 (two observation frames in the encoder) with `T` = 4 to 16
steps in the UNet and 512 to 2048 channels.

**One run is** one inference: the point encoder once and 10 UNet denoising steps. SOL is 70.5 M (the MACs that touch data); our cycles are **98.9%** of it.

The SOL counts the real taps: a convolution's padding taps touch no data and the
time-major kernels skip them (no wasted MULT), and a transposed convolution's edge taps
fall outside its output. Counted over the zero-padded input, as a framework's nominal MAC
count does (92.1 M SOL), DP3 would read 129%, which is not a utilization.

### Cost table

| Part | MACs | SOL cycles | Our cycles | SOL / ours |
|---|---|---|---|---|
| Timestep MLP | 131 K | 1,024 | 1,065 | 96.2% |
| UNet Conv1d | 864.7 M | 6,755,088 | 6,820,813 | 99.0% |
| UNet GroupNorm, Mish, FiLM | 0 | 0 | 10,725 | - |
| FiLM cond encoders (Mish + Linear) | 11.0 M | 86,016 | 87,104 | 98.8% |
| UNet ConvTranspose1d | 22.5 M | 176,128 | 178,000 | 98.9% |
| **One UNet step** | 898.3 M | 7,018,256 | 7,097,707 | 98.9% |
| Obs encoder (once) | 42.2 M | 329,560 | 351,617 | 93.7% |
| **Inference (10 steps + encoder)** | 9,025.6 M | 70,512,120 | 71,328,687 | 98.9% |

(A step is the 10-step row over 10; `bazel run //tools/pai_mapping:pai_mapping_bin -- dp3` prints the
layers.)

The GroupNorm + Mish (+ FiLM) cost is 10,725 cycles a step, 0.15 percent of
the step. The only shapes it takes from an estimate are `(512, 8)` and
`(1024, 4)` (channels, T), which had no measured point and use the nearest
measured one.

Not counted: the DP3 residual adds and the skip concatenations (host or
`residual_add`, small next to the convolutions), and the sinusoidal step
embedding.

### Layer-to-kernel map

**Point encoder (`PointNetEncoderXYZ`).**

| Layer | Kernel | Note |
|---|---|---|
| per point Linear 3 to 64, LayerNorm, ReLU | `pointnet_layer` | channel-major, points in the lanes |
| per point 64 to 128, 128 to 256 (the same) | `pointnet_layer` | its `y` is the next layer's `x`, resident |
| `torch.max` over each frame's points | `maxpool_points` | channel-major in, features-in-lanes out |
| `state_mlp` 24 to 64, ReLU, 64 to 64 | `gemv_act` (batch 2, `act_out` relu / none) | |
| `final_projection` Linear 256 to 64 | `gemv_act` (batch 2) | its `y` feeds `layernorm_rows` in place |
| `final_projection` LayerNorm(64) | `layernorm_rows` (batch 2, features 64) | features in the lanes, two-pass variance; 28 cycles |

**Diffusion-step encoder and conditioning.**

| Layer | Kernel | Note |
|---|---|---|
| sinusoidal step embedding | host | |
| Linear 128 to 512, Mish | `gemv_act`, `act_out` mish | |
| Linear 512 to 128 | `gemv_act`, no activation | |
| every FiLM cond encoder, `Mish(cond[384])` then Linear 384 to `2C` | `gemv_act`, `act_in` mish | all 12 concatenated into one call, see [`gemv_act`](../kernels.md#gemv_act) |

**Temporal UNet (`ConditionalResidualBlock1D`, Down / Upsample, final conv).**

| Layer | Kernel | Note |
|---|---|---|
| `Conv1dBlock` Conv1d (k5, pad 2) | `conv1d_tm` | time-major |
| GroupNorm(8), Mish, FiLM `scale * m + bias` | `groupnorm_mish_tm` | `film = true`; `scale`, `bias` are the cond encoder's output rows |
| residual 1x1 conv | `conv1d_tm`, `k = 1` | |
| residual add | `residual_add` (rows) | |
| `Downsample1d` Conv1d(k3, stride 2, pad 1) | `conv1d_tm`, `k = 3 stride = 2 pad = 1` | `T` 16 to 8 to 4 |
| `Upsample1d` ConvTranspose1d(k4, stride 2, pad 1) | `conv_transpose1d_tm` | `T` doubles |
| final conv 512 to action dim (26), k1 | `conv1d_tm`, `k = 1` | |

### Open items

- No layout kernel converts the point encoder's channel-major output to the UNet's time-major input; the crossing is on the host.
- Kernel limits (time-major kernels are LOAD-bound with no weight reuse, small input widths, GroupNorm variance precision) are in [Open items](../open-items.md#kernel-limits).

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- dp3` (tools/pai_mapping)

Guide: [how DP3 maps onto the kernels](../guides/dp3.md), layer by layer, with the formulas and how to add a model.

## Diffusion Policy

- **Diffusion Policy (robomimic, 2 cameras)**: 716.6 M (100 DDPM); 77.8 M (10 DDIM) cycles a run, 98.8; 98.0% of SOL. Rate: 1.40; 12.9 inf/s. Fits 512 MiB: no, weights streamed.

**Layer to kernel:**

- ResNet-18 / GroupNorm encoder: `conv2d_tm_c3` stem, `maxpool2d_tm` (P64), `conv2d_tm_c64` / `conv2d_tm_c64b` layer1 (19 x 19 / 21 x 21), `groupnorm_mish_tm` `w64`, `gated_residual_rows` `act` = relu for the block exit, `spatial_softmax_tm`.
- ConditionalUnet1D [512, 1024, 2048]: `conv1d_tm`, `groupnorm_mish_tm` with FiLM, `conv_transpose1d_tm`, `gemv_act`; the ResBlock exit add on `gated_residual_rows`, gate 1 (1,428 cycles a step for the 12 blocks; `conv1d_tm` has no residual seed).
- Scheduler update: `scale` 82 + `gated_residual_rows` 36 = 118 cycles for DDIM, +36 for DDPM's noise term.

| Model | Stage | Cycles | % of SOL |
|---|---|--:|--:|
| Diffusion Policy (robomimic, 2 cameras, crop 76) | ResNet-18/GN encoder per image | 1.70M | 90.0 |
| | ConditionalUnet1D [512, 1024, 2048], per step (incl. 12 ResBlock residual adds, DDPM update) | 7.10M | 98.8 |
| | **total, 100 DDPM steps: 1.40 inferences/s** | **716.6M** | **98.8** |
| | total, 10 DDIM steps: 12.9 inferences/s | 77.8M | 98.0 |
| Diffusion Policy (Push-T, 1 camera, crop 84) | 100 steps: 1.41 inferences/s; 10 steps: 13.4 inferences/s | 710.5M; 74.8M | 98.8; 98.3 |

Diffusion Policy's time is the UNet (99%).
Policy's is the UNet (99%). The ResNet-18 stem pool, layer1 GroupNorm and
the block-exit add + ReLU, the spatial softmax and pi0's Euler update
(`gated_residual_rows`, gate = dt, 104 cycles a step) all run on kernels now.
Diffusion Policy's ResBlock exit add (`gated_residual_rows`, gate 1: 1,428
cycles a step for the 12 blocks; `conv1d_tm` has no residual seed) and
scheduler update (`scale` 82 + `gated_residual_rows` 36 = 118 cycles for DDIM,
+36 for DDPM's noise term) are costed too. Ops without a kernel: pi0.5's
adaRMS scale/shift/gate split (assumed free tile addressing) and the host work
listed under [Host-side work](../open-items.md#host-side-work) (im2col, embeddings, masks, time embedding, scheduler coefficients).

**Open items:**

- Ops without a kernel: the host work (im2col, embeddings, masks, time embedding, scheduler coefficients).

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- diffusion_policy` (tools/pai_mapping)

## ACT

- **ACT (4 cameras 480x640, chunk 100)**: 585.0 M (was 619.1 M; the 7x7 stem on `conv2d_tm_c3`, layers 3 and 4 on `conv2d_tm_agg`) cycles a run, 95.3% of SOL. Rate: 1.71 inf/s, 171 actions/s. Fits 512 MiB: not costed.

**Layer to kernel:**

- ResNet-18 on 4 cameras at 480x640: `conv2d_tm_c3`, `conv2d_tm_c64b` (layer1 4.78 M to 3.96 M, -17.1%), `conv2d_tm`; the transformer on `gemm_tm` and the `_hd` pair.

**Open items:**

- ACT ships 180 MB of im2col a step from the host; the 3x3 64-channel conv is 19% of the model (`MULT.RC.VE2` proposal).

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- act` (tools/pai_mapping)

## BAKU

- **BAKU (2 cameras 128^2; **[M]**)**: 9.88 M (ResNet-18 encoders 88%) cycles a run, 92.6% of SOL. Rate: 101 Hz against 20 Hz. Fits 512 MiB: yes, about 115 MiB.

**Layer to kernel:**

- ResNet-18 encoders (88% of the model) on the `conv2d_tm` family; the transformer on `gemm_tm`.

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- baku` (tools/pai_mapping)

## MDT

- **MDT**: 41.6 M (was 42.9 M) cycles a run, 93.6% of SOL. Rate: 24.0 inf/s = 240 actions/s against 10 to 30 Hz **[M]**. Fits 512 MiB: yes, 310 MB.

**Layer to kernel:**

- ResNet encoders on `conv2d_tm` / `conv2d_tm_c64b` (the 21x21 gripper-camera size came after these totals); the diffusion transformer on `gemm_tm` and the `_hd` pair.

**Open items:**

- The 3x3 64-channel conv is 10% of the model (`MULT.RC.VE2` proposal); the diffusion scheduler update is on the host.

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- mdt` (tools/pai_mapping)

## VQ-BeT

- **VQ-BeT (one 84 px ResNet-18, GPT d512 x 8 x 17 tokens; config **[M]**)**: 5.63 M cycles a run, 93.7% of SOL. Rate: 177 inf/s against about 10 Hz **[M]**. Fits 512 MiB: yes, 45 MiB.

**Layer to kernel:**

- One 84 px ResNet-18 and a GPT (d512 x 8 x 17 tokens: 5 observation steps x (rgb, state, action) + 2 future action tokens; LeRobot's default `n_action_pred_token` is 3) on `conv2d_tm` and `gemm_tm` with the `_hd` attention pair.

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- vqbet` (tools/pai_mapping)

## Mamba Policy

- **Mamba Policy (parameter count 36.9 M against the paper's 47.9 M, unresolved)**: 5.15 M (was 5.49 M; selective scan 0.5%, `selective_scan_tm`) cycles a run, 89.0% of SOL. Rate: 194 inf/s, about 777 actions/s against about 10 Hz **[M]**. Fits 512 MiB: yes, 141 to 183 MiB.

**Layer to kernel:**

- `selective_scan_tm` (0.5% of the model): UNet step 2,666 cycles (estimate was 3,952); T4 di 256: 512 at 85% MULT; decode with carry, di 1024: 586 (90%). The dt bias and `y * silu(z)` stay in the surrounding `gemm_tm` calls.
- The conv1d and linears on `conv1d_tm` and `gemm_tm`.

**Open items:**

- The parameter count (36.9 M against the paper's 47.9 M) is unresolved.

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- mamba_policy` (tools/pai_mapping)

## NoMaD

- **NoMaD (deploy: 8 samples, 1 goal)**: 8.62 M (was 10.82 M) **[E]** cycles a run, 69.9% of SOL. Rate: 116 inf/s against 4 Hz **[E]**. Fits 512 MiB: yes, under 110 MiB.

**Layer to kernel:**

- Vision encoder on the cm kernels: `pwconv2d_cm`, `dwconv2d_cm`, `groupnorm_cm`, `cm_tm_convert` / `cm_tm_convert_bf` (a layout search picks cm or tm per op and charges every conversion).
- 1-D UNet: `conv1d_tm_c64` takes 0.53 M off the 80 sample-steps (64 -> 64 k5 T8 2,266 to 1,336; a UNet step 51,867 to 45,189).

**Open items:**

- The 8.62 M total sums two mapping scripts (cm re-map 9.16 M minus the UNet saving), so it is an estimate **[E]**.

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- nomad` (tools/pai_mapping)

## RT-1

- **RT-1 (6 images; cached)**: 137.2 M; 29.7 M (was 180.9 M; 37.0 M) cycles a run, 73.3; 77.4% of SOL. Rate: 7.3 / 33.7 steps/s against 3 Hz **[M]**. Fits 512 MiB: yes, 163 MiB.

**Layer to kernel:**

- EfficientNet-B3: `conv2d_tm`, `dwconv2d_tm` / `dwconv2d_tm_c64` on tm; cm path (`pwconv2d_cm`, `dwconv2d_cm`, `se_cm`, `cm_tm_convert_bf`, `cm_decimate`) for the large maps.
- Action bins: `onehot_gather` (11 x 256: 75 cycles).
- Squeeze-excite: `se_cm` and `channel_scale_rows`.

- **RT-1 and NoMaD on the cm kernels** (`pwconv2d_cm`, `dwconv2d_cm`,
  `groupnorm_cm`, `se_cm`, `cm_tm_convert`; a layout search picks cm or tm per
  op and charges every conversion; formulas only, no end-to-end run). RT-1: one
  image 28.78 M to 21.51 M (-25%) with `cm_tm_convert_bf` and `cm_decimate`
  (24.57 M before them); conversions 0.33 M an image (1.5%, was 2.16 M). The
  stride-2 blocks at 150 and 75 now stay cm (`dwconv2d_cm` + `cm_decimate`);
  at 38 and below `dwconv2d_tm` stride 2 is still cheaper, and cm stops where
  the expanded channels pass 255 (the `pwconv2d_cm` / `se_cm` limit). NoMaD
  deploy 10.82 M to 8.62 M (-20%): the cm path with both new kernels gives
  9.16 M, and `conv1d_tm_c64` takes 0.53 M off the 80 UNet sample-steps
  (the two re-maps are separate scripts, summed **[E]**).

**Open items:**

- Stride 2 inside `dwconv2d_cm` needs an accumulating `ACC.STRIDE` (see ISA proposals); the cm path stops where the expanded channels pass 255.

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- rt1` (tools/pai_mapping)

## Gato

- **Gato-79M (config from memory **[M]**), steady step**: 33.6 M (was 41.1 M; prefill 570 M, was 697 M) cycles a run, 94.4 (prefill 97.1)% of SOL. Rate: 30 Hz against 10 to 20 Hz **[M]**. Fits 512 MiB: steady 455 MB yes; prefill only in 4 query chunks.

**Layer to kernel:**

- ResNet patch block: `conv2d_tm_c64b`, `groupnorm_mish_tm` `act` GELU; `layernorm_rows` `act` GELU.
- Attention: `head_dim` 32 on the `_hd` pair (-32% against padding to 48) and `attn_decode_hd` for the steady step (1.14x at `lk` 300); `gather_rows` embeddings.

**Open items:**

- Prefill runs in 4 query chunks to fit XMEM.

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- gato` (tools/pai_mapping)

## Locomotion policies

- **Locomotion, batch 1**: transformer 20.4 us; MLP 1.6 to 2.3 us; GRU-256 2.8 us cycles a run, 64.5; about 96; 96.5% of SOL. Rate: about 1000x the 50 Hz need. Fits 512 MiB: yes.

**Layer to kernel:**

- Transformer: `attn_decode_hd` (1.31x over the three-call sum at `lk` 16, 4 x 48); MLPs and the GRU-256 on `gemm_tm` (`act_out` ELU / tanh) and `rnn_cell_tm`.

**Open items:**

- The K / V ring buffer is not readable by attention: the `cm_row` append is 2 cycles an output, 31% of the step.

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- locomotion` (tools/pai_mapping)
