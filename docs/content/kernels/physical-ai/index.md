# Physical-AI kernels

The kernels written for robot-policy and embodied-AI models, and what each of
about 30 models costs on them. They cover the pieces those models need around
the GEMMs and that no earlier family covered: Llama-style transformers (SmolVLA,
OpenVLA, pi0), diffusion and recurrent policies, world models, perception and
3-D / driving models.

- [Kernel catalogue](kernels.md): one row a kernel, by family, then the design notes.
- [Model pages](#model-pages): per model, the run, the total, the layer-to-kernel mapping and its open items.
- [Open items](open-items.md): kernel gaps, host-side contracts, ISA proposals and the decisions taken.
- Guides: [DP3 on the kernels](guides/dp3.md), one model as a list of kernel calls.
- Guides: [SmolVLA on the kernels](guides/smolvla.md), one VLA as a list of kernel calls.

## Method

Speed of light (SOL) here is the model's multiply-accumulates divided by 128,
the MACs one MULT word does a cycle. Utilization ("% of SOL") is SOL over the
cycles of our mapping, the cycles being each kernel's pinned cycle formula
evaluated at the model's shapes: not an end-to-end emulator run, and the host
work (im2col, embeddings, masks, the scheduler's coefficients) is not counted.
One inference is at 1 GHz, FP32. The default test tier runs small cases; the
full shapes sit in the nightly tier and each kernel's `[benchmark]`. The
per-layer derivations are the `tools/pai_mapping` package
(`bazel run //tools/pai_mapping:pai_mapping_bin -- <id>`). Every model below is there (`--list` prints the ids and
variants), `tools/pai_mapping/test_totals.py` pins each figure and `tools/pai_mapping/test_docs_totals.py` holds the docs to it.

**[M]** marks a config or control rate taken from memory and not verified;
**[E]** an estimate no kernel pins.

DP3's SOL counts the real taps only (a convolution's padding taps touch no data and the
time-major kernels skip them); counted over the zero-padded input it would read 129%, which
is not a utilization. `test_docs_totals.py` holds every figure on these pages to the package's
totals, and no model exceeds 100% of its SOL.

## All models

One inference (an action chunk, a clip, a frame or a plan, as the model page says). "Rate" is the achieved rate against the model's real control
rate where the mapping notes give one. The full cells, with what changed in each
mapping, are on the model pages.

| Model | Cycles per inference | % of SOL | Rate (1 GHz) against the real control rate | Fits 512 MiB | Page |
|---|--:|--:|---|---|---|
| SmolVLA (action chunk of 50) | 3,299 M | 98.2 | 0.30 chunks/s, about 15 actions/s | no, weights streamed | [SmolVLA](models/vla.md#smolvla) |
| pi0 | 17,316 M | 98.8 | 0.058 inf/s, 2.9 actions/s | no, weights streamed | [pi0, pi0.5 and pi0-FAST](models/vla.md#pi0-pi05-and-pi0-fast) |
| pi0.5 | 19,847 M | 98.9 | 0.05 inf/s, 2.5 actions/s | no, weights streamed | [pi0, pi0.5 and pi0-FAST](models/vla.md#pi0-pi05-and-pi0-fast) |
| OpenVLA-7B | 16,613 M (OFT 1 image 19,145 M, 2 images 34,346 M) | 98.6 (OFT 98.9, 98.9) | 0.060 inf/s = 0.42 actions/s; OFT 2.9 / 1.6 actions/s | no, 27 GB of weights | [OpenVLA, OFT, MiniVLA and SpatialVLA](models/vla.md#openvla-oft-minivla-and-spatialvla) |
| GR00T N1.5 (1 camera) | 2,241 M | 98.6 | 0.45 inf/s, 7.1 actions/s | not costed (3B parameters, streamed) | [GR00T N1.5](models/vla.md#gr00t-n15) |
| ACT (4 cameras 480x640, chunk 100) | 585.0 M (was 619.1 M) | 95.3 | 1.71 inf/s, 171 actions/s | not costed | [ACT](models/policies.md#act) |
| Diffusion Policy (robomimic, 2 cameras) | 716.6 M (100 DDPM); 77.8 M (10 DDIM) | 98.8; 98.0 | 1.40; 12.9 inf/s | no, weights streamed | [Diffusion Policy](models/policies.md#diffusion-policy) |
| DP3 | 71.3 M | 98.9 | 14 inf/s | not costed | [DP3](models/policies.md#dp3) |
| Octo-Base (B / cached C) | 518.1 M / 272.5 M | 97.2 | 7.7 / 14.7 actions/s against about 5 Hz **[M]** | yes, 496 of 537 MB; T5-base runs on the host | [Octo-Base](models/vla.md#octo-base) |
| RT-1 (6 images; cached) | 137.2 M; 29.7 M (was 180.9 M; 37.0 M) | 73.3; 77.4 | 7.3 / 33.7 steps/s against 3 Hz **[M]** | yes, 163 MiB | [RT-1](models/policies.md#rt-1) |
| TD-MPC2 5M / 19M / 48M (one MPPI step) | 192.7 M / 632.4 M / 1,505.9 M | 96.8 / 97.9 / 98.4 | 5.2 / 1.6 / 0.66 Hz against 50 Hz (DMControl): 9.6x / 32x / 76x short | yes, 35 / 96 / 226 MiB | [TD-MPC2](models/world-models.md#td-mpc2) |
| HPT-Large (2 cameras, config inferred **[M]**) | 42.9 M (was 44.7 M) | 92.3 | 23.3 inf/s, about 186 actions/s | yes, 276 MB | [HPT](models/vla.md#hpt) |
| DreamerV3-L, acting | 5.57 M **[E]** | 94.7 | 180 steps/s | yes, 371 MiB (imagination in chunks; 10.2 G cycles a batch, 95.4%) | [DreamerV3](models/world-models.md#dreamerv3) |
| Gato-79M (config from memory **[M]**), steady step | 33.6 M (was 41.1 M; prefill 570 M, was 697 M) | 94.4 (prefill 97.1) | 30 Hz against 10 to 20 Hz **[M]** | steady 455 MB yes; prefill only in 4 query chunks | [Gato](models/policies.md#gato) |
| PerAct (keyframe) | 4,551 M as run; about 3.4 G with the new small-`cout` conv **[E]** | 60.5 as run | 0.22 inf/s, keyframe policy (no fixed rate) | weights 159 MB; the voxel phase needs depth-slab streaming | [PerAct](models/3d-driving.md#peract) |
| DINO-WM | encode 51.2 M; predictor 189 M a sample-step before key-tile skipping; default CEM plan 5.93 T | 93.5 encode; plan 93.3 | plan 1.65 h at 1 GHz | weights 160 MiB; CEM in groups of 5 samples (362 MiB) | [DINO-WM](models/world-models.md#dino-wm) |
| MDT | 41.6 M (was 42.9 M) | 93.6 | 24.0 inf/s = 240 actions/s against 10 to 30 Hz **[M]** | yes, 310 MB | [MDT](models/policies.md#mdt) |
| Mamba Policy (parameter count 36.9 M against the paper's 47.9 M, unresolved) | 5.15 M (was 5.49 M; selective scan 0.5%, `selective_scan_tm`) | 89.0 | 194 inf/s, about 777 actions/s against about 10 Hz **[M]** | yes, 141 to 183 MiB | [Mamba Policy](models/policies.md#mamba-policy) |
| RVT-2 (both stages; host renderer not counted) | 507.4 M (9-tap softmax now pinned; gap 1.33 M to 0.24 M **[E]**, not in the total) | 97.8 | 1.97 inf/s (keyframe) | yes, 376 MB | [RVT-2](models/3d-driving.md#rvt-2) |
| NoMaD (deploy: 8 samples, 1 goal) | 8.62 M (was 10.82 M) **[E]** | 69.9 | 116 inf/s against 4 Hz **[E]** | yes, under 110 MiB | [NoMaD](models/policies.md#nomad) |
| Locomotion, batch 1 | transformer 20.4 us; MLP 1.6 to 2.3 us; GRU-256 2.8 us | 64.5; about 96; 96.5 | about 1000x the 50 Hz need | yes | [Locomotion policies](models/policies.md#locomotion-policies) |
| VQ-BeT (one 84 px ResNet-18, GPT d512 x 8 x 17 tokens; config **[M]**) | 5.63 M | 93.7 | 177 inf/s against about 10 Hz **[M]** | yes, 45 MiB | [VQ-BeT](models/policies.md#vq-bet) |
| RDT-1B (3 cameras x 2 frames, SigLIP so400m, 28-layer DiT, 5 steps) | 15,592 M | 98.1 | 0.064 inf/s, 4.1 actions/s against about 6 Hz | no: 6.1 GiB of weights | [RDT-1B](models/vla.md#rdt-1b) |
| Depth Anything V2-S (518 px; 266 px) | 478.2 M | 94.0; 93.9 | 2.1 / 10.2 fps (perception, 10 to 30 Hz) | yes, about 95 MiB weights + up to 300 MiB activations | [Depth Anything V2-S](models/perception.md#depth-anything-v2-s) |
| 3D Diffuser Actor (4 cameras, 100 DDPM steps; C = 192, 25 steps on CALVIN; trunk **[M]**) | 134.6 M (C = 192, FFN 768; ResNet-50 trunk 67%) | 89.1 | 7.4 Hz (keyframe) | yes, about 31 MiB | [3D Diffuser Actor](models/3d-driving.md#3d-diffuser-actor) |
| V-JEPA 2-AC (one planned action: CEM 800 samples x 10 iterations; config **[M]**) | 5.35 T | 96.9 | 5,348 s an action (the GPU reference is about 16 s **[M]**) | no: 3.8 GiB encoder + 1.1 GiB predictor | [V-JEPA 2-AC](models/world-models.md#v-jepa-2-ac) |
| SAM 2 Hiera-T video tracking (1024^2, 7 memory frames; **[M]**) | 2,959 M **[M]** | 93.5 | 0.34 fps against 10 to 30 | yes, 149 MiB weights, peak about 444 MiB untiled | [SAM 2 (Hiera-T video tracking)](models/perception.md#sam-2-hiera-t-video-tracking) |
| YOLOv8n (640^2; **[M]**) | 38.6 M | 87.4 | 25.9 fps against 30 | yes, 12 MiB | [YOLOv8n](models/perception.md#yolov8n) |
| RT-DETR-R18 (640^2; **[M]**) | 363.4 M **[E]** | 90.0 | 2.8 fps against 30 | yes, about 76 MiB | [RT-DETR-R18](models/perception.md#rt-detr-r18) |
| BEVFormer-tiny (6 cameras 480x800, ResNet-50, BEV 50x50, 3 + 6 layers; **[M]**) | 1,835 M **[E]** | 86.4 | 0.55 fps against 12 | yes, about 123 MiB weights, peak about 404 MiB | [BEVFormer-tiny](models/3d-driving.md#bevformer-tiny) |
| PointPillars (KITTI, 12,000 pillars x 32 points, 496x432 BEV; **[M]**) | 289 M | 92.0 (the PFN fold drops MACs the count includes) | 3.5 fps against 10 | yes, 18 MiB weights, peak about 200 MiB (PFN input streamed) | [PointPillars](models/3d-driving.md#pointpillars) |
| Cosmos Tokenizer CV8x8x8 encoder (17 frames 256^2; **[M]**) | 1,470 M a clip (factorized encoder) **[E]** **[M]** | 99.0 | 11.6 frames/s against 30 | yes, about 162 MiB weights, peak about 234 MiB | [Cosmos Tokenizer CV8x8x8](models/world-models.md#cosmos-tokenizer-cv8x8x8) |
| BAKU (2 cameras 128^2; **[M]**) | 9.88 M (ResNet-18 encoders 88%) | 92.6 | 101 Hz against 20 Hz | yes, about 115 MiB | [BAKU](models/policies.md#baku) |

### Table notes

- Explicit SOL cycles: SmolVLA 3,240.1 M (our 3,299.3 M); DP3 70.5 M, the real-tap MAC count (our 71.3 M).
- Octo's attention `kv_tiles` (-24.6%), Gato's and HPT's `act` GELU / mish on the norms and OpenVLA's decode `cm_row` (-13% of a step) are already in the cycles of the pinned formulas.
- **Refresh of 2026-12-08** (pinned formulas, layers swapped in the mapping scripts): `conv2d_tm_c64b` (ACT, MDT, HPT, Gato's patch conv; odd sizes such as MDT's 21x21 gripper camera and Diffusion Policy's 19x19 / 21x21 came later and are not in these totals), `head_dim` 32 and `attn_decode_hd` (Gato), key-tile skipping (DINO-WM), any softmax group (RVT-2), `act_out` tanh / ELU (HPT, locomotion) and `gather_rows` embeddings (a few hundred to a few thousand cycles a model).

### Memory fit

The XMEM is 512 MiB (536.9 MB) and every kernel here is FP32 (4 B a value).

- **Do not fit: SmolVLA, pi0, pi0.5, OpenVLA and Diffusion Policy.** FP32
  weights run from about 1 GB (SmolVLA, Diffusion Policy's UNet; derived from
  the parameter count, not measured) to 27 GB (OpenVLA, 0.8 GB a Llama layer).
  Every cycle total above **assumes the weights stream into XMEM for free**:
  bandwidth, not compute, then sets the real time. A bf16 or int8 weight path
  is the fix and is a system decision, not a kernel gap.
- **Fit with room:** Octo-Base (496 of 537 MB, T5 on the host), RT-1, TD-MPC2
  (all three sizes), HPT, MDT, Mamba Policy, RVT-2 (376 MB), NoMaD, DreamerV3
  acting.
- **Fit only with chunking:** DreamerV3 imagination (371 MiB weights, run in
  chunks), Gato prefill (4 query chunks), DINO-WM CEM (groups of 5 samples),
  PerAct (head groups of 2 to 4 in the attention phase; depth-slab streaming
  in the voxel phase, 15 M cycles counted).

## Layouts

Every kernel here puts one axis in the 128 lanes. Which one decides how much
of each row is useful, and which kernels can follow which.

| Layout | Row holds | Chosen when | Kernels |
|---|---|---|---|
| **Channel-major** | one channel, 128 tokens (or queries, or points) in the lanes; row `ch * tiles + tile` | many tokens: a transformer prefix has 241 tokens, a point cloud 1024 points | `rmsnorm`, `rope`, `swiglu_gate`, `gqa_scores` (Q, O), `gqa_attn_v`, `groupnorm_mish`, `pointnet_layer`, `maxpool_points` (in), K^T / V^T of the token-major attention (keys in the lanes) |
| **Key-major** | one key (or one score row), the queries in the lanes | the softmax reduces down the rows: `softmax_columns` | scores and probabilities between `gqa_scores` and `gqa_attn_v`; the K input |
| **Time-major** | one time step, 128 channels in the lanes; row `t * tiles + tile` | DP3's `T` is 4 to 16: tokens in the lanes would leave over 87 percent of every row idle | `conv1d_tm`, `conv_transpose1d_tm`, `groupnorm_mish_tm` |
| **Features-in-lanes** | one batch row or token, 128 features in the lanes; row `b * ceil(features / 128) + tile` | batch 1 or 2, or a transformer whose features fill the lanes at any token count (SmolVLA token-major) | `gemv_act` (in, out), `maxpool_points` (out), `layernorm_rows`, `gemm_tm`, `rmsnorm_rows`, `rope_tm`, `attn_scores_tm` (Q), `attn_v_tm` (O) |
| **Channel-major planes (cm)** | one channel's pixels in the lanes of a zero-padded plane of pitch `P`; a plane is `nb = ceil(((h + 2)(w + 1) + 1) / 128)` rows | convs with few channels or a pixel count that fills the lanes | `conv2d_cm_*`, `pwconv2d_cm`, `dwconv2d_cm`, `groupnorm_cm`, `se_cm`, `cm_decimate` |
| **P64** | two output pixels a row: row `h * w2 + w // 2`, lanes `64 (w % 2) + c`, `w2 = ceil(W / 2)` | 64-channel maps, where tokens-in-lanes would fill half a row | `conv2d_tm_c64`, `conv2d_tm_c64b`, `conv2d_tm_c3`, `maxpool2d_tm`, `groupnorm_mish_tm` `w64`, `conv1x1_tm_c64` |
| **Column-phase-split cm** | an image of 2w columns held as two pad-1 cm planes (even columns, then odd), pitch `w + 1 <= 127`, so images up to 252 columns | stride-1 3x3 convs of wide maps (BEVFormer-tiny layer1) | `conv2d_cm_cps`, `maxpool2d_cm_cps`, `pwconv2d_cm` per phase |

Time-major and features-in-lanes are the same row shape (one row of a batch or
a step holds 128 consecutive channels), so a `gemv_act` output at batch 1
feeds the scale / bias inputs of `groupnorm_mish_tm`, and a `conv1d_tm`
output feeds `groupnorm_mish_tm` and back, row for row, with no layout kernel
between them. No kernel converts channel-major to time-major; a model that
crosses between the two (DP3's point encoder into its UNet) crosses on the
host.

Converting between layouts costs about 1 cycle an element (`cm_tm_convert_bf`: 0.13 to 0.20), so a model switches layout only at stage boundaries.

## Picking a kernel

Choose the layout first (the table above), then ask the registry; a query names the shape and the kernel's op.
The [catalogue](kernels.md) lists every kernel by family.

```bash
bazel run //kernels:query -- rmsnorm channels=960 tokens=241
bazel run //kernels:query -- rope heads=15 head_dim=64 tokens=241
bazel run //kernels:query -- swiglu_gate channels=2048 tokens=50
bazel run //kernels:query -- gqa_scores heads=15 kv_heads=5 head_dim=64 lq=50 lk=291
bazel run //kernels:query -- gqa_attn_v heads=15 kv_heads=5 head_dim=64 lq=50 lk=291
bazel run //kernels:query -- conv1d cin=512 cout=512 t_in=16 k=5 pad=2
bazel run //kernels:query -- conv_transpose1d cin=512 cout=512 t_in=8
bazel run //kernels:query -- groupnorm_mish_tm channels=512 T=16 groups=8 film=true
bazel run //kernels:query -- groupnorm_mish channels=512 T=16 groups=8 film=true
bazel run //kernels:query -- linear_act batch=1 in_features=384 out_features=1024 act_in=2
bazel run //kernels:query -- linear_layernorm_relu cin=64 cout=128 points=1024
bazel run //kernels:query -- maxpool_points channels=256 frames=2 points=512
```

A query outside a kernel's domain is refused before anything runs, with the
bound it broke (for example `groupnorm_mish T=200` reports that `T` is above
its maximum of 128).

## Model pages

- [Vision-language-action models](models/vla.md): SmolVLA, pi0, pi0.5 and pi0-FAST, OpenVLA, OFT, MiniVLA and SpatialVLA, RDT-1B, GR00T N1.5, Octo-Base, HPT.
- [Robot policies](models/policies.md): DP3, Diffusion Policy, ACT, BAKU, MDT, VQ-BeT, Mamba Policy, NoMaD, RT-1, Gato, Locomotion policies.
- [World models](models/world-models.md): DreamerV3, TD-MPC2, DINO-WM, V-JEPA 2-AC, Cosmos Tokenizer CV8x8x8.
- [Perception](models/perception.md): Depth Anything V2-S, SAM 2 (Hiera-T video tracking), YOLOv8n, RT-DETR-R18.
- [3-D, driving and keyframe manipulation](models/3d-driving.md): BEVFormer-tiny, PointPillars, PerAct, RVT-2, 3D Diffuser Actor.

