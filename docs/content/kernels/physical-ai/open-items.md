# Physical-AI open items

What is still open after the whole-model mappings of the [overview](index.md): kernel gaps,
limits a kernel keeps by design, the contracts the host has to keep, ISA
proposals (not decided, not implemented) and the decisions taken on the way.

## Kernel gaps still open

| Gap | Models and share | Note |
|---|---|---|
| cm path limits: a stem that writes cm directly (0.18 M an RT-1 image since `cm_tm_convert_bf`, 0.8%, not worth a kernel), stride 2 inside `dwconv2d_cm` (needs an accumulating `ACC.STRIDE`; `cm_decimate` is the extra pass, about 0.2 M an RT-1 image over a fused one **[E]**) | RT-1, NoMaD | depthwise MULT at most about 88% on cm, `dwconv2d_tm` 10 to 45% |
| Short-sequence attention key-lane fill (49 keys 33%, 17 keys 12%) | GR00T DiT, HPT (49 keys), CogACT | ISA-blocked: see proposals |
| `gemm_tm` `in_features` > 16384 (CR11.L of `cm_out`); `layernorm_rows` features > 4096 | OpenVLA OFT head (28672), GR00T connector (4608); under 0.1% | |
| `attn_*_tm` `lq` 2048; chained tests of the per-block `kv_tiles` split | PerAct, Octo, DINO-WM | `attn_scores_tm` / `attn_v_tm` now take `kv_tiles` (DINO-WM predictor attention -33.7% a sample) and `attn_softmax_tm` takes `lk` up to 8192 |
| Small-act and norm arms: `groupnorm_mish_tm` groups > 64 (the stats row packs sums in lanes `g` and `64 + g`: needs a second stats row), clamp act (no settable clamp in `ACTIVATE.EXACT`, no free CR in `gemm_tm`) | NoMaD, action clamping | each at most 0.5% of its model |
| K / V ring buffer readable by attention (or a vector-store append) | locomotion transformer: `cm_row` append is 2 cycles an output, 31% of the step | |
| 3-D global max / argmax over 1M voxels (about 1M cycles each) | PerAct | |

Closed or dropped since earlier versions of this list:

- **2-D ConvTranspose** is built: `conv_transpose2d_tm` (kernel = stride, PointPillars neck); cout < 128 (Depth Anything, SAM 2) stays on `gemm_tm` + regroup. The DreamerV3 decoder runs on `conv2d_cm_smallcout`.
- **P64 neighbours: closed.** `maxpool2d_tm` writes P64, `groupnorm_mish_tm` `w64` normalizes it and `gated_residual_rows` `act` = relu fuses the block exit. `conv2d_tm_c64` stays at its 75% two-pixel ceiling; `conv2d_tm_c64b` (see the [catalogue](kernels.md#convolutions)) takes the 3x3 stride-1 64-channel convs to 87 to 89%.
- **Narrow `cin` = 3 stem** runs on `conv2d_tm_c3` (77.4%); the `gemm_tm` path over host patches was 54.4%.
- **KV-cache append into the attention kernels** is chain-tested (`kernels/attention/test_kv_cache_chain.py`).

## Kernel limits

Bounds and costs a kernel keeps by design, from the SmolVLA / DP3 kernels and the general kernels.

- **Softmax runs once per block, and the channel-major attention chain bounces
  through the host.** At `lq` 50 SmolVLA's expert has 10 score blocks, the prefix 15 (one a
  head), each its own softmax call; a batched or resident softmax is open.
- **Lanes idle in attention.** With head packing the lane use at `lq` 50 is 100
  of 128 (less the empty slot of each group's last unit); for `lq` between 65
  and 128 there is no packing (`hpr` = 1, one head a row of `lq` lanes). The
  prefix (`lq` 241) runs two tiles and wastes 15 lanes of the second.
- **Lanes wasted at small token counts elsewhere.** `rmsnorm`, `rope` and
  `swiglu_gate` put tokens in the lanes (`rmsnorm 720 x 50` uses 50 of 128
  lanes a row), and their cycle counts are per row, not per useful element.
  `groupnorm_mish` is worse (one channel per row with `T` steps in the lanes,
  DP3's `T` of 4 to 16 leaving 112 to 124 lanes idle) and is the reason
  `groupnorm_mish_tm` exists; use the channel-major one only inside a
  channel-major chain.
- **Time-major kernels are LOAD-bound with no weight reuse.** `conv1d_tm`,
  `conv_transpose1d_tm` and `gemv_act` hold one accumulator, so a weight row
  serves one output row; batch above 1 and `T` above 1 re-read the weights.
  `gemv_act` at batch 2 with `out` = 64 reaches 36 to 48 percent of the lanes;
  keeping the `ax` rows resident would save under 1 percent and was not taken.
- **Small input widths.** `conv1d_tm` at `cin` 26 is 2.3 percent over its floor
  and `pointnet_layer` at `cin` 3 uses 35 percent of the lanes for MACs: the
  fixed words of a row weigh against few MACs.
- **The SmolVLA token-major attention kernels require `head_dim` 64** (a `choices =
  [64]` parameter); other head dims run on `attn_scores_hd` / `attn_v_hd` (see
  [the catalogue](kernels.md#attn_scores_hd-and-attn_v_hd)). `heads` is at most 32,
  `lq` at most 2048 and `lk` at most 4096.
- **Very negative scores.** A fully masked row softmaxes to uniform, as
  torch's `finfo.min` fill does. The max is taken over the real lanes only, so
  rows of very negative real scores next to masked keys are exact up to FP32
  rounding of `c * s - c * max` (about 6e-5 relative at |s| = 1e4; the
  softmax's `very_negative` case checks it against torch).
- **FP32 only.** `ACTIVATE.EXACT` has no NX8 form, and `mish` is emulator-only;
  an INT8 or hardware variant needs `silu`, `softplus`, `tanh` and `mish`
  through the `ACTIVATE.QUANTIZE` LUT path (`generic`).
- **Fixed bounds.** The kernels refuse a query outside them rather than run:
  `rmsnorm` and both GroupNorms 4096 channels, `groupnorm_mish` 128 steps,
  both GroupNorms 64 groups with `channels % groups == 0`, `conv1d_tm` `k` of
  7 and `pad < k`, `pointnet_layer` `cin` of 255, `gemv_act` `in` of 4096.
- **Variance precision.** Both GroupNorms use `E[x^2] - mu^2` in FP32, so a
  group with a large mean and a tiny spread loses precision, and a constant
  group (`var = 0`) gives `rsqrt(eps)`, about 316, which turns the last-bit
  error of the rounded `mu` into `z`'s error: about `6e-5` at 128 elements a
  group, up to about `3e-4` when the count is not a power of two. A two-pass
  variance does not reduce it (the mean's rounding is the error); both stay
  inside the `TRANSCENDENT` tier, and real DP3 groups are far from constant.
- **Narrow conv stages.** `conv2d_tm` at 64 channels fills half the lanes
  (48%); `conv2d_tm_c64` packs two pixels a row (layout P64) and reaches
  73.9% of a 75% ceiling at 3x3. The `cin` = 3 stem now runs on
  `conv2d_tm_c3` (77.4%); the `gemm_tm` path over host patches was
  54.4%.
- **Depthwise 10-45%** (`dwconv2d_tm`): two LOADs a tap, MULT at most 50%
  busy, times the lane fill. Keeping tap weights resident does not reach
  past 60% (3x3) / 53% (5x5) even with every lane full: MULT reads only
  R_CYCLIC, R0 and R1, so at most 3 weight rows stay resident. The real
  limit is one load slot and one accumulator. Packing 2-5 pixels a row
  for 24-48 channels would fill the lanes, at the cost of a new layout.
- **Short or awkward attention.** GR00T's DiT (49 tokens, `head_dim` 48) 33%
  and CogACT DiT-S 12% are key-lane fill; DINOv2 (261 keys) 64%, SpatialVLA
  76%, Llama-2 prefill 70%.
- **`conv2d_tm` bounds.** `cin` must be at most 128 or a multiple of 128 unless
  `kw = 1` (the tail tile then costs no padded MAC; a `kw` > 1 conv with such a
  `cin` is still refused); the
  kernel refuses `pad >= k` and any shape where `(kh + sh) * pitch` or
  `kh kw cin + 1` overflows the 16-bit halves.
- **`rmsnorm_heads_tm` is `head_dim` 64 only**, and `rnn_cell_tm`'s gate rows
  need the host permutation described in the [catalogue](kernels.md#rnn_cell_tm-and-softmax_groups_tm); DreamerV3 (2023) needs `layernorm_rows`
  between the GEMM and the cell.
- **`gemm_tm` `out_features` <= 65536, `in_features` <= 16384.** No CR half
  holds `out_features`, so Gemma-2B's fused gate|up (2048 -> 32768) is one
  call (431.2M cycles at 816 tokens, 99.2%) and the gated down projection
  reads its 2 x 16384 `gu` directly (215.9M, 99.1%); XMEM (512 MiB) is the
  real limit. `in_features` past 16384 would overflow `cm_out`'s CR11.L.
- **No layout kernel for attention's K or the point-encoder crossing.** K for `gqa_scores` and the point-encoder to UNet crossing have no kernel here; `cm_tm_convert` and `cm_tm_convert_bf` convert conv-map planes, not these. Between the channel-major K^T / V^T and token-major data there is only `gemm_tm`'s `cm_out` (the KV-cache path is chain-tested in `kernels/attention/test_kv_cache_chain.py`).

## Host-side contracts

What the host has to hand a kernel in a form the model's own code does not produce. Each was accepted in
exchange for a faster mapping (see [Decisions](#decisions)).

| Kernel | Model | Contract | Why |
|---|---|---|---|
| `pfn_pillar` | PointPillars | `pfn_pillar` input: 4 feature rows + 1 stats row a pillar, and the padding lanes copy real points (the zero padding's `relu(b)` is a floor); `cout` 2 to 64, at most 128 points | the 9 decorated features are linear in (u, v, z, r) plus a per-pillar constant, so 4 MACs a point a channel; voxelization already computes the means and centres. 4,008,011 cycles against 26,450,930 on `gemm_tm` |
| Haar fold into `conv_in` | Cosmos CV8x8x8 | the host sends the clip space-to-depth and repeats frame 0 (Patcher3D); the Haar patcher is folded into `conv_in`'s weights as `W H` | the fold costs nothing on chip (was 3.34 M **[E]**), like a host im2col |
| `maxpool2d_cm_cps` | BEVFormer-tiny | the host orders the stem's im2col patches so its 2h x 4w output is 8 sub-images (row phase x column phase mod 4) in the output's pitch-P frame; w <= 126 | every tap becomes a window at offset 0, -1, -P or -P-1; stem to layer1 1,095,780 to 281,287 a camera, -4.89 M over 6 cameras |
| memory-bank copy | SAM 2 | the memory bank is also stored channel-major (+1 MiB a frame, +0.53 M cycles a frame in the memory encoder) | the cross-attention V folds into out_proj (`(W_o W_v)(P m) + W_o b_v + b_o`, rows of P sum to 1), so P.V runs at head_dim 64 on the channel-major copy: -748.6 M a frame |
| host-owned inputs | all token-major models | position ids and the `cos` / `sin` they select, the attention mask, the FiLM inputs, the sinusoidal step embedding, embedding gathers of host-known ids, SigLIP's patch im2col, the connector's pixel shuffle; weights packed once (`gemm_weights`, `concat_gate_up`, `conv1d_tm_weights`, ...) | the kernels never see a position, a timestep or a `theta` |
| hoisted cross-attention K / V | SmolVLA | the host computes the expert's cross-attention K / V once per chunk | they depend only on the prefix; saves 28 M cycles |
| gate-row permutation | DreamerV3, locomotion | `rnn_cell_tm` needs the gate rows tile-interleaved (`reference.gate_rows`), a one-time permutation of the GEMM weight | cell at the LOAD floor |

## Host-side work

Work no mapped model runs on chip, by class.

| Class | Items | Model share |
|---|---|---|
| **Kernel-doable** | on-chip patchify beyond `patchify_tm` (pair-patch pack, ResNet stems; ACT ships 180 MB of im2col a step) | every ViT and ResNet policy |
| | now built: embedding gather of host-known ids (`gather_rows`), one-hot of on-chip indices for small tables (`onehot_gather`) | every language-conditioned model, DreamerV3, RT-1 |
| | diffusion scheduler updates (Octo, MDT, Mamba, HPT; Diffusion Policy is already on chip as `scale` + `gated_residual_rows`) | small |
| | argmax as a one-hot (`AGG.MAX`, compare, dot with an iota) | OpenVLA, RT-1, Gato, PerAct 1M voxels |
| | symlog / symexp, two-hot decode, tanh squash, unnormalise | needs the missing functions in the [ISA proposals](#isa-proposals) |
| | nearest 2x upsample, P64 to token-major repack, ACT temporal ensembling | small |
| | text encoders (T5, CLIP, USE), once per instruction | memory, not kernels |
| **ISA-blocked** | gather of indices computed on chip from a large table (the next token after argmax: a host round trip, or a one-hot GEMM costing the whole table), voxelisation scatter, farthest-point sampling, top-k / sort (TD-MPC2, DINO-WM CEM), categorical sampling (DreamerV3: 15,360 round trips a batch), point-cloud rendering (RVT-2: scatter and z-buffer, twice an inference, 6 MB a stage), no RNG (noise comes from host tables) | no LR load from XMEM, no data-dependent address |
| **Not a gap** | constant tables (RoPE, sinusoid, masks), offline weight folds (BatchNorm, `1 + w`, LayerScale), resize and normalise (folded into the first layer), the 1 kHz PD loop and obs history ring | |

## ISA proposals

Not decided and not implemented. The share is of the listed models' cycles (or the stated saving), from the mapping notes.

| Proposal | Would unblock | Models and share |
|---|---|---|
| `MULT.RC.VE2`: two scalars (lanes 0 to 63 times `R[srcA]`, 64 to 127 times `R[srcB]`) | P64 3x3 64-channel conv from 89% (`conv2d_tm_c64b`) to about 97% | ACT 19% of the model, MDT 10%, HPT 5.6% |
| Partitioned `MULT.RC.VE` (scalar per DS partition, `idx + g * stride`) with a segmented `AGG.SUM` (one sum per partition to `dest + g`) | packing several heads' keys in one 128-lane row for short `lk`; also `gemm_tm` `cm_out` per-head lane offset | about 2x on GR00T DiT self-attention and HPT (`lk` 49), about 4x on CogACT (`lk` 17); GR00T 0.5% of the model |
| A second load port or several `R_ACC` | depthwise MULT above 50% | RT-1 12% of an image, NoMaD |
| `ACTIVATE` result into `R0` / `R1`, or a gated `act(a) * b` (relates to issue #129) | no store and reload when an activation feeds a multiply: `swiglu_gate` 3 cycles a row, the `gemm_tm` gated pass 3 words a row, `rnn_cell_tm` LSTM 10 loads, GroupNorm FiLM 4 words against 2 | every gated MLP (SmolVLA, pi0, OpenVLA, GR00T), the RNN cells (Dreamer, locomotion) |
| `ACTIVATE` pre-scale CR or a softcap function | `cap * tanh(x / cap)` without the pre-pass and post-pass in `attn_scores_hd` | SpatialVLA, Gemma-2 |
| Missing functions `leaky_relu`, `log` / `ln`, `abs` / `sign` (`sqrt` minor) | PerAct (relu is substituted today: wrong numerics), DreamerV3 symlog / symexp, TD-MPC2 symexp, log-probs (on the host today) | small |
| LR load from XMEM (a data-dependent address) | gather and scatter of indices computed on chip (host-known ids already run on `gather_rows`), voxelisation, top-k, categorical sampling | token embeddings of every language-conditioned model, DreamerV3, RVT-2 / PerAct input |
| A random number generator | on-chip noise for diffusion, MPPI and sampling | Diffusion Policy, TD-MPC2 (1.3 MB of samples a step), Dreamer |
| `ACTIVATE` sin / cos | rotary tables on chip (3-D relative rotary of point tokens changes every diffusion step) | 3D Diffuser Actor: a host round trip a step (latency, not cycles) |
| An accumulating `ACC.STRIDE` (decimate and add into `R_ACC`) | stride-2 depthwise straight into a decimated cm plane inside `dwconv2d_cm`, no `cm_decimate` pass | RT-1 s2 stride-2 depthwise 344k to about 130k **[E]** |
| A store of `R_ACC`'s upper half into lanes 0 to 63 of a row (or an AAQ lane rotate) | `conv1d_tm_c64` splits a step pair with no scratch round trip (2 of 3 extra words a pair) | about 1% of the NoMaD UNet |
| A data -> LR move: an LR (or R_CYCLIC / row index) derived from an R0 element, a true gather | 4-tap bilinear gather in `deform_attn_tm`: about 2,100 to about 100 cycles a (query, head); TSA + SCA of BEVFormer from about 270 M toward about 36 M (SOL) | BEVFormer-tiny TSA + SCA (277 M, 12 to 14% of SOL), RT-DETR sampling |
| More CRs, or LR loads from memory | 4 levels in `deform_attn_tm` (blocked by the CR budget) | BEVFormer-tiny |
| `AGG.MAX` on the forwarded R_ACC | `pfn_pillar` max over points at 4 words a channel instead of 5 | PointPillars PFN (1.4% of the model) |
| An LR-selected DS for `AGG` `valid_elements` | a run-time lane count in `AGG` without a branch per case | PointPillars PFN, short attention |
| A fused `x * A + B` MULT, and an x and x^2 accumulate | GroupNorm at 3 cycles a row (fused scale / shift) and 2 cycles a row (statistics) against 4 | Cosmos GroupNorm (1.29 M), every GroupNorm |
| A strided or permuted `LD.MULT.CYCLIC` (or an element-stride-2 `MULT.RC.VE`), or pitched stem stores | no converter before a stride-2 conv; no ring overhead between the stem and layer1 (170k a camera) | YOLOv8n stride-2 convs, BEVFormer-tiny stem |
| A per-lane max of two R_CYCLIC windows | halves the loop of the stem max pool | BEVFormer-tiny `maxpool2d_cm_cps` |
| A per-row scalar broadcast add | SAM 2's `tpos` delta without a second pass | SAM 2 memory attention |
| A shifted R0 operand for `MULT.RC.VV` (an `ra` lane offset) | windowed attention and dot-orientation kernels without re-packing | SAM 2 windowed attention |
| `LD.MULT.CYCLIC` into two slots | one load feeding two taps | SAM 2 windowed attention, cm convs |
| `AGG.SUM` into lane j + 64 | a dot-orientation result written straight into the upper half (cf. the R_ACC upper-half store above) | SAM 2 windowed attention, `conv1d_tm_c64` |
| `INC` / `DEC` immediates above 255 | longer strides without a CR | cm conv kernels |
| A 4th LR sub-slot | more walking pointers in one word | cm conv kernels |
| An R_CYCLIC ring of 6 or more slots (or 8 at 1024 elements) | one cm plane spanning a pitch up to 255, or both column phases' rows resident at once in `conv2d_cm_cps` (no per-channel slot juggling); also `dwconv2d_cm` k5 (refused when the window spans more than 5 R_CYCLIC rows) | BEVFormer-tiny ResNet-50 layer1, RT-1, NoMaD depthwise |
| `ACTIVATE` with the activation chosen from a CR half instead of an immediate | one loop body for every activation instead of one copy a body per activation (4 bodies in `conv2d_cm_cps`) | IMEM size of every kernel with an `act` parameter |
| An accumulator seed that adds a bias row inside the first MAC word | `cin + ct_in` instead of `cin + ct_in + 1` words a row-tile in `conv_transpose2d_tm` (and `gemm_tm`'s VE tile with a bias) | about 0.4 to 0.8% of those kernels |

The R_ACC upper-half store and the `AGG.SUM` into lane j + 64 are two routes to the same
pair-split; `LR load from XMEM` (above) is an address from memory, the data -> LR move an
address from a vector element.

## Decisions

One line a decision: what was chosen, and why.

- Existing cycle pins never move; a new mode adds cases, so a kernel's pinned formula stays valid.
- A kernel is kept only if it beats the current path on a real model shape; otherwise the agent stops and the finding is logged.
- No ISA changes, proposals only; every gain here is on the existing instruction set.
- A new kernel takes over a route (`cost` < 0) only if it is faster on every shape it claims and the routing tests pass.
- Convolutions may depend on normalize (the `groupnorm_cm` chain test): a family dependency is added only when a chain test needs it and no cycle forms.
- `conv2d_tm_c64b` is routed over `conv2d_tm_c64` (cost -1): faster on every accepted shape (87 to 89% against 73.9%).
- `groupnorm_mish_tm` groups > 64 is parked (no mapped model needs it; every GroupNorm seen uses 32 groups or fewer): it stays in the gap table.
- The butterfly transpose is a new kernel, `cm_tm_convert_bf`, not a mode of `cm_tm_convert`, so the old pins stay; stride 2 stays on `cm_tm_convert`.
- A stem writing cm directly was dropped: after the fast transpose it saves 0.18 M an RT-1 image (0.8%).
- `conv1d_tm_c64` is kept at cost -1 (swept over every accepted shape, strictly faster): NoMaD UNet step 51,867 to 45,189.
- `cm_decimate` is a separate cm to cm stride-2 pass after `dwconv2d_cm` stride 1: simpler than a native stride-2 kernel and 22.07 M to 21.51 M an RT-1 image; small planes stay on the tm stride-2 depthwise.
- The NoMaD headline 8.62 M sums two mapping scripts (cm re-map and the UNet saving) and is marked **[E]**.
- RDT-1B and V-JEPA 2-AC memory (bf16 / int8 weights or streaming) is a system decision: documented, no kernel.
- `selective_scan_tm` is kept: dt bias and `y * silu(z)` stay in the surrounding `gemm_tm` calls, where they are free.
- `resize_bilinear_tm` is kept (about 3 words a tile at x2); the `conv2d_tm` 3x3 cin tail was skipped: a large change to a heavily pinned shared kernel for 0.15% of one model, with a documented split into a 128-channel and a 64-channel call instead.
- `conv1x1_tm_c64` is kept with a cost expression that routes only where its formula beats `conv2d_tm`'s (a ResNet-50's 256 to 64 at 64x64: 561,350 on `conv2d_tm_agg` to 526,409).
- DreamerV3 cin 144 / 192 convs use a channel-split convention proven by a chain test, with no `conv2d_tm` asm change.
- `conv2d_tm_agg` is kept, routed only where `ct cout < cin` or `conv2d_tm` refuses the shape; pair-sharing of weight rows was skipped (about 1% of DreamerV3 for per-pixel edge zeroing).
- `attn_merge_tm` merges key chunks flash-style instead of a two-pass global max, so the pinned `attn_v` kernels are untouched; `attn_softmax_tm` only outputs `maxv`.
- `deform_attn_tm` uses the dense tent form (the separable form costs 4x); it was later generalised to levels 1..3, points 1..8 and point references, with one program per form.
- `conv2d_cm_s2` + `cm_phase_split` take no routing cost: a new layout path the mapping uses explicitly.
- `conv2d_cm_s1` is used only where it wins after conversions (YOLO cls @80 and cls @40, box @80); `conv2d_tm_agg` stays elsewhere.
- Concat, nearest upsample and the 5x5 stride-1 max pool were not built: the cm `reshape` and `maxpool2d_window` kernels cover them (about 1.7% of YOLO, **[E]**).
- The DreamerV3 2x2 pool needed no kernel (`maxpool2d_tm_ct` covers C up to 2048): the mapping used a proxy, now fixed (15,732 to 7,236).
- Block-diagonal packing for windowed attention was rejected (same MACs, still needs K^T / V^T); the dot orientation on token-major rows is used instead, with `q_stride = 2` for pooled-query blocks.
- `conv_transpose2d_tm` is kept although it wins only on the PointPillars deconvs (-92.5 K and -61.5 K); there is no cost key because it is the sole kernel of its op.
- `pfn_pillar` changes the host contract (4 feature rows + 1 stats row a pillar, padding lanes copy real points): accepted, since voxelization already computes means and centres; 4.5x on the PFN.
- The 4-level `deform_attn_tm` form is blocked by the CR budget and no cheaper exact form exists without a data -> LR move: both logged as ISA proposals.
- Cosmos attention uses four new kernels and masks with -1e30 (the harness rejects -inf); the earlier `attn_v_hd` mapping was not exact (it needed `e` copied per head) and was replaced.
- The SAM 2 cross-attention V is folded into out_proj (exact algebra, no kernel change) at the price of a channel-major memory bank (-748.6 M a frame).
- A SAM 2 cross-K cache over frames (-25 M, 0.7%) and a self-attention V fold (-8.5 M) were not done: under the 1% bar, or they need a transpose.
- Cosmos GroupNorm stays on `groupnorm_mish_tm` (exact, 4 cycles a row against 8) and the Haar patcher is folded offline into `conv_in`'s weights, with the host sending space-to-depth tokens.
- The mapping router now loads `cm_tm_convert_bf`'s walk and prices the ReLU `pwconv2d_cm` route; BEVFormer and PointPillars are unchanged, Cosmos -7.94 M (`conv_in` first tap on `conv2d_cm_s1`; since replaced by the factorized encoder, 1,470 M).
- `maxpool2d_cm_cps` is kept: the host reorders the stem's patches (accepted), stem to layer1 1,095,780 to 281,287 a camera.
- Evidence lives in the repo as `tools/pai_mapping` (one module a model, a totals test pinning each model's cycles); the docs are split into this page set.
