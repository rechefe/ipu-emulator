# Physical-AI kernels

The kernels written for robot-policy models: SmolVLA, OpenVLA and pi0
(Llama-style transformers) and DP3 / Diffusion Policy (a point-cloud encoder
and a temporal UNet). They are the pieces those models need between the GEMMs
and that no earlier family covered.

## Whole-model mapping

Speed of light (SOL) here is the model's multiply-accumulates divided by 128,
the MACs one MULT word does a cycle. Utilization is SOL over the cycles of our
mapping, the cycles being each kernel's pinned cycle formula evaluated at the
model's shapes (not an end-to-end emulator run). The derivations are
`smolvla_model.py` and `dp3_sol.py` (kept with the session notes, not in the
repo).

| Model | One run is | Our cycles | SOL | Utilization |
|---|---|---|---|---|
| SmolVLA | one action chunk: 3 SigLIP images, the connector, the 16-layer VLM prefix (241 tokens), the 16-layer action expert over 10 flow steps (50 tokens) | 3,299.3 M | 3,240.1 M | **98.2%** |
| DP3 | one inference: the point encoder once and 10 UNet denoising steps | 71.3 M | 92.1 M (standard MAC count) | 129.1% of the standard count, **98.9%** of the real-tap SOL |

DP3 exceeds 100 percent of its standard SOL because DP3's convolutions are
counted over the zero-padded input, and the time-major kernels clip the
padding taps instead of multiplying them (no wasted MULT). The honest
comparison is against the MACs that touch real data, the "real-tap SOL".

### SmolVLA, one action chunk

Cycles and SOL in millions; the rows are grouped by stage.

| Stage (kernels) | Cycles | SOL | Utilization | Share |
|---|---|---|---|---|
| SigLIP patch embed (`gemm_tm`) | 14.3 | 14.2 | 99.1% | 0.4% |
| SigLIP LayerNorms, 2 a layer + post (`layernorm_rows`) | 3.5 | - | - | 0.1% |
| SigLIP q (token-major) and k, v (`cm_out`, bias folded) | 514.3 | 509.6 | 99.1% | 15.6% |
| SigLIP attention, 12 MHA of 1024 x 1024 | 468.1 | 453.0 | 96.8% | 14.2% |
| SigLIP out_proj + residual | 171.7 | 169.9 | 98.9% | 5.2% |
| SigLIP fc1 (`gelu_tanh`) + fc2 + residual | 1,371.0 | 1,359.0 | 99.1% | 41.6% |
| Connector 12288 to 960 | 5.9 | 5.9 | 99.2% | 0.2% |
| VLM q (token-major) and k, v (`cm_out`) | 48.1 | 46.3 | 96.3% | 1.4% |
| VLM attention, 15 / 5 heads, 241 x 241 | 15.5 | 13.9 | 89.7% | 0.5% |
| VLM o_proj + residual | 28.2 | 27.8 | 98.5% | 0.8% |
| VLM gate / up + gated down + residual | 224.2 | 222.1 | 99.0% | 6.8% |
| VLM RMSNorms (folded) and RoPE | 0.2 | - | - | 0.0% |
| Expert cross-attention k / v, hoisted (`cm_out`) | 3.7 | 3.1 | 82.4% | 0.1% |
| Expert q (token-major) | 43.8 | 43.2 | 98.6% | 1.3% |
| Expert self-attention k / v (`cm_out`, KV-cache append) | 16.2 | 14.4 | 89.0% | 0.5% |
| Expert self-attention, 50 x 291 | 24.1 | 17.5 | 72.5% | 0.7% |
| Expert cross-attention, 50 x 241 | 16.1 | 14.5 | 89.7% | 0.5% |
| Expert o_proj + residual | 44.0 | 43.2 | 98.3% | 1.3% |
| Expert gate / up + gated down + residual | 279.3 | 276.5 | 99.0% | 8.4% |
| Expert RMSNorms (folded), final norm and RoPE | 0.4 | - | - | 0.0% |
| Expert step I/O (action in / out, time MLP) | 6.4 | 6.3 | 97.9% | 0.2% |
| **Total per action chunk** | **3,299.3** | **3,240.1** | **98.2%** | |

SigLIP is 77 percent of the cycles (three cameras of 1024 tokens), the
action expert 13 percent, the VLM prefix 10 percent. Every projection runs at
95.8 to 99.2 percent; what is left is attention (72 to 96 percent) and the
partly-empty output tiles of the K / V projections.

**Assumptions behind these numbers.**

- **SigLIP K / V run through `cm_out` with their biases folded away**
  (`gemm_tm/pack.py`'s `fold_kv_bias`: K's bias cancels in the softmax, V's
  moves into out_proj's bias). At 1024 tokens `cm_out` costs the same as the
  token-major path (4,761,659 cycles a projection, from the pinned formula; a
  full-size run exceeds the harness's 1,000,000-cycle case limit).
- **The cross-attention K / V projections are hoisted** out of the 10-step
  loop: they depend only on the prefix, so the host computes them once per
  chunk. That is a host scheduling decision, and it saves 28 M cycles.
- **Host-side steps are not counted**: the embedding gathers, SigLIP's patch
  im2col, the connector's pixel shuffle and the sinusoidal timestep
  embedding. The expert's self-attention K / V are appended to the KV cache by
  `gemm_tm` itself (`cache_write`, below), and that cost is counted.
- The cycle counts are the pinned formulas of each kernel, evaluated at the
  full-size shapes; the default test tier runs small cases and the full
  shapes sit in the nightly tier and each kernel's `[benchmark]`.

### DP3, one inference

| Part | MACs | SOL cycles | Our cycles | SOL / ours | Real-tap SOL / ours |
|---|---|---|---|---|---|
| Timestep MLP | 131 K | 1,024 | 1,063 | 96.3% | 96.3% |
| UNet Conv1d | 1,138 M | 8,891,776 | 6,819,768 | 130.4% | 99.1% |
| UNet GroupNorm, Mish, FiLM | 0 | 0 | 10,401 | - | - |
| FiLM cond encoders (Mish + Linear) | 11.0 M | 86,016 | 87,104 | 98.8% | 98.8% |
| UNet ConvTranspose1d | 25.2 M | 196,608 | 178,000 | 110.5% | 98.9% |
| **One UNet step** | 1,174 M | 9,175,424 | 7,096,336 | 129.3% | 98.9% |
| Obs encoder (once) | 42.2 M | 329,560 | 351,589 | 93.7% | |
| **Inference (10 steps + encoder)** | 11,787 M | 92,083,800 | 71,314,949 | 129.1% | 98.9% |

The GroupNorm + Mish (+ FiLM) cost is 10,401 cycles a step, 0.15 percent of
the step. The only shapes it takes from an estimate are `(512, 8)` and
`(1024, 4)` (channels, T), which had no measured point and use the nearest
measured one.

Not counted: the DP3 residual adds and the skip concatenations (host or
`residual_add`, small next to the convolutions), and the sinusoidal step
embedding.

## Kernels

| Kernel | Op | Family | Used by | What |
|---|---|---|---|---|
| `rmsnorm` | `rmsnorm` | `kernels/normalize` | SmolVLA, OpenVLA, pi0 | Llama-style RMSNorm over the channel axis |
| `rope` | `rope` | `kernels/elementwise` | SmolVLA, OpenVLA, pi0 | half-split rotary position embedding with host cos / sin |
| `swiglu_gate` | `swiglu_gate` | `kernels/elementwise` | SmolVLA, OpenVLA, pi0 | the `silu(gate) * up` of a SwiGLU MLP |
| `gqa_scores` | `gqa_scores` | `kernels/attention` | SmolVLA | masked grouped-query attention scores, key-major, with the heads of a KV group packed in the lanes |
| `gqa_attn_v` | `gqa_attn_v` | `kernels/attention` | SmolVLA | the probabilities times V, back to channel-major |
| `conv1d_tm` | `conv1d` | `kernels/convolutions` | DP3 | time-major Conv1d: k5 blocks, the k3 stride-2 downsample, the 1x1 convs |
| `conv_transpose1d_tm` | `conv_transpose1d` | `kernels/convolutions` | DP3 | time-major ConvTranspose1d(k4, stride 2, pad 1), the UNet's Upsample1d |
| `groupnorm_mish_tm` | `groupnorm_mish_tm` | `kernels/normalize` | DP3 | time-major GroupNorm, Mish and an optional FiLM |
| `groupnorm_mish` | `groupnorm_mish` | `kernels/normalize` | DP3 | the channel-major twin of `groupnorm_mish_tm` |
| `gemv_act` | `linear_act` | `kernels/linear` | DP3 | batch-1 / small-batch linear with relu or mish before and after |
| `pointnet_layer` | `linear_layernorm_relu` | `kernels/linear` | DP3 | a PointNet point layer: Linear, LayerNorm, ReLU |
| `maxpool_points` | `maxpool_points` | `kernels/pooling` | DP3 | max over each frame's points, into the rows `gemv_act` reads |
| `layernorm_rows` | `layernorm_rows` | `kernels/normalize` | SmolVLA (SigLIP), DP3 | LayerNorm with the features in the lanes |
| `gemm_tm` | `linear_tm` | `kernels/linear` | SmolVLA | token-major projection GEMM with fused seeds, activations, gated SwiGLU input and channel-major K / V output |
| `rmsnorm_rows` | `rmsnorm_rows` | `kernels/normalize` | SmolVLA | token-major RMSNorm, weight foldable into the next GEMM |
| `rope_tm` | `rope_tm` | `kernels/elementwise` | SmolVLA | token-major half-split RoPE, in place in a fused q, k, v row |
| `attn_scores_tm`, `attn_softmax_tm`, `attn_v_tm` | same | `kernels/attention` | SmolVLA | token-major attention (keys in the lanes) |

All of them run in the **FP32 element format only**: they use `ACTIVATE.EXACT`
(`rsqrt`, `silu`, `mish`, `identity`), the emulator-only FP32 store, and have
no NX8 variant. `mish` (id 13, `x * tanh(softplus(x))`) is one `ACTIVATE.EXACT`
function; only the emulator has it, so the hardware `ACTIVATE.QUANTIZE`
encoding and the generated SystemVerilog package did not change when it was
added. Each kernel is a folder under `kernels/<family>/<kernel>/` (its `.asm`,
with the design notes in its header, its `kernel.toml` and `reference.py`),
run and tested as `//kernels/<family>/<kernel>`.

They share these properties:

- **One binary for every shape.** Counts (channels, tiles, heads, the rows to
  walk, the group size, the steps) are CR values, so every case of a kernel
  renders the same program. Nothing in the `.asm` branches on a shape in
  Jinja. Options that change the dataflow (`masked`, `film`, `pack_heads`, the
  two activations of `gemv_act`) are run-time branches on a CR, not separate
  programs.
- **The layout follows the model, not the kernel** (see
  [Layouts](#layouts)): features-in-lanes (token-major) for SmolVLA, with
  channel-major K / V for attention (the older channel-major kernels are the
  alternative), time-major for the DP3 UNet, features-in-lanes for its linears.
- **The host owns anything that is not a tensor op.** Position ids, the
  cos / sin they select, the attention mask, the FiLM inputs, the sinusoidal
  step embedding and the learned weights (packed once) are inputs; the kernels
  never see a position, a timestep or a `theta`.

## Layouts

Every kernel here puts one axis in the 128 lanes. Which one decides how much
of each row is useful, and which kernels can follow which.

| Layout | Row holds | Chosen when | Kernels |
|---|---|---|---|
| **Channel-major** | one channel, 128 tokens (or queries, or points) in the lanes; row `ch * tiles + tile` | many tokens: a transformer prefix has 241 tokens, a point cloud 1024 points | `rmsnorm`, `rope`, `swiglu_gate`, `gqa_scores` (Q, O), `gqa_attn_v`, `groupnorm_mish`, `pointnet_layer`, `maxpool_points` (in), K^T / V^T of the token-major attention (keys in the lanes) |
| **Key-major** | one key (or one score row), the queries in the lanes | the softmax reduces down the rows: `softmax_columns` | scores and probabilities between `gqa_scores` and `gqa_attn_v`; the K input |
| **Time-major** | one time step, 128 channels in the lanes; row `t * tiles + tile` | DP3's `T` is 4 to 16: tokens in the lanes would leave over 87 percent of every row idle | `conv1d_tm`, `conv_transpose1d_tm`, `groupnorm_mish_tm` |
| **Features-in-lanes** | one batch row or token, 128 features in the lanes; row `b * ceil(features / 128) + tile` | batch 1 or 2, or a transformer whose features fill the lanes at any token count (SmolVLA token-major) | `gemv_act` (in, out), `maxpool_points` (out), `layernorm_rows`, `gemm_tm`, `rmsnorm_rows`, `rope_tm`, `attn_scores_tm` (Q), `attn_v_tm` (O) |

Time-major and features-in-lanes are the same row shape (one row of a batch or
a step holds 128 consecutive channels), so a `gemv_act` output at batch 1
feeds the scale / bias inputs of `groupnorm_mish_tm`, and a `conv1d_tm`
output feeds `groupnorm_mish_tm` and back, row for row, with no layout kernel
between them. No kernel converts channel-major to time-major; a model that
crosses between the two (DP3's point encoder into its UNet) crosses on the
host.

## SmolVLA: which kernel for which layer

SmolVLA is a 15-query-head, 5-KV-head (group 3), `head_dim` 64 Llama-style
stack: a VLM over a 241-token prefix and an action expert over 50 action
tokens that attends to the prefix, behind a SigLIP vision tower (12 layers,
hidden 768, 12 heads, 1024 tokens a camera, LayerNorm and GELU-tanh).

There are two mappings. The **token-major** one (features in the lanes) maps
the whole model and is what [Whole-model mapping](#whole-model-mapping)
measures. The **channel-major** one (tokens in the lanes, the older kernels)
is kept as the alternative; see [When channel-major is better](#when-channel-major-is-better).

### Why token-major

A GEMM with the output features in the lanes fills them whatever the token
count: 960 outputs use 94 percent of the lanes, 720 use 94 percent, and 2048,
2560, 768 and 3072 use 100 percent. Tokens in the lanes fill them by the token
count, so the action expert's 50 tokens use 39 percent. The projections are
about 85 percent of the model's MACs and SigLIP attention another 14 percent,
so the layout is chosen for them. Every activation between kernels is
therefore `["tokens", "features"]`: row `t * T + j` holds features
`128 j .. 128 j + 127` of token `t`, `T = ceil(features / 128)`, zero past
`features`. That is the layout of `gemv_act` and `layernorm_rows`, so those
chain with the new kernels without conversion.

The exception is attention's K and V: they are **channel-major with the keys
in the lanes** (`["kv_heads * head_dim", "keys"]`), written directly by
`gemm_tm`'s `cm_out` mode, so the scores stream K^T rows against the Q
scalars and `P V` runs as lane dot products. The prefix K and V are produced
once per chunk and reused by 16 x 10 expert layer calls, so their costlier
layout is paid once.

### Token-major kernels

| Kernel | Op | Family | What |
|---|---|---|---|
| `gemm_tm` | `linear_tm` | `kernels/linear` | every SmolVLA linear: `y = act_out(seed + W a)`; seed none / bias / residual / both; `act_out` none / silu / gelu_tanh / relu; `gated` reads `silu(g) * u`; `cm_out` writes K / V channel-major |
| `rmsnorm_rows` | `rmsnorm_rows` | `kernels/normalize` | RMSNorm over the features in the lanes; `weight = false` leaves the weight to the next GEMM |
| `rope_tm` | `rope_tm` | `kernels/elementwise` | half-split RoPE on token-major rows, `rotate_half` as a lane shift; q and k in place in a fused `[q, k, v]` row |
| `layernorm_rows` | `layernorm_rows` | `kernels/normalize` | SigLIP's LayerNorm ([below](#layernorm_rows)) |
| `attn_scores_tm` | `attn_scores_tm` | `kernels/attention` | scores with the keys in the lanes, mask added, scale left to the softmax |
| `attn_softmax_tm` | `attn_softmax_tm` | `kernels/attention` | softmax over the keys, `scale * log2(e)` folded into the `exp2`; emits the numerators and `1 / sum`, and `attn_v_tm` applies the `1 / sum` in its re-pack |
| `attn_v_tm` | `attn_v_tm` | `kernels/attention` | `P V` as lane dot products, O back token-major for `o_proj` |

Per-layer map:

| Layer | Kernel | Note |
|---|---|---|
| SigLIP patch embedding | `gemm_tm`, bias | host im2col of the 16 x 16 patches: Conv2d 16 stride 16 is a 1024 x 768 GEMM |
| SigLIP LayerNorms | `layernorm_rows` | features 768 |
| SigLIP q, k, v | `gemm_tm`, bias; q token-major, k and v `cm_out` | SigLIP has no RoPE, so K needs no rotation |
| SigLIP attention | `attn_scores_tm` (`masked = false`), `attn_softmax_tm`, `attn_v_tm` | plain MHA, 12 heads, 1024 keys |
| SigLIP out_proj, fc2 | `gemm_tm`, bias + residual seed | the residual add is the accumulator seed |
| SigLIP fc1 | `gemm_tm`, bias, `act_out = gelu_tanh` | `ACTIVATE.EXACT` `gelu_tanh` (id 14) |
| connector 12288 to 960 | `gemm_tm` | the pixel shuffle is host-side |
| VLM and expert input / post-attention RMSNorm | `rmsnorm_rows`, `weight = false` | the host folds `diag(w)` into the next GEMM's weights: 2 words a token tile instead of 3 |
| fused q, k, v projection | `gemm_tm` on a packed `[q, k, v]` weight | the buffer feeds `rope_tm` and `attn_scores_tm` |
| RoPE on q and k | `rope_tm`, in place in the fused qkv buffer | `cos` / `sin` gathered by the host per position id |
| RoPE on K^T | channel-major `rope` (`kernels/elementwise/rope`) | K reaches attention channel-major from `cm_out`, so it is rotated there |
| `Q K^T`, softmax, `P V` | `attn_scores_tm`, `attn_softmax_tm`, `attn_v_tm` | resident hand-overs in XMEM; GQA, MHA and masks are CRs; chained by `kernels/attention/test_attn_tm_chain.py` |
| output projection | `gemm_tm`, residual seed | |
| gate / up projection | `gemm_tm` on the fused gate / up weight | writes `gu` in the alternating g / u tile layout the gated down_proj reads |
| down projection | `gemm_tm`, `gated = true`, residual seed | SwiGLU `silu(g) * u` is folded into its input pass (3 words a row); no `swiglu_gate` call |
| expert cross-attention K / V | `gemm_tm`, `cm_out`, once per chunk | hoisted out of the step loop |
| suffix time MLP, action in / out | `gemm_tm`, `act_out = silu` | |
| residual adds | fused into the preceding `gemm_tm` | no `residual_add` call |

Kernel notes:

- `gemm_tm` is at the LOAD floor on every token-major tile. A part-empty last
  output tile (960, 720, 320 or 32 outputs) switches to an AGG dot-product
  tile (`agg_last`, chosen by cost) whose lanes are input features; that took
  the VLM k / v from 82.6 to 97.6 percent and a 720 to 32 projection from
  24.8 to 89.5 percent. All SmolVLA projections for one chunk are 2.765 G
  cycles against 2.739 G of MACs / 128, 99.0 percent. The cycle formulas
  (token-major and `cm_out`) are in the `.asm` header, pinned by `test_gemm_tm`.
- `rmsnorm_rows` at 960 x 241 takes 5,816 cycles with the weight and 3,872
  folded (floors 5,804 and 3,860). `rope_tm` rotating q and k of the fused
  row for 241 tokens takes 7,234 cycles (floor 7,230, `3 * rows * tokens + 4`).
- The attention chain at full size, softmax included (SOL = MACs / 128):

  | Call | Cycles | Utilization | Channel-major `gqa_*` |
  |---|---|---|---|
  | SigLIP MHA 1024 x 1024 | 13.00 M | 96.8% | |
  | VLM prefix 241 x 241 | 0.97 M | 89.7% | |
  | expert self 50 x 291 | 0.30 M | 72.5% | 56.7% |
  | expert cross 50 x 241 | 0.20 M | 89.7% | 56.7% |

  Lane use in the scores is `lk / (128 * ceil(lk / 128))`: 94 percent at 241
  keys, 76 percent at 291, 100 percent at 1024, whatever `lq` is.

### When channel-major is better

The earlier kernels (`rmsnorm`, `rope`, `swiglu_gate`, `gqa_scores`,
`gqa_attn_v`, documented below) put the tokens in the lanes. They stay as the
alternative mapping, and are the better choice when the token count fills the
lanes and the chain stays channel-major: at `lq = lk = 241` the channel-major
attention runs at 91 to 93 percent, against 90 percent for the token-major
chain with its softmax. At 50 tokens they are the worse choice (`rmsnorm`
720 x 50 uses 50 of 128 lanes; attention is 56.7 percent against 72 to 89
percent), and they have no projection kernel to chain with, so a
channel-major chain takes its GEMMs from the matmul family
([Linear layers](linear-layers.md)).

| Layer | Kernel | Layout and note |
|---|---|---|
| input / post-attention RMSNorm | `rmsnorm` | `[channels, tokens]`, channel-major |
| Q, K, V projections | the matmul family ([Linear layers](linear-layers.md)) | not in this page |
| RoPE on Q and K | `rope` | channel-major in and out; `cos` / `sin` gathered by the host per position id |
| `scale * Q K^T + mask` | `gqa_scores` | Q channel-major (as `rope` emits it), **K key-major** `[kv_heads, lk, head_dim]`, mask `[lk, lq]` |
| softmax over the keys | `softmax_columns` (block width 65 or more) or `softmax_columns_packed` (up to 64) | key-major blocks, one call per block ([Softmax](softmax.md)) |
| `P V` | `gqa_attn_v` | probabilities as `gqa_scores` wrote them, **V channel-major** `[kv_heads * head_dim, lk]`, O channel-major |
| output projection, down / up / gate projections | the matmul family | not in this page |
| `silu(gate) * up` | `swiglu_gate` | channel-major |
| residual adds | `residual_add` ([Normalization and shaping](normalization-and-shaping.md)) | elementwise over rows |

K is key-major and `rope` emits channel-major, so K needs a layout change
between the two that no kernel here provides (a host transpose today). Q and
V need none. The MobileViT attention kernels
([Attention](attention.md)) are the fixed-shape ancestors of this pair.

## DP3 / Diffusion Policy: which kernel for which layer

DP3 runs at batch 1 (two observation frames in the encoder) with `T` = 4 to 16
steps in the UNet and 512 to 2048 channels.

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
| every FiLM cond encoder, `Mish(cond[384])` then Linear 384 to `2C` | `gemv_act`, `act_in` mish | all 12 concatenated into one call, see below |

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

## Picking one

Ask the registry; a query names the shape and the kernel's op:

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

## `rmsnorm`

```
y[c, t] = weight[c] * x[c, t] * rsqrt( mean_c x[c, t]^2 + eps )
```

Llama's RMSNorm (`LlamaRMSNorm`): the plain `weight`, not `1 + weight`, and no
mean subtraction. The reduction runs down the channels for each token, so one
pass normalizes 128 tokens with lane-wise `ACC.ADD` and needs no cross-lane
reduction (the same trick as `layernorm`). Run as
`//kernels/normalize/rmsnorm`.

Query: `bazel run //kernels:query -- rmsnorm channels=C tokens=T`, optionally
`eps=...` (default `1e-5`, at least 0). `channels` is 1..4096; `tokens` has no
upper bound (128 a tile).

| Tensor | Shape | Layout |
|---|---|---|
| `x` (input), `y` (output) | `[channels, tokens]` | row `c * tiles + t`; `x` zero past `tokens` |
| `weight` (input) | `[channels]` | `ceil(channels / 128)` rows, `weight[c]` in lane `c % 128` of row `c // 128` |

`eps` and `1 / channels` reach the program only as the fill of two constant
rows (`eps * channels` and `1 / channels`), since there is no vector add and no
accumulator multiply: the sum of squares is seeded with `eps * channels`, then
multiplied by `1 / channels` on its way into the `rsqrt`. The guarded `rsqrt`
maps a non-positive argument to 0, so with `eps = 0` an all-zero token gives 0,
never NaN, and padding lanes stay 0.

**Cost.** Every output element needs three multiplies (`x^2`, `x * w`,
`* inv`) and the MULT slot issues one 128-lane multiply a word, so 3 words per
row is the floor. The kernel reaches it:

```
cycles = 4 + tiles * (3 * channels + 7 + 2 * (B - 1) + (B > 1)),   B = ceil(channels / 128)
```

| Shape (channels x tokens) | Cycles | Per row | Model |
|---|---|---|---|
| 960 x 241 | 5808 | 3.025 | SmolVLA VLM |
| 720 x 50 | 2182 | 3.03 | SmolVLA action expert |
| 4096 x 8 | 12362 | 3.02 | OpenVLA |
| 960 x 128 | 2906 | 3.03 | one full tile |

MULT is 99.1 to 99.4 percent busy. Tolerance tier: `FP32_LONG` (a 4096-term
FP32 sum followed by an `rsqrt`).

## `rope`

```
y[h, i,       t] = x[h, i,       t] * cos[i, t] - x[h, i + D/2, t] * sin[i, t]
y[h, i + D/2, t] = x[h, i + D/2, t] * cos[i, t] + x[h, i,       t] * sin[i, t]
```

with `D = head_dim`: the half-split rotary embedding of SmolVLA, Gemma and
openpi (`apply_rope`), **not** the interleaved variant. Rotating a half is a
**row pairing** (row `d` with row `d + D/2` of the same head), so no lane ever
moves. Run as `//kernels/elementwise/rope`.

Query: `bazel run //kernels:query -- rope heads=H head_dim=D tokens=T`.
`heads` and `tokens` are at least 1; `head_dim` is even and at least 2.

| Tensor | Shape | Layout |
|---|---|---|
| `x` (input), `y` (output) | `[heads * head_dim, tokens]` | channel `h * head_dim + d`, row `channel * tiles + tile`; zero past `tokens` |
| `cos`, `sin` (inputs) | `[head_dim / 2, tokens]` | row `i * tiles + tile` |

**Host contract.** `cos` and `sin` are **gathered by the host for this call's
position ids**:

```
cos[i, t] = cos( pos[t] * theta^(-2i / D) )        sin[i, t] = sin( pos[t] * theta^(-2i / D) )
```

with `theta = 10000` in the models. The kernel never sees `theta` or the
positions, so any positions run unchanged: a prefix at 0..240, an action
expert at 241..290, cross-attention at 0..49, or an arbitrary gather. `sin` is
the plain sine, not pre-negated (the subtraction is free: `ACC.SUB.FIRST`).
Both tensors are shared by every head, so they are `D / 2` channels, not
`heads * D / 2`. `gen.py` in the kernel folder builds them from consecutive
positions starting at 241, and `test_rope.py` checks the contract against an
independent `apply_rope` at positions 241..290.

**Cost.** Each output element is a sum of two products and there is no
multiply-add, so 2 MULTs per output row is the floor, and the loop issues a
MULT in every word:

```
cycles = 4 * heads * J + 5,   J = head_dim / 2 * tiles     (2 cycles per output row, 2 * heads * J rows)
```

Each cos / sin row is loaded once and shared by all heads and both halves.
Measured for `15 x 64 x 241` (SmolVLA's 15 query heads over the 241-token VLM prefix, 3845
cycles, 2.003 per output row). Tolerance tier: `FP32_ORDER` (two exact FP32
products and one FP32 add per element).

## `swiglu_gate`

```
y = silu(g) * u        silu(x) = x * sigmoid(x)
```

The elementwise middle of a Llama-style MLP, `down(silu(gate(h)) * up(h))`.
The two GEMMs that produce `g` and `u` are not part of the kernel. Run as
`//kernels/elementwise/swiglu_gate`.

Query: `bazel run //kernels:query -- swiglu_gate channels=C tokens=T`. Both are
at least 1 with no upper bound.

| Tensor | Shape | Layout |
|---|---|---|
| `g`, `u` (inputs), `y` (output) | `[channels, tokens]` | row `ch * tiles + t`, zero past `tokens` |

The operation is elementwise, so the program never looks at `channels` or
`tokens`: it walks `rows = channels * ceil(tokens / 128)` whole rows (a CR).

**Cost.** `silu` exists only as an `ACTIVATE.EXACT` store, and there is no path
from the accumulator back to a multiplier operand except through XMEM. Each
row therefore costs three loads (`g`, the stored `silu(g)` reloaded, and `u`),
and with one LOAD slot per word the floor is 3 words per row, which the loop
meets:

```
cycles = 3 * rows + 2
```

| Shape (channels x tokens) | Rows | Cycles |
|---|---|---|
| 2048 x 50 (SmolVLA action expert MLP) | 2048 | 6146 |
| 2560 x 241 (SmolVLA VLM MLP, 2 tiles) | 5120 | 15362 |

Using `sigmoid` instead would make `y` a three-way product (a fourth load), and
folding `u` in before the activation is wrong (`silu(g * u)` is not
`silu(g) * u`). Tolerance tier: `FP32_ORDER`.

## `gqa_scores` and `gqa_attn_v`

```
S[h, s, i] = scale * SUM_c Q[h, c, i] * K[h // group, s, c] + M[s, i]      (gqa_scores)
O[h, c, i] = SUM_s P[h, s, i] * V[h // group, c, s]                        (gqa_attn_v)
```

SmolVLA's masked grouped-query attention: `heads` query heads over
`kv_heads` KV heads, `group = heads / kv_heads` (3 in SmolVLA), `head_dim`,
`lq` queries and `lk` keys all CR values, one binary for every shape.
`P` is the softmax of `S` over `s`, computed by the unchanged
[softmax kernels](softmax.md) between the two. Run as
`//kernels/attention/gqa_scores` and `//kernels/attention/gqa_attn_v`;
`kernels/attention/test_gqa_chain.py` runs the three steps on one chain against
torch's eager attention (`masked_fill` with `finfo(float32).min`, softmax,
`P @ V`) on the prefix, the expert's self-attention (50 queries over 241 prefix
and 50 action keys) and its cross-attention (50 queries over the 241 prefix
keys), plus `lq` 32 and 20 for the packed widths.

Query: `gqa_scores heads=H kv_heads=G head_dim=D lq=Q lk=K`, optionally
`scale=...` (default 0.125), `masked=false` and `pack_heads=0`; `gqa_attn_v`
takes the same dimensions and `pack_heads`. `heads % kv_heads` must be 0.

| Tensor | Shape | Layout |
|---|---|---|
| `q` (input of `gqa_scores`) | `[heads * head_dim, lq]` | **channel-major**, what `rope` emits: row `(h * head_dim + c) * tiles + t`, queries in the lanes |
| `k` (input) | `[kv_heads, lk, head_dim]` | **key-major**: row `g * lk + s` holds key `s`'s channels in its first lanes |
| `m` (input, when `masked`) | `[lk, lq]` | key-major additive bias, **host-precomputed**: 0 (attend) or -1e30 (masked) |
| `s` (output of `gqa_scores`, input `p` of `gqa_attn_v`) | `[blocks, lk, width]` | key-major score / probability blocks, see below |
| `v` (input of `gqa_attn_v`) | `[kv_heads * head_dim, lk]` | **channel-major**, keys in the lanes: row `(g * head_dim + c) * ktiles + kt` |
| `o` (output) | `[heads * head_dim, lq]` | channel-major, zero padding lanes: what the output projection reads |

**Why these layouts.** Scores are key-major (queries in the lanes) so that
`softmax_columns` normalizes them down the rows, with no cross-lane reduction.
K is key-major because the scalar operand of a MAC comes from R0 by element
index: K's `head_dim` channels of one key must sit in one row. V is the
opposite: its scalar is the key index, so a V row must hold many keys of one
channel, which is the layout the V projection already produces. A key-major V
would cost a V load per MAC and halve the MULT rate. Q is pre-multiplied by
`scale` once per call (about `1 / lk` of the work), into the `qs` scratch.

**Host contract.**

- **Mask.** The mask is one `[lk, lq]` bias shared by all heads, built on the
  host from lerobot-style attention masks: 0 where a query attends, -1e30 (a
  finite value, so a fully masked query softmaxes to uniform, as torch's
  `finfo.min` fill does) where it does not. `masked = false` is a run-time
  branch that skips the mask rows and the seed word; `m` is then not passed.
- **Head packing (`pack_heads`, default 1).** At small `lq` the heads of one
  KV group multiply the same K scalars, so
  `hpr = min(group, 128 // lq)` of them sit side by side in one lane row, head
  `m` of the row in lanes `m * lq .. m * lq + lq - 1`. A group is
  `units = ceil(group / hpr)` packed rows. The scores `s` and probabilities `p`
  between the kernels are then **packed blocks** `[blocks, lk, width]` with
  `blocks = kv_heads * units` and `width = hpr * lq`; head `g * group + k * hpr + m`
  is slot `m` of block `g * units + k`. Q and O keep their one-head-a-row
  layouts (the kernels shift the heads in and out through `R_CYCLIC`), so
  packing is invisible to `rope` and the output projection. `hpr` is 1 when
  `lq > 64` (the prefix), when `group = 1` or when `pack_heads = 0`, and the
  kernel is then the unpacked one.
- **Softmax per block.** Each block is exactly one column softmax:
  `softmax_columns` (`width >= 65`) or `softmax_columns_packed` (`width <= 64`)
  over `rows = lk`. The softmax is per lane, so a block of packed heads needs
  no change. `blocks` and `width` come from the kernel's derived values.
- **Empty slots.** An empty slot of a group's last unit (group 3, `hpr` 2: one
  slot in four) and every lane at or past `width` hold finite values and are
  never read back.

**Cost.** Each output row of `gqa_scores` is `head_dim + 1` MULT words (the
mask seed plus one MAC a channel; `head_dim` unmasked), and `gqa_attn_v`'s is
`lk + ktiles + 1`, both one word above their LOAD floor and at the MULT floor
(there is no multiply-add, so the mask costs a MULT). Packing divides the output
rows by `hpr` at the same cost per row:

```
gqa_scores  ~ blocks * lk * tiles * (head_dim + 1) + 2 * kv_heads * lk * tiles + kv_heads * lk + heads * head_dim * tiles  [+ hpr * lk, the packed mask]
gqa_attn_v  ~ blocks * head_dim * tiles * (lk + ktiles + 1) + 2 * blocks * tiles + kv_heads + 5  [+ heads * (head_dim + 3) + 6, the unpack]
```

| SmolVLA call (15 / 5 heads, `head_dim` 64) | `hpr` | `gqa_scores` | `gqa_attn_v` |
|---|---|---|---|
| prefix, `lq` 241, `lk` 241 | 1 | 477,925 | 468,579 |
| expert self, `lq` 50, `lk` 291, unpacked | 1 | 289,080 | 283,269 |
| expert self, `lq` 50, `lk` 291 | 2 | 195,131 | 189,839 |
| expert cross, `lq` 50, `lk` 241 (formula, not run) | 2 | about 161,700 | about 157,200 |
| `lq` 32, `lk` 241 unpacked | 1 | 239,580 | 234,309 |
| `lq` 32, `lk` 241 | 3 | 83,672 | 79,104 |

The prefix runs at 98.3 percent of the MULT floor and 99.6 percent of the LOAD
floor. Packing at `lq` 50 is 1.49 times faster, at `lq` 32 about 2.9 times;
it does not change the prefix (`lq` 241 has no free lanes). What stays idle at
`lq` 50 is the 28 lanes past `width` (100 of 128 used) and the empty slot of
each group's last unit. Tolerance tiers: `FP32_ORDER` for `gqa_scores` (a
`head_dim`-term dot product plus 0 or -1e30), `FP32_LONG` for `gqa_attn_v` (an
`lk`-term sum, up to 291 keys in the model).

## `conv1d_tm` and `conv_transpose1d_tm`

```
y[t, o] = b[o] + SUM_{i, kk} w[o, i, kk] * x[t * stride + kk - pad, i]       (conv1d_tm; zero padding)
```

DP3's temporal-UNet convolutions in the **time-major** layout: one row per
`(step, 128-channel tile)`, channels in the lanes. DP3 runs batch 1 with
`T` = 4 to 16 steps, so tokens in the lanes would leave over 87 percent of
every row idle. Run as `//kernels/convolutions/conv1d_tm` and
`//kernels/convolutions/conv_transpose1d_tm`.

Query: `conv1d cin=C cout=O t_in=T k=K stride=S pad=P` (`cin`, `cout` 1..4096,
`t_in` 1..512, `k` 1..7, `stride` 1..4, `pad < k`). `conv_transpose1d` takes
`cin`, `cout`, `t_in` only: kernel 4, stride 2, pad 1 are the op.

| Tensor | Shape | Layout |
|---|---|---|
| `x` (input) | `[t_in, cin]` | row `t * ceil(cin / 128) + it`, zero past `cin` |
| `w` (input) | torch's Conv1d `[cout, cin, k]` | **packed by the host once** (`conv1d_tm_weights`): row `(ot * k + kk) * cin + i` holds `w[ot * 128 + j, i, kk]` in lane `j` |
| `b` (input) | `[cout]` | `ceil(cout / 128)` rows, lane `o % 128` |
| `y` (output) | `[t_out, cout]` | row `t * ceil(cout / 128) + ot`, `t_out = (t_in + 2 * pad - k) // stride + 1`; lanes past `cout` are 0 |

`conv_transpose1d_tm` takes torch's ConvTranspose1d weight `[cin, cout, 4]`
(`conv_transpose1d_tm_weights`) and gives `t_out = 2 * t_in`. It splits the
output by parity into two stride-1, 2-tap convolutions on the same engine
(`y[2m] = b + W1 x[m] + W3 x[m-1]`, `y[2m+1] = b + W2 x[m] + W0 x[m+1]`); the
zero-stuffed form would spend half its MULTs on zeros.

**Mapping.** One output row accumulates in `R_ACC`, seeded with the bias row,
then one `MULT.RC.VE` per (tap in range, input channel): a host-packed weight
row (128 output channels) times the scalar `x[t', i]` read by element index.
Edge taps are clipped by run-time bounds, so there is no padded copy and no
wasted MULT. One binary serves DP3's k5 blocks, the k3 stride-2 downsample and
the 1x1 residual and final convs.

**Cost.** Both kernels are **LOAD-bound**: a weight row serves one output row
only (there is one accumulator, so weights are not reused across `t`), so the
floor is one weight row per MULT plus the x rows. They run within 0.03 to 0.3
percent of it at `cin >= 128`, with MULT about 99 percent busy; small `cin`
pays the per-step overhead (+2.3 percent at `cin` 26).

| Shape (cin to cout, T) | Cycles | Source |
|---|---|---|
| 512 to 512, T16, k5 | 152,985 | measured |
| 26 to 512, T16, k5 (first block) | 8,240 | measured |
| 2048 to 2048, T4, k5 (mid blocks) | 462,549 | measured |
| 512 to 512, T16, k3 stride 2 (downsample) | about 47,600 | cycle formula, not run |
| 512 to 1024, T8, k1 (residual) | about 33,300 | cycle formula, not run |
| `conv_transpose1d_tm` 512 to 512, T8 to 16 | about 62,200 | cycle formula, not run |

Each kernel's header gives the exact formula, which its test checks. Tolerance
tier: `FP32_LONG` for both (up to `k * cin` = 10,240 FP32 terms a lane for `conv1d_tm`).

## `groupnorm_mish_tm` and `groupnorm_mish`

```
mu_g, var_g = mean, biased variance over the cpg = channels / groups channels of group g and all T steps
z[c, t]     = (x[c, t] - mu_g) * rsqrt(var_g + eps) * gamma[c] + beta[c]
m           = mish(z) = z * tanh(softplus(z))                           (one ACTIVATE.EXACT mish)
y           = scale[c] * m + bias[c]    when film, else m               (scale, not 1 + scale)
```

The `Conv1dBlock` epilogue of the DP3 UNet (GroupNorm, then Mish), plus the
FiLM that the `ConditionalResidualBlock1D` applies afterwards. Two kernels
compute the same function in the two layouts: **`groupnorm_mish_tm`** (time-major,
`x` is `[T, channels]`, the one that follows `conv1d_tm`) and
**`groupnorm_mish`** (channel-major, `x` is `[channels, T]`). Run as
`//kernels/normalize/groupnorm_mish_tm` and `//kernels/normalize/groupnorm_mish`.

Query: `groupnorm_mish_tm channels=C T=T groups=G film=true` (and the same for
`groupnorm_mish`).

| Parameter | `groupnorm_mish_tm` | `groupnorm_mish` |
|---|---|---|
| `channels` | 1..4096, a multiple of `groups` | 1..4096, a multiple of `groups` |
| `T` | 1..32767 (rows; `H * W` for a pixel-major 2-D map) | 1..128 (in the lanes) |
| `groups` | 1..64 | 1..64 |
| `eps` | float, default `1e-5` as FP32 holds it | the same |
| `film` | bool, default false; a run-time branch, the same binary | the same |
| `act` | 0 none, 1 relu, 2 mish (default), 3 silu, 4 gelu (exact erf GELU, Gato's GN -> GELU); a run-time branch, same cycles | mish only |

| Tensor | `groupnorm_mish_tm` | `groupnorm_mish` |
|---|---|---|
| `x` (input), `y` (output) | `[T, channels]`, row `t * tiles + j`, channels in the lanes, zero past `channels` | `[channels, T]`, **one channel per row**, row `c`, steps in lanes `0..T-1`, zero past `T` |
| `gamma`, `beta` | `[channels]`, `ceil(channels / 128)` rows, channel `c` in lane `c % 128` of row `c // 128` | the same |
| `scale`, `bias` | the FiLM vectors, same layout | the same |

`scale` and `bias` are **always passed**, and ignored when `film` is false: the
film branch reads their CRs and one binary needs them bound in every case.
Computing them is `gemv_act`'s job (the cond encoder, below): its output rows
for batch 1 are in exactly this layout, so a slice of them is passed as `scale`
and `bias` in place (in DP3's split the first `C` outputs are the scale and the
next `C` the bias).

**Method.** Both kernels compute `z = x * A + B` with per-channel vectors
`A = gamma * inv_g` and `B = beta - gamma * mu_g * inv_g`, built once per call,
so the elementwise loop is pure vector times vector. The group statistics
are one-pass sums of `x` and `x^2`: channel-major takes one AGG per channel row
(`x` into lane `g`, `x^2` into lane `64 + g`, hence `groups <= 64`); time-major
sums down the `T` rows, then AGG-sums each (group x tile) segment selected by
host-generated lane masks (`masks.py`). The `mish` is one `ACTIVATE.EXACT`
store; the earlier `softplus -> tanh -> multiply` chain through scratch rows is
gone.

**Cost.** The floor is MULT words per channel row: 4 plain (2 for the statistics,
2 for `z`, with `mish` the store of the second) and 6 with FiLM (`m` goes
through memory once, then `scale * m + bias` is two more products).

| Shape (channels x T, groups 8) | `groupnorm_mish_tm` plain / FiLM | `groupnorm_mish` plain / FiLM |
|---|---|---|
| 512 x 16 | 377 / 512 | 2142 / 3182 |
| 1024 x 8 | 397 / 536 | 4218 / 6298 |
| 2048 x 4 | 469 / 616 | 8386 / 12546 |
| 4096 x 4 | 869 / - | 16722 / - |

(Before the native `mish` the same cases were 577 / 710 time-major and 5201 /
5749 channel-major at 512 x 16: 1.5 times and 2.4 times faster plain.)
Channel-major costs about 4 (plain) or 6 (FiLM) cycles a channel plus the
per-segment and per-block words, and each of those rows holds one channel in
only `T` lanes; time-major costs 5.9 to 7.3 (plain) or 8.0 to 9.6 (FiLM) cycles
per row of its `T * tiles` rows, and is 5.7 times faster at 512 x 16: the
right one for DP3.
Time-major is least efficient at `T = 4`: the per-tile and per-segment words of
the group walks (about 9 a tile and 7 a segment) are what dominate, and at
2048 x 4 the MULT floor is 256 of 469 cycles plain (384 of 616 with FiLM). MULT
is busy 97 to 99 percent in the channel-major run. Tolerance tier:
`TRANSCENDENT` (`mish` over an `rsqrt` chain).

## `gemv_act`

```
y[b, o] = act_out( bias[o] + SUM_i w[o, i] * act_in( x[b, i] ) )        act in { none, relu, mish }
```

The DP3 linears that are not convolutions: the diffusion step encoder
(Linear 128 to 512 with Mish, Linear 512 to 128), the 12 FiLM cond encoders
(`Mish(cond[384])`, Linear 384 to `2C`), the obs encoder's `state_mlp` and
`final_projection` at batch 2. `act_in` and `act_out` are each chosen at run
time through `CR7` (0 none, 1 relu, 2 mish), so one binary serves every shape
and every activation pair. Run as `//kernels/linear/gemv_act`.

Query: `linear_act batch=B in_features=I out_features=O act_in=A act_out=A`
(`batch` 1..64, `in_features` 1..4096, `out_features` 1..32768).

| Tensor | Shape | Layout |
|---|---|---|
| `x` (input) | `[batch, in]` | **features in the lanes**: row `b * ceil(in / 128) + it`, zero past `in` |
| `w` (input) | torch's Linear `[out, in]` | **packed by the host once** (`gemv_weights`): row `ot * in + i` holds `w[ot * 128 + j, i]` in lane `j`; one spare row after it |
| `b` (input) | `[out]` | `ceil(out / 128)` rows, lane `o % 128` |
| `y` (output) | `[batch, out]` | row `b * ceil(out / 128) + ot`; lanes past `out` hold `act_out(0)` = 0 |

**Concatenating the cond encoders.** All 12 FiLM cond encoders read the same
`mish(cond)`, so `concat_linears(weights, biases)` in `kernels/linear/gemv_act/pack.py`
stacks them into one weight `[sum out_k, 384]`, one call, and returns each
linear's `(first_row, rows)` span inside a batch row of `y`. Every `out_k` must
be a multiple of 128 (DP3's `2C` = 1024, 2048, 4096), so a consumer reads its
slice of `y` in place as whole rows, with no copy. The 12-encoder call has
`out` = 28,672.

**Cost.** One accumulator means a weight row serves one `(b, output tile)`
only, so batch above 1 cannot reuse it. The kernel is at the LOAD floor (one
weight row per MAC), about 1 percent over the MULT floor at `in % 128 = 0`.
Utilization (`batch * in * out / (cycles * 128)`) is high when `out` fills the
lanes and low when it does not:

| Layer | Cycles | Utilization |
|---|---|---|
| cond encoder 384 to 1024, Mish / none | 3,120 | 98.5% |
| cond encoder 384 to 2048 | 6,224 | 98.7% |
| cond encoder 384 to 4096 | 12,432 | 98.8% |
| all 12 cond encoders, one call (384 to 28,672) | 86,928 | 99.0% |
| step encoder 128 to 512, none / Mish | 532 | 96.2% |
| step encoder 512 to 128 | 533 | 96.1% |
| `state_mlp` 24 to 64, ReLU (batch 2) | 67 | 35.8% |
| `state_mlp` 64 to 64 (batch 2) | 146 | 43.8% |
| `final_projection` 256 to 64 (batch 2) | 536 | 47.8% |

The batch-2 rows are a handful of cycles and lane-bound: `out` = 64 fills half
the lanes. Tolerance tier: `FP32_LONG` (up to 4096 FP32 terms a lane, then `mish`); the
cycle count is checked exactly by `test_gemv_act`.

## `pointnet_layer` and `maxpool_points`

```
y[o, p] = relu( gamma[o] * (z[o, p] - mu[p]) * rsqrt(var[p] + eps) + beta[o] ),   z = W x + b      (pointnet_layer)
y[f, c] = max over the points p of frame f of x[c, p]                                              (maxpool_points)
```

DP3's `PointNetEncoderXYZ`: three per-point layers (Linear, LayerNorm over the
output channels, ReLU) of widths 3 to 64 to 128 to 256, then `torch.max` over
the points of each frame. Run as `//kernels/linear/pointnet_layer` and
`//kernels/pooling/maxpool_points`; `kernels/linear/test_pointnet_chain.py` runs the
three layers and the pool on one chain, with each step's output resident as the
next one's input, against the torch module in float64 (two frames, 512 and 100
points).

Query: `linear_layernorm_relu cin=I cout=O points=P` (`cin` 1..255, `cout`
1..4096, `points` 1..65536) and `maxpool_points channels=C frames=F points=P`.

| Tensor | Shape | Layout |
|---|---|---|
| `x` (input of the first layer) | `[cin, points]` | **channel-major**, points in the lanes, frame-major: row `i * tiles + t`; each frame starts on a 128-point tile |
| `wb` (input) | `[cout, cin + 1]`, the weight with the bias as its last column | **packed by the host once** (`ln_centred_weights`): 2 rows per output channel, **centred over the outputs** |
| `gb` (input) | `[2, cout]` | `[gamma; beta]`, one row per 64 channels (`gamma_beta_pairs`) |
| `y` (output) | `[cout, points]` | row `o * tiles + t`; the next layer's `x` |
| `y` of `maxpool_points` | `[frames, channels]` | **features-in-lanes**: row `f * ceil(channels / 128) + c // 128`, the `[batch, features]` input of `gemv_act` |

**Centred weights.** LayerNorm removes the per-point mean, and that mean is
linear in `x`, so the host centres `[W | b]` over the output channels before
packing and the kernel computes `c = z - mu` directly. There is no mean pass
and no `E[z^2] - mu^2` cancellation: the variance is the mean of `c^2`.
`cin + 1 <= 256` (the weights live in `R0` and `R1`).

**`maxpool_points`** sends each `(channel, frame)` tile through the multiplier
(times 1.0) into `AGG.MAX`, which reduces a frame's valid lanes into one lane
of a 128-channel block, so max is exact. The lanes past a frame's points (a
frame starts on a tile) are never read, and may hold anything. A frame's
points fill `ceil(points / 128)` tiles.

**Cost.** `pointnet_layer` needs `cin + 5` MULT words per output row (the MACs,
the bias, one square and three for the normalize); `x` is re-read once per
output channel, which costs nothing because the LOAD slot has one load per MAC
word to give. `maxpool_points` needs one word per `(channel, tile)`:
`cycles = 3 + frames * (4 + 2 * blocks + channels * max(3, ftiles))`.

| Step (2 frames x 512 points) | Cycles | At the floor | Useful MACs |
|---|---|---|---|
| layer 3 to 64 | 4,359 | floor 4,096 | 35.2% |
| layer 64 to 128 | 71,135 | 99.3% | 92.1% |
| layer 128 to 256 | 273,279 | 99.7% | 95.9% |
| `maxpool_points` 256 channels | 2,067 | floor 2,048, 99.1% | |
| the encoder | 350,840 | | 93.8% |

The first layer is at its floor too, but the floor is 5 fixed words a row
against 3 MACs.
Tolerance tiers: `FP32_LONG` for `pointnet_layer`, `EXACT` for `maxpool_points`.

## Chaining notes

- **Hand-overs that need no kernel between them** (token-major SmolVLA):
  `gemm_tm` fused q, k, v to `rope_tm` (in place) and to `attn_scores_tm`
  (q slice); `gemm_tm` `cm_out` to `attn_scores_tm` / `attn_v_tm` (K^T, V^T);
  `attn_scores_tm` to `attn_softmax_tm` to `attn_v_tm` (resident); `attn_v_tm`
  to the `o_proj` `gemm_tm`; the gate / up `gemm_tm` to the gated down_proj
  `gemm_tm`; `gemv_act` to `layernorm_rows`. Channel-major: `rope` to `gqa_scores`
  (Q); `gqa_attn_v` to the output projection (O, channel-major); `conv1d_tm`
  to `groupnorm_mish_tm` and back; `gemv_act` (batch 1) to `groupnorm_mish_tm`'s
  `scale` / `bias`; `pointnet_layer` to the next `pointnet_layer` and to
  `maxpool_points`; `maxpool_points` to `gemv_act`.
- **Hand-overs that go through the host today**: `rope` to K (key-major) of
  `gqa_scores`; `gqa_scores` to the softmax and to `gqa_attn_v` (the softmax
  kernels pin their regions to fixed rows, so a resident hand-over is refused;
  `test_gqa_chain.py` reads the scores back and passes the probabilities in);
  point-encoder to UNet (channel-major to time-major).
- **Every weight is packed on the host once** (`gemm_weights` and
  `concat_gate_up` for `gemm_tm`, with `diag(w)` of each RMSNorm folded in,
  `conv1d_tm_weights`,
  `conv_transpose1d_tm_weights`, `gemv_weights` / `concat_linears`,
  `ln_centred_weights`, `gamma_beta_pairs`); the constants of RMSNorm, RoPE and
  FiLM are likewise host inputs.

## Known limits and future work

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
- **No layout kernel.** K for `gqa_scores` and the point-encoder to UNet
  crossing have no kernel here.
- **KV-cache append.** The expert's even layers attend over the 241 prefix
  keys plus their own 50. `gemm_tm`'s `cm_out` writes the 50 new keys straight
  into key positions 241..290 of the 291-key cache region (`cache_keys`,
  `key_offset`, `cache_write`; any offset, not tile-aligned; the prefix keys
  are stored back bit-unchanged through a per-key-tile mask): 101,145 cycles
  for 720 to 320 at 50 tokens, 2.9 percent over a plain `cm_out`
  (`gemm_tm/test_kv_cache.py`). No chain test runs it into the attention
  kernels yet.
  The appended keys still need RoPE (positions 241..290) and the prefix keys
  must not be rotated twice: run the channel-major `rope` over all three key
  tiles of the cache with host cos / sin tables that hold cos = 1, sin = 0 at
  the prefix positions (`x * 1 - y * 0` returns `x` exactly in FP32), 1,925
  cycles a layer. The cross-attention layers re-project the cached K without
  RoPE, as SmolVLA does.
- **Expert self-attention is capped at 76 percent lanes.** 291 keys fill 3
  key tiles of 128 lanes (`291 / 384`); `attn_scores_tm` runs at 72 percent
  there, the lowest row of the SmolVLA table.
- **The SmolVLA token-major attention kernels require `head_dim` 64** (a `choices =
  [64]` parameter); other head dims run on `attn_scores_hd` / `attn_v_hd` (see
  [General kernels](#general-kernels-for-other-physical-ai-models)). `heads` is at most 32,
  `lq` at most 2048 and `lk` at most 4096.
- **Very negative scores.** A fully masked row softmaxes to uniform, as
  torch's `finfo.min` fill does. The max is taken over the real lanes only, so
  rows of very negative real scores next to masked keys are exact up to FP32
  rounding of `c * s - c * max` (about 6e-5 relative at |s| = 1e4; the
  softmax's `very_negative` case checks it against torch).
- **Next optimisation targets, by absolute cycle gap to SOL** (per action
  chunk): SigLIP attention about 15 M (the softmax's 4 words a row-tile; a
  max or sum fusion into the neighbouring kernels does not fit the ISA, since
  AGG reduces only the MULT result), SigLIP MLP about 12 M, expert
  self-attention about 7 M (291 keys fill 76 percent of 3 key tiles), SigLIP
  q / k / v about 5 M.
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

## `layernorm_rows`

LayerNorm over the features, with the features in the lanes: `x` and `y` are
`["batch", "features"]` (`T = ceil(features / 128)` rows a sample, row
`b * T + j`), the layout `gemv_act` writes, so its output feeds this kernel in
place. `y = (x - mu) * rsqrt(var + eps) * gamma + beta`, then an
activation `act` (CR14.H, a run-time choice: 0 none, 1 relu, 2 mish, 3 silu,
the codes of `groupnorm_mish_tm`; TD-MPC2's LN -> Mish, HPT's LN -> SiLU). The
variance is two-pass, `mean((x - mu)^2)`, not `E[x^2] - mu^2`; `eps * features`
seeds the reduction and `sqrt(features)` is folded into `gamma` once a call.
none / relu store through `ACTIVATE.QUANTIZE`; mish / silu through
`ACTIVATE.EXACT` (emulator-only). `features` goes up to 32768.

Cycles = `batch * (7T + 3) + T + 8` (one fewer at `T = 1`); the LOAD and MULT
floors are both `7T + 2` a sample.

| Shape | Use | Cycles | Per sample |
|---|---|---|---|
| batch 2, features 64 | DP3 `final_projection` | 28 | 14.0 (setup-bound) |
| batch 1024, features 768 | SigLIP-style token-major LN-768 | 46,094 | 45.0 |
| batch 16, features 4096 | | 3,672 | 229.5 |
| batch 512, features 512, mish | TD-MPC2 latent MLP | 15,884 | 31.0 |
| batch 1, features 28672 | OpenVLA-OFT action head | 1,803 | |

The chain test `kernels/normalize/test_layernorm_rows_chain.py` runs
`gemv_act` into `layernorm_rows` against torch `Linear` + `LayerNorm` (+ ReLU,
+ Mish).

## General kernels for other Physical-AI models

SmolVLA and DP3 were the first two models. The kernels below cover the rest of
the common robot-policy set with the same rules: FP32, token-major rows with
the features in the lanes (`gemm_tm`'s layout), one binary a kernel, every
shape a CR, a torch float64 reference and a pinned `expected_cycles` in the
kernel's test. The dimensions are the models' own configs. SmolVLA keeps
`attn_scores_tm` / `attn_v_tm` (two heads a row, `head_dim` 64): no regression.

### Model to kernel coverage

| Model | Pieces and the kernel that runs them |
|---|---|
| pi0, pi0.5 | SigLIP so400m (16 x 72) on `attn_scores_hd` / `attn_v_hd`; Gemma 2B and the 300M expert (8 heads, 1 KV head, `head_dim` 256, MQA) on the same pair, `rope_tm` at 256, GeGLU on `gemm_tm` `gate_act` = `gelu_tanh`. pi0.5 adaRMS: `rmsnorm_rows` `modulate` and `gated_residual_rows` |
| pi0-FAST | Gemma 2B as above; decode is `lq` = 1 |
| OpenVLA, OFT, MiniVLA | SigLIP (72) and DINOv2-L (64); Llama-2 7B (32 x 128, `rope_tm` at 128, SwiGLU); MiniVLA's Qwen2.5-0.5B (14 / 2 heads, 64); the projector and DINOv2 MLP use `act_out` = `gelu` (erf) |
| SpatialVLA | Gemma-2 2B (8 / 4 heads, 256) with the attention logit softcap 50, GeGLU tanh |
| RDT | 32 x 64 attention incl. the 4374-key image cross-attention; QK-norm on `rmsnorm_heads_tm` |
| GR00T N1.5 | Qwen3-1.7B (16 / 8 heads, 128) with QK-norm as `rmsnorm_rows` over `[tokens * H, 128]`; the DiT (32 x 48, 49 tokens) on the `_hd` pair |
| DreamerV3, recurrent world models | `conv2d_tm` encoder (k 4 s2 p1, SiLU), `gemm_tm` gate GEMM, `layernorm_rows`, `rnn_cell_tm`, `softmax_groups_tm` for the 32 x 32 categoricals; TD-MPC2's SimNorm (groups of 8) |
| ResNet-18 (ACT, Diffusion Policy, HPT), EfficientNet-B3 (RT-1) | `conv2d_tm` (stem, 3x3 blocks, 1x1 s2 shortcuts, BN folded on the host), `dwconv2d_tm` for the MBConv depthwise layers |

Per-head QK-norm by head_dim: 64 is `rmsnorm_heads_tm`; 128 and 256 need no
kernel of their own (`[tokens, heads * D]` is `rmsnorm_rows`' `[tokens *
heads, D]`, `features` = D); K^T is normalised by the channel-major `rmsnorm`
per KV head.

### `gemm_tm`: gate activation and output activations

The gated input `silu(g) * u` became `act(g) * u`, `gate_act` = `silu`
(default, cycle count unchanged), `gelu_tanh`, `gelu` (erf) or `relu`, chosen at
run time (CR14.H). A non-silu gate costs `4 + gate_act` words a call. `act_out`
gained `gelu` (erf) and `relu6`. Gemma 2B `down_proj` 16384 to 2048 with a
`gelu_tanh` gate: 264,611 cycles a token (99.1% of SOL).

### `attn_scores_hd` and `attn_v_hd`

Token-major attention for `head_dim` 48, 64, 72, 96, 128 or 256; `heads` and
`kv_heads` up to 64 with `heads % kv_heads == 0` (MHA, GQA, MQA); `lq` 1..2048
(1 is decode); `lk` up to 8192; an optional mask and a Gemma-2 softcap. They
share `attn_softmax_tm` with SmolVLA's pair, so the call is scores, softmax,
P.V.

- **Layout.** `q` `["lq", "128 * tq"]` token-major, heads contiguous at stride
  `D` (what `gemm_tm` emits; a head may straddle two row tiles, which is how
  72 runs natively). `k` and `v` are channel-major `["kv_heads * D", "lk"]`,
  row `(D g + c) T + kt` with `T = ceil(lk / 128)`, `g = h // group`. The
  scores `s` use `attn_scores_tm`'s pair-interleaved rows, so the softmax reads
  them unchanged. `o` is token-major `["lq", "heads * D"]`, what `o_proj` reads.
  A `D` = 256 head is two virtual heads of 128 channels in `attn_v_hd`.
- **CRs.** Scores: q CR2, k CR3, m CR4, s CR5, qs CR6, `softcap_inv` CR14 (1 /
  cap, 0.0 = off); `T - 1`, `lq`, `D - 1`, `tq - 1`, `D T`, `T`, `2 T`, `group`
  are packed halves in CR7 to CR10. P.V: e CR2, v CR3, o CR4, staging CR5, rv
  CR6, the rest packed in CR7 to CR14.
- **Softcap.** The scores store `tanh(q k * scale / cap)` and the softmax's
  `exp2_scale` carries `cap * log2(e)`; the mask is added after the cap, as
  Gemma-2 does.
- **Cycles.** Scores about `heads lq (2 + T (D + masked)) + lq tq (softcap) +
  12 heads`; P.V about `hv lq ((w + 1) T + 3) + lq (3 hv + 2 to + 5)`, `w` =
  min(D, 128), `hv` the virtual heads (the tests pin the exact counts). The
  ceiling is the key-lane fill `lk / (128 T)`.

Cycles for one layer's call (scores + softmax + P.V) at model shapes, from the
pinned formulas (`test_attn_tm_models_chain.py::test_model_table`):

| Call | Cycles | Utilization |
|---|---|---|
| SigLIP so400m 224 px, 16 x 72, 256 keys (pi0, OpenVLA) | 1,264,651 | 93.3% |
| SigLIP so400m 27 x 27, 729 keys (RDT image encoder) | 10,552,911 | 90.6% |
| DINOv2-L, 16 x 64, 261 keys (OpenVLA) | 1,711,036 | 63.7% |
| Llama-2 7B prefill, 32 x 128, 280 keys | 7,145,025 | 70.2% |
| Llama-2 7B decode, `lq` 1, 300 keys | 27,134 | 70.8% |
| Gemma 2B prefix, 8 / 1 x 256, 816 keys (pi0) | 23,853,486 | 89.3% |
| Gemma 300M suffix (pi0) | 1,491,429 | 94.9% |
| Gemma 2B decode (pi0-FAST) | 34,071 | 95.6% |
| Gemma-2 2B, 8 / 4 x 256, softcap (SpatialVLA) | 3,806,681 | 75.7% |
| Qwen2.5-0.5B prefill (MiniVLA) | 1,733,327 | 72.7% |
| Qwen3-1.7B prefill (GR00T) | 3,828,669 | 75.2% |
| RDT image cross, 32 x 64, 67 queries x 4374 keys | 10,083,980 | 93.0% |
| RDT self, 67 tokens | 308,236 | 46.6% |
| GR00T DiT self, 32 x 48, 49 tokens | 175,166 | 32.9% |
| CogACT DiT-S, 17 tokens | 14,398 | 12.0% |
| Octo-base, 12 x 64, about 660 tokens | 6,452,704 | 81.0% |

The rows under 80% are key-lane fill (`lk` 280 uses 280 of 384 lanes) or very
short sequences (49 or 17 keys fill under half of one 128-lane tile).

### `rope_tm` at `head_dim` 256, `rmsnorm_rows` `modulate`, `gated_residual_rows`

- **`rope_tm`, `head_dim` 256 (Gemma).** A row pairing (the partner at d +- 128)
  instead of the lane shift: 2 MULT a row, cycles `2 rows tokens + 5`. Gemma q,
  8 x 256 at 816 tokens: 26,117 cycles. `head_dim` 128 (Llama-2, Qwen3) takes
  the shift path with h = 64 (`3 rows tokens + 4`). CR7 and CR10 are now
  halves: an in-place call programs them as halves.
- **`rmsnorm_rows`, `modulate` = 1 (pi0.5 adaRMS).** `y = n * (1 + scale) +
  shift` with per-step vectors `ws = [1 + scale | shift]`; cycles `4 tokens T +
  G (T + 6) + 6` (`G` the groups). 50 x 1024: 1,620 cycles.
- **`gated_residual_rows` (new).** `out = r + gate * y`, openpi's gated
  residual; `y`, `r`, `out` are `["tokens", "features"]`, `gate` is
  `["features"]`, and `out` may be bound to `r`'s table (in place). Cycles
  `T (2 tokens + 1) + 3`: 50 x 1024 is 811. Doing it as a `gemm_tm` gate would
  cost the same 2 MULT an output row and would fold the gate into W each step.
- **`rmsnorm_heads_tm` (new).** Per-head RMSNorm of token-major q or k,
  `head_dim` 64, heads even, learned weight (RDT). A prefix-only `AGG.SUM`
  means the second head of a row is squared through an R_CYCLIC window at
  element 64. Cycles `5 rows + 4 groups + 8`, `rows = tokens * heads / 2`,
  groups of 64 rows.

### `conv2d_tm` and `dwconv2d_tm`

The 2-D lift of `conv1d_tm`, pixel-major, channels in the lanes (the
token-major layout, so the output feeds `layernorm_rows`, `gemm_tm` and the
attention kernels with no layout kernel). Kernel 1..7 (rectangular), stride
1..4, `ph < kh`, `pw < kw`, `cin` 1..128, a multiple of 128, or any with
`kw = 1` (a part-filled last input tile, EfficientNet's 1x1 convs), `cout` any,
`act` none / ReLU / SiLU, optional residual seed. Image edges are clipped at run
time: no padded copy, no wasted MULT. Eval-mode BatchNorm folds into `w` and
`b` on the host (`pack.fold_batchnorm`).

- **Layout.** `x` `["h_in", "w_in", "cin"]`, row `(h * w_in + w) * ct_in + it`.
  `wb` `["cout", "cin kh kw + 1"]`: per output tile the bias row, then one row
  per `(dh, dw, i)`. `r` and `y` `["h_out", "w_out", "cout"]`, row `p * ct_out
  + ot`.
- **CRs.** CR2 x, CR3 wb, CR4 r (a 1-row placeholder without a residual), CR5
  y, CR6 to CR14 the window bounds as packed halves (pitch, steps, start, tile
  counts), CR15 the mode (`act` + 3 * residual).
- **Mapping.** One output row in the one R_ACC: the bias and residual seeds,
  then a MULT per (tap in range, input channel); a weight row serves one
  output row, so LOAD binds.
- **Cycles.** Per output row of a pass `nkh nkw (cin + ct_in) + 2 nkh + 5` plus
  the clip loops (`1 + n` words a clipped side), per image row 3 (+1 when the
  bottom is clipped), 3 a pass, `4 + mode` once; `nkh x nkw` are the taps in
  range. `test_conv2d_tm.py` pins it exactly. Measured: 64 to 64 3x3 on 6x6 plus
  residual 17,098 and on 8x8 32,244; 128 to 128 3x3 on 6x6 33,479; the 7x7 s2
  stem (`cin` 3) on 16x16 11,399.
- **Utilization** is MACs / (128 cycles) = the MULT-busy fraction times the
  output lane fill `cout / (128 ct_out)`. ResNet-18 at 224 (ACT, Diffusion
  Policy, HPT): 18.8 M cycles, about 70% overall. Layers with `cin`, `cout` of
  128 or more run 97 to 99%; 64-channel stages fill half the lanes (about 48%);
  the `cin` = 3 stem 34% (half the lanes and an x-row word a tap against 3
  MACs). Channels in the lanes beat pixels in the lanes from 128 channels on
  (98 to 99% against 73 to 83%; 18% at 7x7 maps).

`dwconv2d_tm` is the depthwise form for MBConv (EfficientNet-B3 in RT-1):
`channels`, `kh`, `kw`, stride, padding and `act` like `conv2d_tm`, `wb`
`["channels", "kh kw + 1"]`, one binary. A tap is a lane-wise `MULT.RC.VV`, no
reduction, but LOAD needs two rows a tap (the weight and the x row), so MULT is
busy at most 50%. Cycles per output row `2 nkh nkw + 2 nkh + 4` plus the same
clip and row terms, `4 + act` once (pinned by `test_dwconv2d_tm.py`). At full
lane fill that is 29 words for 9 MACs at 3x3 (31%) and 82% of the floor's rate
at 5x5; the lane fill `channels / (128 CT)` multiplies it, which gives the
depthwise layers of EfficientNet-B3 (300x300) 10% to 45%: 10% at 40 channels,
24-30% at 144-576 channels, 38-45% at 816-1392 channels with 5x5 taps.

### `rnn_cell_tm` and `softmax_groups_tm`

- **`rnn_cell_tm`** is the elementwise step after one `gemm_tm` gate GEMM on
  `[x | h]`: LSTM (`lstm`), PyTorch GRU (default, 4 gates: the `r * (h W_hn)`
  term needs its own pre-activation) and DreamerV3's RSSM GRU (`dreamer`,
  `update_bias` = -1, 3 gates; its 2023 LayerNorm runs as `layernorm_rows`
  between). Units in the lanes, `ht = ceil(hidden / 128)`, `tiles = batch ht`.
  The gate rows are tile-interleaved (row `ng u + q` is gate `q` of tile `u`)
  by a one-time host permutation of the GEMM weight (`reference.gate_rows`).
  CRs: gates CR2, c or h CR3, `h_out` CR4, `c_out` CR5, act scratch CR6, ones
  CR7, `tiles - 1` CR8, `lstm` CR9, `dreamer` CR10, `update_bias` CR11.
  Cycles `10 T + 11` (LSTM), `8 T + 10` (GRU), `7 T + 10` (DreamerV3), `T` =
  tiles: at the LOAD floor (10 / 8 / 7 words a 128-lane tile) and the GEMM is
  over 98% of a step. Batch 16, hidden 512 (`T` = 64): 651 / 522 / 458.
- **`softmax_groups_tm`** is a softmax over contiguous groups of `G` = 8, 16,
  32, 64 or 128 lanes with the DreamerV3 unimix, `y = (1 - u) softmax_G(x) +
  u / G`, `exp2_scale`, `mix_keep` = 1 / (1 - u) and `mix_floor` = u / G as
  CRs. The group max is exact. `G` >= 32 reduces with `AGG` and a mask
  broadcast (`4 n + 2` words a tile, `n = 128 / G`); `G` = 8 and 16 an XOR
  butterfly over shifted R_CYCLIC windows (`6 L + 4` words a tile, `L = log2
  G`). Cycles (`T` tiles): AGG `3 + log2 n + 9 B + floor(T / G) + T (4 n + 2) +
  1`, `B = ceil(T / G)`; XOR `8 + (4 L + 7) B + floor(T / 64) + T (6 L + 4)`,
  `B = ceil(T / 64)`. Measured: DreamerV3 z (16 envs, 32 x 32) 2,350; TD-MPC2
  SimNorm 563 x 512, `G` 8, 50,271. The family chain test
  `kernels/elementwise/test_rnn_chain.py` runs `gemm_tm`, `layernorm_rows` and
  the cell against torch.

### ResNet and vision-encoder pieces

- **`conv2d_tm_c64`.** `conv2d_tm` for `cin` <= 64, `cout` <= 128: `cout` <= 64
  packs two output pixels a row (layout P64: row `h * w2 + w // 2`, lanes
  `64 (w % 2) + c`, `w2` = ceil(W / 2)); `cout` > 64 writes one pixel a row.
  CRs are the `conv2d_tm` set plus the packing. Cycles pinned in its test
  (`6 + act + 3 residual` plus per-row and per-group words). ResNet-18 layer1
  3x3 64 to 64 at 19 x 19: 133,326 (72.6%; the ceiling is 75%).
- **`maxpool2d_tm`.** 3x3 stride 2 pad 1 on a pixel-major map; `channels` <= 64
  writes P64, 64 < `channels` <= 128 one pixel a row. CR2 x, CR3 y, CR4
  lanes mask, CR5..CR8 row strides, CR9..CR12 group and column bounds, CR13
  `g` - 1, CR15 DS | QF. Cycles `4 + h_out (groups 9 g + 4 + [groups > 1]) +
  [h_in odd, > 1]`, `groups` = ceil(w_out / g). 112 x 112 x 64: 28,508; the
  38 x 38 stem output of crop 76: 3,519.
- **`global_avgpool_tm`.** Mean over the pixels of `[H * W, C]`, one
  `[1, C]` row per 128 channels (the layout `gemm_tm` reads for one token).
  CR2 x, CR3 y, CR4 `1 / pixels`, CR5 tiles | pixels. Cycles `4 + tiles
  pixels`; 7 x 7 x 512: 200.
- **`channel_scale_rows`.** `out = gate(s) * x` per channel, `gate` none or
  sigmoid (the excite of squeeze-excite). CR2 x, CR3 s, CR4 gate table, CR5 out,
  CR6..CR9 tile and row counts and the gate, CR15 DS | QF. Cycles `3 + tiles (rows + 2)`; 28 x 28 x 384: 2,361.
- **`spatial_softmax_tm`.** robomimic's keypoint layer: per channel, softmax
  over the `N = H * W` pixels (2 <= N <= 128), then E[x] and E[y] as rows
  `[2, C]`. CR2 x, CR3 y, CR4 pixel positions, CR5 scratch, CR6 tiles | N, CR7 `log2(e) /
  temperature`, CR15 DS | QF. Cycles `6 + tiles (6 H W + 5)`; 32 keypoints on
  3 x 3: 65.

### New modes of existing kernels

- **`groupnorm_mish_tm` `act`, `T`, `w64`.** `act` is none, relu, mish, silu or gelu
  (CR12.H, a run-time branch, same cycles). `T` is time steps or the pixels
  `H * W` of a pixel-major map (GroupNorm-2D). `w64` = W > 0 reads P64 in place:
  the 2C-lane, `T = H * ceil(W / 2)` run, plus `2 H + 5` words for an odd W. One
  tile, no FiLM, T >= 2: `48 + 4 T + 7 G`. Layer1 of crop 76 (19 x 19 x 64,
  G 4): 879; the stem GroupNorm + ReLU (38 x 38, G 4): 5,852.
- **`gated_residual_rows` `act`.** `out = act(r + gate y)`, `act` 0 or relu
  (CR10); the cycle count is unchanged, `T (2 tokens + 1) + 3`. ResNet's block
  exit is gate = 1, relu: 56 x 56 x 64 on P64 (1,568 rows, 128 lanes) is
  3,140 cycles. pi0's flow Euler update `x += dt v` is gate = dt over 50 x 32:
  104 cycles.

### Later additions: new kernels and modes

Same rules as above (FP32, one binary a kernel, shapes in CRs, exact cycle
formula pinned in the kernel's test). Formulas are the `.asm` header's;
"headline" is the model number from the pinned formulas.

| Kernel or mode | What it does | Cycles | Headline |
|---|---|---|---|
| `conv2d_tm_c3` (op `conv2d_stem`) | 7x7 s2 3 to 64 stem (`cin` <= 16, `cout` <= 64, act none / relu / silu: also the YOLO 3x3 s2 stems) on host pair patches; two output pixels an accumulator row, P64 output, every word a MULT | `4 + pairs (nl + 1)`, `pairs = h_out ceil(w_out / 2)`, stem `nl` = 189 | 95 words a pixel, **77.4%** (ceiling 77.8%) against `gemm_tm`'s 55.3% (133 words) |
| `conv2d_tm`, `cin` tail (`kw` = 1) | any `cin` for 1x1 convs: a part-filled last input tile costs no padded MAC; MBConv pointwise also runs on `gemm_tm` | the `conv2d_tm` formula, tail tile shortened | 35 RT-1 / Octo / Dreamer convs with `cin` 144, 192, 288, 576, 816, 1392 no longer refused |
| `rmsnorm_rows` `act` | none / relu / mish / silu after the weighted norm (weight mode only; `weight = 0` and `modulate` take `act` 0) | unchanged for every `act` (branch slots were empty) | DreamerV3 norm to SiLU |
| `layernorm_rows` `act` 0..4 | none / relu / mish / silu / **exact erf GELU** (4) | unchanged for every `act` | TD-MPC2 (mish), HPT, Gato |
| `groupnorm_mish_tm` `act` 4 | exact erf GELU in the GroupNorm epilogue (also in the parameter table above) | unchanged | Gato's ResNet patch block |
| `dwconv2d_tm_c64` | depthwise 3x3 / 5x5, stride 1 / 2, on P64 (two pixels a row; a kernel row's x rows load once into R_CYCLIC, both pixels' taps are windows of that ring) | header formula; MULT busy `kwu / (n + kwu)` (50% at 3x3) | EfficientNet-B3 stage-1 depthwise (24 / 40 ch at 150x150) **2.78x** faster, 3% of RT-1's encoder |
| `maxpool2d_tm_ct` | 2x2 or 3x3 stride-2 max pool for `channels` up to 2048 in `ct` = ceil(C / 128) tiles | `2 + h_out (ct (k^2 w_out + 3 + [k = 3] (1 + [w_out > 1])) + 3) + [k = 3, h_in odd > 1]` | DreamerV3 encoder pools (96 / 144 / 192 ch, 64x64 to 8x8): 7,236 |
| `maxpool2d_cm_cps` | 3x3 stride-2 max pool (torch -inf padding) from a channel-major stem straight into `conv2d_cm_cps`'s column-phase-split layout: the host orders the stem's im2col patches so its 2h x 4w output is 8 sub-images (row phase x column phase mod 4) in the output's pitch-P frame, so every tap is a window at offset 0, -1, -P or -P-1; w <= 126 | `6 + kx + 18 c nbx + c (2 + kx)`, `nbx = ceil((h + 1) P / 128)`, `kx = nb - nbx` | BEVFormer-tiny ResNet-50 stem to layer1: 1,095,780 to 281,287 a camera (two conversions and `maxpool2d_tm` gone), -4.89 M over 6 cameras; `test_resnet50_stem_pool_cps_chain.py` |
| `gemm_tm` `cm_row`, pitched output | `cm_row`: 1-token K / V cache append (switches in automatically where cheaper, cache <= 255 key tiles); pitched: `y` and `r` rows at `t P + ot` | `cm_row`: `15 + c0 + 3 G (R + 1) + ct_out (in + ct_in + 1)`; pitch adds none | OpenVLA decode k / v 270k to 140k (about 13% of a decode step); DreamerV3 block-GRU outputs into one tensor. `out_pitch > 0` with `pitched = false` is not refused |
| `attn_scores_hd`, `attn_v_hd` `kv_tiles` | K^T / mask laid out for `Ts` >= `T` tiles; the host issues one call per query block and each computes only its visible key tiles | words unchanged, tiles cut | Octo attention **-24.6%**, causal 1024x1024 **-42.4%**. `attn_*_tm` has no `kv_tiles` yet |
| `attn_decode_hd` | one-query (`lq` = 1) decode attention in one call over the existing K^T / V^T cache: all heads, `D` any even 16..256, GQA / MQA, keys past `lk` cut by a DS tail, scale in `exp2_scale` | per head `3 + T D + (T = 1: 6, else 4 T + 1)` + P.V + tail 3 (exact form in the header) | 1.31x over the three-call sum at `lk` 16, 4 x 48 (locomotion), 1.14x Gato (`lk` 300), 1.06x OpenVLA |
| `attn_scores_hd`, `attn_v_hd`, `attn_decode_hd` `head_dim` 16 / 32 | any even `D` from 16 (the floor of 48 was only the parameter list; the loops run for any even `D` >= 6) | formulas unchanged | Gato attention (24 heads x 32) -32% against padding to 48; decode -30% |
| `conv2d_cm_smallcout` (op `conv2d_cm`) | few output channels: **pixels in the lanes** on zero-padded channel-major planes of pitch `P`; `acc` mode adds into `y_in` (3-D conv as depth-tap calls); `k` = 1 refused | `5 + (k > 3) + cout nb (4 + acc + k (cin k + 1) + 3 (k - 1) + ((k - 1) (P % 128)) // 128 + 3) + cout - 1` | DreamerV3 decoder 96 to 3 k5 at 64x64: 9.63M to **240,182** (2.4% to **95.9%**); PerAct 3x3x3 64 to 1 at 100^3: **14.1M**, 95.9% |
| `pwconv2d_cm` | pixels-in-lanes 1x1 conv for small-channel MBConv (`act`, residual seed); one binary | `5 + mode + cout (2 + nb (cin + 1 + res))`, `mode = act + 4 res` | 87% at 48x48, 96 to 98% at 150x150; NoMaD project 32 to 16 at 48x48: 92k to 11k |
| `patchify_tm` | on-chip ViT patchify from a pixel-major image: no host im2col (`P C` <= 127) | `4 + tokens (3 P + 4) + gh (2 + cl)` | 224 px, patch 14: 11,828 cycles, +1.3% on SigLIP's patch GEMM |

| `dwconv2d_cm` | pixels-in-lanes depthwise 3x3 / 5x5, stride 1, on `pwconv2d_cm`'s planes (expand, depthwise, project with no repack); bias, `act`; pad ring stored zero; k5 refused when the window spans more than 5 R_CYCLIC rows | `7 + hi + mode + C (1 + nb (k^2 + 1))`, `hi = (127 + kp P + kp) // 128`, `mode = act + 4 [k = 5]` | about 88% at 150x150, 81% at 48x48; RT-1 s1 40 ch: 226k to 72k; NoMaD s1 32 ch: 63.8k to 6.4k |

| `groupnorm_cm` | GroupNorm + `act` (0..4 as `groupnorm_mish_tm`) on cm planes; statistics over the real pixels only, pad ring stored zero; groups <= 64, a group may not straddle a 128-channel tile | `19 + act + 4 C nb + 3 C + 3 G + 16 ceil(C / 128)` (two passes, 2 MULT words a row each) | NoMaD stem to stage 2 GroupNorms 53.7k to 26.7k a frame |
| `se_cm` | squeeze-excite on cm planes: `pool` writes the channel means in `gemm_tm`'s one-token layout; `fold` scales the next `pwconv2d_cm`'s weight columns by `sigmoid(z)` (exact: the SE output feeds only the project); the two FCs run on `gemm_tm`; channels <= 255 | pool `4 + C (nb + 1) + 2 T + [T > 1]`; fold `13 + 2 cout + 5 [C > 128]` | RT-1 stages 1 and 2 SE 112.5k to 36.8k an image |
| `cm_tm_convert` | cm planes to token-major and back (direction in a CR), pad ring and pad lanes stored zero; cm to tm can decimate by 2; `MULT.RC.VE` picks an element, `AGG.SUM` places it: 1 word an element, the single-pass floor | about `C h_out w_out` (cm to tm), about `C (h w + 2 nb + 4 h)` (tm to cm); exact count in `walk.py` | RT-1 150x150, 40 channels: 902k / 966k; NoMaD 48x48, 32 channels: 74k / 85k |
| `cm_tm_convert_bf` | the same conversion, stride 1, as a butterfly transpose: each tile pads its channels to `C2` (the next power of 2, at least 8) and swaps row bit i with lane bit i in log2 `C2` stages of `2 C2` words on the padded plane; routed over `cm_tm_convert` (`cost = -1`); stride 2 stays on `cm_tm_convert`; the last tile needs 5 or more channels | about 0.13 to 0.20 cycles an element with every pass; exact count in `walk.py` | RT-1 150x150, 40 channels: 163k / 177k (was 902k / 966k); NoMaD 48x48, 32 channels: 9.3k / 11.9k |
| `cm_decimate` | cm plane to cm plane at stride 2 (`y[c, i, j] = x[c, 2i, 2j]`, torch's grid), output pad ring stored zero; after `dwconv2d_cm` stride 1 it gives the stride-2 depthwise with no layout change. Pass 1 halves each row stream with `ACC.STRIDE` into lanes 0-63 / 64-127; pass 2 builds each output row from a masked window; `w` <= 256, input pad >= 1 | about `2 ceil(C nb / 2) + C (4 h_out + spill + carry + 2 flushed + 4) + 15`; exact count in `walk.py` | RT-1 144 ch @150: 80k (about 0.1 cycles an output element; `cm_tm_convert` stride 2 about 1); RT-1 s2 stride-2 block 1.73 M to 1.23 M |
| `conv1d_tm_c64` | time-major Conv1d for `cout` <= 64: one accumulator row holds output steps t and t+1 (lanes 0-63 / 64-127), union tap rows `[w_d \| w_(d - stride)]` read `k + stride` taps a pair instead of `2k`; same x / y layouts as `conv1d_tm` (weights and bias packed by `pack.py`); routed over it (`cost = -1`, faster on every accepted shape); k 2 to 7, stride < k, `t_out` >= 2 | `7 + ... + SUM_p [ntaps (cin + ct_in) + 5 + edges]`, exact in the test | NoMaD UNet 64 -> 64 k5 T8: 2,266 to 1,336 (48% to 81%); 256 -> 64 k5 T4: 3,645 to 2,087 (86%); a UNet step 51,867 to 45,189 |
| `selective_scan_tm` | Mamba selective scan: `delta = softplus(dt)`, `h = exp2(delta a2) h + delta x B`, `y = C.h + D x`, channels in lanes, state state-major; `carry_in` / `carry_out` for prefill and decode on one binary; a zero start state takes `y(0)` from one `C.B` scalar; softplus is `ACTIVATE.EXACT` (FP32 emulator); `d_state` 2 to 63, B and C in one row | steady `4N + 5` words a token and 128-channel tile (load floor `4N + 4`); exact in the test | Mamba Policy UNet step 2,666 (estimate was 3,952); T4 di 256: 512 at 85% MULT; decode with carry, di 1024: 586 (90%) |
| `conv1x1_tm_c64` | 1x1 conv with `cout` <= 64 in the dot orientation: `MULT.RC.VV` of the x tile by `W[o]`, `AGG.SUM` into lane o; two pixels share each weight row (lanes o and 64 + o); output P64 (read by `conv2d_tm_c64` / `conv2d_tm_c64b`); BN folded, act none / relu / silu; `cin` 65 to 4096, stride 1 to 4, no residual; routed (`cost` -1) only where its formula beats `conv2d_tm`'s | `6 + act + npairs (2 r ct + 1) + h_out + 2`, `r = max(cout, 3)` | ResNet-50 1x1 256 -> 64 @64: 1,085,640 to 526,409 (2.06x); 3D Diffuser Actor -3.9% |
| `conv2d_tm_agg` | kxk tm conv in the dot orientation for few output channels: per tap in range, input tile and output o, `MULT.RC.VV` of the x tile by the weight row `W[o, t, dh, dw]` and `AGG.SUM` into lane o; per-pixel window clipping as `conv2d_tm` (no pad ring, no wasted MAC); any `cin` (a part-filled last tile with `kw` > 1 too); `cout` <= 128 plain tm, or <= 64 P64 (`p64`); kh 1 to 7, kw 2 to 7, any stride, act none / relu / silu, residual; routed (`cost` -1) only where `ct cout < cin` or `conv2d_tm` refuses the shape | `conv2d_tm`'s formula minus `taps (cin - ct cout) + 2 - 6 p64` | DreamerV3 enc1 96 -> 144 k5 @32 as `conv2d_tm` 96 -> 128 + this 96 -> 16: 4.63 M to 2.74 M; Depth Anything V2-S layer2/3/4_rn (3x3 -> 64): 9.01 M to 5.36 M |
| `attn_merge_tm`, `attn_softmax_tm` `maxv` | attention over any number of keys: run `attn_scores_hd` -> `attn_softmax_tm` -> `attn_v_hd` per key chunk (<= 8192 keys, own K^T / V^T region), then merge the normalised chunk outputs with weights `l_c 2^(c (m_c - M)) / sum_j l_j 2^(c (m_j - M))` (flash-style); `attn_softmax_tm` now outputs the row max `maxv` (cycles unchanged); 2 to 64 chunks, lq <= 4096; heads > 1 need head_dim 128 or 256 | `6 + heads (2 + nbh (12 C + 6 + sum rounds) + nbh - 1 + RH lq (2 + 3 (NR - 1)))`, `NR = ceil(C / 2)` | SAM 2 memory attention 4096 queries x 28,736 keys (4 chunks): 21,895 a 2048-query block, 0.009% of the cross-attention (`test_attn_key_chunks_chain.py`) |
| `deform_attn_tm` | exact multi-scale deformable attention (grid_sample, align_corners false, zero pad) without a gather: tent weights `relu(1 - |x + 0.5 - px|)` over the whole level (`ACC.MAX` of D and -D for the absolute value), rank-4 rows packed into key tiles, then a P.V at the MAC floor into token-major output; V^T channel-major (value_proj via `gemm_tm` `cm_out`); 8 heads x 32, 1 to 3 levels (16 <= W <= 128, H <= 128), 1 to 8 points (levels x points <= 15), 4-d reference boxes or (`ref_groups` g >= 1) point references `ref[l g + p % g] + off / (W_l, H_l)`; one program per (levels, points, ref_groups) | word-exact in `tables.py`; 25,611 a query at 80 / 40 / 20 | RT-DETR-R18 decoder sampling 11.80 M to 7.68 M a layer (86% MAC use); BEVFormer-tiny TSA 42.5 M to 40.2 M, SCA 2.43x a camera, decoder 8.92 M to 7.26 M a layer, -82.8 M a frame |
| `conv2d_cm_s2`, `cm_phase_split` | stride-2 3x3 pad-1 conv on channel-major planes (pixels in lanes) in polyphase form: 9 masked `MULT.RC.VE` taps a channel over the four 2x2 phase planes; output a pad-1 cm plane (ring stored 0) for the next cm block; act none / silu. `cm_phase_split` makes the phase planes from a pad-1 cm plane (an `ACC.STRIDE` pass and a windowed pass); the host supplies them for an image; wo <= 382 | `10 + qa + 3 act + [qa = 2] + cout nbq (pro + body cin + 3 + 5 (nch - 1)) + cout`, `body` 9 (10 at qa 2), `nch = ceil(cin / 28)`; converter exact in `walk.py` | YOLOv8n stem 3 -> 16, 16 -> 32, 32 -> 64: 7.41 M to 2.76 M with the converter (4.7x / 2.7x / 1.8x) |
| `conv2d_cm_cps` | stride-1 3x3 pad-1 conv (identity / ReLU) on a column-phase-split channel-major layout: an image of 2w columns held as two pad-1 cm planes (even columns, then odd), pitch w + 1 <= 127, so images up to 252 columns; this is `cm_tm_convert_bf`'s view of a P64 map as 2 x 64 channels; each output phase takes 6 taps from one plane and 3 from the other | `8 + act + 6 cout + 2 cout nb (9 cin + 2 nch + 4)` | BEVFormer-tiny ResNet-50 layer1 at 120x200 (with `pwconv2d_cm` per phase): 44.72 M to 43.11 M a camera; `test_resnet50_layer1_cps_chain.py` |
| `conv2d_cm_s1` | stride-1 3x3 pad-1 conv on channel-major planes (pixels in lanes): one output channel x 128 pixels a row, so every multiply fills 128 lanes for any `cout`; 9 words a channel (3 row loads hidden under 9 masked `MULT.RC.VE` taps); chains with `pwconv2d_cm` / `dwconv2d_cm` / `conv2d_cm_s2` without a repack; act none / silu; w <= 126 | `6 + act + 3 cout + cout nb (9 cin + 2 nch + 4)`, `nb = ceil(((h + 2)(w + 1) + 1) / 128)`, `nch = ceil(cin / 28)` | YOLOv8n Detect cls @80 (64 -> 80, 80 -> 80, then `pwconv2d_cm` 1x1): 8.98 M to 5.97 M with conversions, 94.5% MAC use; at 20x20 and box @40 `conv2d_tm_agg` stays faster (pad ring fills 78-89% of lanes) |
| `conv_transpose2d_tm` | ConvTranspose2d with kernel = stride (pad 0, k 1 to 8), time-major: each output pixel (k y + dy, k x + dx) is written as its own row at its upsampled place, so no pixel-shuffle pass; bias seed + one `MULT.RC.VE` a cin (gemm_tm's VE tile); act none / ReLU (BN folded) | `4 + act + R (cin + ct_in + 1) + 2 h_in k^2 ct_out + 2 h_in`, `R = k^2 h_in w_in ct_out` | PointPillars neck deconvs 128->128 k2 @124x108 6,965,085 and 256->128 k4 @62x54 13,876,225, -92.5 K / -61.5 K against gemm_tm + regroup; cout < 128 (Depth Anything, SAM 2) stays on gemm_tm + regroup |
| `pfn_pillar` | PointPillars' pillar feature net fused: Linear 9 to cout + BN (folded) + ReLU + max over the pillar's points, one cout row a pillar; the 9 features are linear in (u, v, z, r) plus a per-pillar constant, so 4 MACs a point a channel; the host fills padding lanes with copies of real points and the zero padding's relu(b) is a floor; cout 2 to 64, <= 128 points | `11 + pillars (5 cout + 14)` | 12,000 pillars x 64: 4,008,011 against `gemm_tm` + ACC.MAX rows 26,450,930 (6.6x) |
| `attn_scores_win`, `attn_v_win` | windowed self-attention (Hiera, Swin-style) for many windows in one call: dot orientation on token-major Q / K / V rows in window order (no per-window K^T / V^T `cm_out` gemms); scores land in `attn_softmax_tm`'s layout; n = 2 to 128 tokens a window, head_dim 64 / 96 / 128, windows x n <= 4096; `q_stride = 2` takes pooled-query blocks (n / 4 max-pooled queries a window, pooled by the caller) | scores `4 + sum_heads (5 + lq (n + 1))` (2n + 2 for a head straddling two tiles) + windows; P.V `6 + heads (2 + lq + 5 nbq) + sum_tiles lq (n + 1)` + windows + 6 | SAM 2 Hiera-T stages 1 / 2 / 4: 1.24x / 1.68x / 1.06x a block, -24.0 M a frame; pooled-query blocks b1 / b3 1.18x / 1.58x, -16.8 M a frame; stage 3 and b10 (196 keys) stay on `attn_scores_hd` |
| `attn_scores_dot`, `attn_v_dot` | single-head attention with head_dim 512 (scores) / 256 to 512 (P.V) on token-major Q / K / V: each key's 4 `MULT.RC.VV` against the resident query tiles AGG.SUM into the key's lane, so the 4 partial sums meet without an add pass and no `cm_out` K^T / V^T is needed; scores in `attn_softmax_tm`'s layout; P.V one `MULT.RC.VE` word a key, rv scale in a second pass | scores `4 + lq (5 + 4 lk + T + min(T, 2)) + 2 + [lq odd] (1 + T)`; P.V `3 + lq (ct (3 + lk + T + min(T, 2)) + 1) + 3 + lq (ct + 1) + nbh + min(nbh, 2) + 1` | Cosmos CV8x8x8 mid-block spatial attention 1024 x 1024: scores 4,209,670 (99.6% SOL), per clip 47.69 M to 38.21 M (1.25x) |
| `attn_scores_frames`, `attn_v_frames` | causal (or full) attention over 2 to 4 frames at each pixel, head_dim 512: a query's keys share a group of 4 lanes, 32 queries a row, unseen keys masked by a -1e30 seed row; then `softmax_groups_tm` (group 4) and a P.V of one `MULT.RC.VE` word per (query, O tile, seen key); pixels a multiple of 32 | scores `4 + sum_t (4 + [not causal] + 3P / 32 + P (4 + 4 k_t)) + 1`; P.V `3 + sum_t (3 + [not causal] + k + P (4k + 1 + [k = 4]) + P / 32 + 3) + 1` | Cosmos temporal attention, 3 frames: 66,913 with the softmax, against the 73,728 estimate |
| `resize_bilinear_tm` | `F.interpolate` bilinear to any size, `align_corners` 0 / 1, one pixel a row: a vertical pass then a horizontal pass with host-known weights, a counter steps the source column (no data-dependent address); `w_out` >= `w_in` | about `2 w_in ct + 2 w_out ct + ceil(w_out / 63) ct + 12` a output row (about 3 words a tile at x2); exact in `walk.py` | Depth Anything V2-S upsamples 1.21 M (estimate was 1.92 M) |
| `pwconv2d_cm`, `se_cm` `cin` up to 4096 | weights load in chunks of 255 channels (one `R0` / `R1` pair each); `cin` <= 255 cycles unchanged | `pwconv2d_cm`: `6 + mode + cout nb (cin + 1 + res + 2 CH - [nl = 1])`, `CH = ceil(cin / 255)`; `se_cm` fold `16 + ceil(C / 128) + CH (10 + 2 cout)` | RT-1 stage 3 stays cm: about -0.63 M an image **[E]**; stage 4 (19x19) is still cheaper on tm |
| `gemm_tm` `act_out` ELU (6), tanh (7) | output activations; cost as the other `act_out` codes | formula unchanged | DreamerV3 and locomotion ELU MLPs |
| `softmax_groups_tm` any group 2..128 | a group that does not divide 128 packs `128 // G` whole groups a tile (`pack` / `unpack` in `reference.py`; the producer writes that layout); `G` >= 17 on the AGG path, smaller `G` on a segmented max and prefix sum; groups dividing 128 unchanged | `G` >= 17: `s_n + 9 B + floor(T / cap) + T (4 n + 2) + 1`; `G` <= 15: `s_L + (6 L + 7) B + floor(T / 64) + T (8 L + 4)` | RVT-2 convex upsample (`G` 9, 4096 px): 14,536 to 10,718 |
| `gather_rows` | row gather `y[i] = table[idx_i]`, scatter, scatter-add, for indices the **host** knows (tokenizer ids, fixed tables): 15 indices a call in CRs, each 0..65535 | `3 + count (ct + 1)`; scatter-add `4 + count (2 ct + 1)` | 50-token embedding: SmolVLA 462 cycles, OpenVLA 1,662 (4 calls) |
| `onehot_gather` | exact one-hot from indices **computed on chip** (float index row), `relu(1 - (v - idx)^2)`, for `gemm_tm` to select rows of a small table (V <= 2048) | `5 + cv (3 tokens + 2)`, `cv = ceil(V / 128)` | DreamerV3 32 x 32 classes: 103; RT-1 action bins 11 x 256: 75 |
| `attn_scores_tm`, `attn_v_tm` `kv_tiles`; `attn_softmax_tm` `lk` <= 8192 | as the `_hd` pair: K^T / V^T / mask laid out for `Ts` tiles, a call computes its first `T`; `attn_scores_tm` CR14 is now `mk` / `mk_u` | words unchanged | DINO-WM predictor attention 58.99 M to 39.09 M a sample (-33.7%) |
| `conv2d_tm_c64b` | 3x3 stride-1 64 to 64 conv on the same P64 rows as `conv2d_tm_c64` (no repack), 2x2 output blocks: two V rows `(a|d)`, `(e|b)` and two H rows `(a|b)`, `(d|e)`, 1280 MACs for 1152 rows of work; routed over `conv2d_tm_c64` for `act` none, relu or silu (silu: `2 - res` more dispatch cycles), any `h`, `w` >= 2 (odd sizes add half-block tail passes) | interior block 1299 cycles (1298 without residual); full sum in the `.asm` header | 56x56 89.1% (was 73.9%), 28x28 89.5%, 21x21 87.2%, 19x19 87.0%; ACT layer1 4.78 M to 3.96 M (-17.1%); Diffusion Policy layer1 1.19 M to 0.99 M |

Converting costs about 1 cycle an element, so a model switches layout only at
stage boundaries (see the RT-1 and NoMaD rows below).

### Known limits and open items

- **Narrow conv stages.** `conv2d_tm` at 64 channels fills half the lanes
  (48%); `conv2d_tm_c64` packs two pixels a row (layout P64) and reaches
  73.9% of a 75% ceiling at 3x3. The `cin` = 3 stem now runs on
  `conv2d_tm_c3` (77.4%, table above); the `gemm_tm` path over host patches was
  54.4%.
- **P64 neighbours: closed.** `maxpool2d_tm` writes P64, `groupnorm_mish_tm`
  `w64` normalizes it and `gated_residual_rows` `act` = relu fuses the block exit.
  `conv2d_tm_c64` stays at its 75% two-pixel ceiling; `conv2d_tm_c64b` (table above) takes the 3x3 stride-1 64-channel convs to 87 to 89%.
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
  need the host permutation above; DreamerV3 (2023) needs `layernorm_rows`
  between the GEMM and the cell.
- **`gemm_tm` `out_features` <= 65536, `in_features` <= 16384.** No CR half
  holds `out_features`, so Gemma-2B's fused gate|up (2048 -> 32768) is one
  call (431.2M cycles at 816 tokens, 99.2%) and the gated down projection
  reads its 2 x 16384 `gu` directly (215.9M, 99.1%); XMEM (512 MiB) is the
  real limit. `in_features` past 16384 would overflow `cm_out`'s CR11.L.
- **No transpose kernel.** Between the channel-major K^T / V^T and token-major
  data there is only `gemm_tm`'s `cm_out` (the KV-cache path is chain-tested
  in `kernels/attention/test_kv_cache_chain.py`).

### Whole-model tables

Cycles from each kernel's pinned formula (`expected_cycles`), utilization =
MACs / (128 cycles), 1 GHz. Host work (im2col, embeddings, masks, the scheduler's
coefficients) is not counted.

| Model | Stage | Cycles | % of SOL |
|---|---|--:|--:|
| pi0 | SigLIP So400m x 3 cameras (256 tokens each) | 2,612M | 98.8 |
| | Gemma-2B prefix (816 tokens, 18 layers) | 13,170M | 98.8 |
| | Gemma-300M expert x 10 flow steps (51 tokens) | 1,534M | 98.3 |
| | **total: 0.058 inferences/s, 2.9 actions/s** | **17,316M** | **98.8** |
| pi0.5 | prefix 968 tokens, adaRMS expert (50 tokens) | 19,847M | 98.9 |
| Diffusion Policy (robomimic, 2 cameras, crop 76) | ResNet-18/GN encoder per image | 1.80M | 84.8 |
| | ConditionalUnet1D [512, 1024, 2048], per step (incl. 12 ResBlock residual adds, DDPM update) | 7.10M | 98.8 |
| | **total, 100 DDPM steps: 1.40 inferences/s** | **717.0M** | **98.7** |
| | total, 10 DDIM steps: 12.8 inferences/s | 78.2M | 97.6 |
| Diffusion Policy (Push-T, 1 camera, crop 84) | 100 steps: 1.41 inferences/s; 10 steps: 13.3 inferences/s | 710.7M; 75.1M | 98.7; 98.0 |

pi0's time is the Gemma-2B prefix (76%), mostly its GeGLU MLP; Diffusion
Policy's is the UNet (99%). The ResNet-18 stem pool, layer1 GroupNorm and
the block-exit add + ReLU, the spatial softmax and pi0's Euler update
(`gated_residual_rows`, gate = dt, 104 cycles a step) all run on kernels now.
Diffusion Policy's ResBlock exit add (`gated_residual_rows`, gate 1: 1,428
cycles a step for the 12 blocks; `conv1d_tm` has no residual seed) and
scheduler update (`scale` 82 + `gated_residual_rows` 36 = 118 cycles for DDIM,
+36 for DDPM's noise term) are costed too. Ops without a kernel: pi0.5's
adaRMS scale/shift/gate split (assumed free tile addressing) and the host work
above (im2col, embeddings, masks, time embedding, scheduler coefficients).

### All mapped models, one table

One inference at 1 GHz, FP32, from each kernel's pinned formula (not an
end-to-end run). "% of SOL" is MACs / (128 cycles) over our cycles. "Rate" is
the achieved rate against the model's real control rate where the mapping
notes give one. **[M]** marks a config or control rate taken from memory and
not verified; **[E]** an estimate no kernel pins. The per-model tables sit in
the session notes (`sol/*_detail.md`), not in the repo.

| Model | Cycles per inference | % of SOL | Rate (1 GHz) against the real control rate | Fits 512 MiB |
|---|--:|--:|---|---|
| SmolVLA (action chunk of 50) | 3,299 M | 98.2 | 0.30 chunks/s, about 15 actions/s | no, weights streamed |
| pi0 | 17,316 M | 98.8 | 0.058 inf/s, 2.9 actions/s | no, weights streamed |
| pi0.5 | 19,847 M | 98.9 | 0.05 inf/s, 2.5 actions/s | no, weights streamed |
| OpenVLA-7B | 16,672 M (OFT 1 image 19,146 M, 2 images 34,347 M) | 98.2 (OFT 98.9, 98.8) | 0.060 inf/s = 0.42 actions/s; OFT 2.9 / 1.6 actions/s | no, 27 GB of weights |
| GR00T N1.5 (1 camera) | 2,241 M | 98.6 | 0.45 inf/s, 7.1 actions/s | not costed (3B parameters, streamed) |
| ACT (4 cameras 480x640, chunk 100) | 598.6 M (was 619.1 M) | 93.1 | 1.67 inf/s, 167 actions/s | not costed |
| Diffusion Policy (robomimic, 2 cameras) | 717.0 M (100 DDPM); 78.2 M (10 DDIM) | 98.7; 97.6 | 1.40; 12.8 inf/s | no, weights streamed |
| DP3 | 71.3 M | 98.9 (real-tap) | 14 inf/s | not costed |
| Octo-Base (B / cached C) | 518.6 M / 273.1 M | 97.0 | 7.7 / 14.6 actions/s against about 5 Hz **[M]** | yes, 496 of 537 MB; T5-base runs on the host |
| RT-1 (6 images; cached) | 137.2 M; 29.7 M (was 180.9 M; 37.0 M) | 73.1; 76.8 | 7.3 / 33.7 steps/s against 3 Hz **[M]** | yes, 163 MiB |
| TD-MPC2 5M / 19M / 48M (one MPPI step) | 192.7 M / 632.4 M / 1,505.9 M | 96.8 / 97.9 / 98.4 | 5.2 / 1.6 / 0.66 Hz against 50 Hz (DMControl): 9.6x / 32x / 76x short | yes, 35 / 96 / 226 MiB |
| HPT-Large (2 cameras, config inferred **[M]**) | 43.0 M (was 44.7 M) | 92.0 | 23.2 inf/s, about 186 actions/s | yes, 276 MB |
| DreamerV3-L, acting | 5.57 M (was 9.0 M: cin 144 / 192 convs split in two `conv2d_tm` calls, `test_conv_cin_split_chain.py`; cout tails 16 / 64 on `conv2d_tm_agg`, 7.64 M before it; 2x2 pools on `maxpool2d_tm_ct` 7,236; norm over the split assumed **[E]**) | 94.7 | 180 steps/s | yes, 371 MiB (imagination in chunks; 10.2 G cycles a batch, 95.4%) |
| Gato-79M (config from memory **[M]**), steady step | 33.9 M (was 41.1 M; prefill 570 M, was 697 M) | 93.6 (prefill 97.1) | 29 Hz against 10 to 20 Hz **[M]** | steady 455 MB yes; prefill only in 4 query chunks |
| PerAct (keyframe) | 4,551 M as run; about 3.4 G with the new small-`cout` conv **[E]** | 60.5 as run | 0.22 inf/s, keyframe policy (no fixed rate) | weights 159 MB; the voxel phase needs depth-slab streaming |
| DINO-WM | encode 51.4 M; predictor 189 M a sample-step before key-tile skipping; default CEM plan 5.93 T (was 6.56 T) | 93.1 encode; plan 93.3 | plan 1.65 h at 1 GHz | weights 160 MiB; CEM in groups of 5 samples (362 MiB) |
| MDT | 42.2 M (was 42.9 M) | 93.0 | 23.7 inf/s = 237 actions/s against 10 to 30 Hz **[M]** | yes, 310 MB |
| Mamba Policy (parameter count 36.9 M against the paper's 47.9 M, unresolved) | 5.15 M (was 5.49 M; selective scan 0.5%, `selective_scan_tm`) | 88.8 | 194 inf/s, about 776 actions/s against about 10 Hz **[M]** | yes, 141 to 183 MiB |
| RVT-2 (both stages; host renderer not counted) | 508.8 M (9-tap softmax now pinned; gap 1.33 M to 0.24 M **[E]**) | 97.5 | 1.97 inf/s (keyframe) | yes, 376 MB |
| NoMaD (deploy: 8 samples, 1 goal) | 8.62 M (was 10.82 M) **[E]** | 69.4 | 116 inf/s against 4 Hz **[E]** | yes, under 110 MiB |
| Locomotion, batch 1 | transformer 20.4 us; MLP 1.6 to 2.3 us; GRU-256 2.8 us | 64.5; about 96; 96.5 | about 1000x the 50 Hz need | yes |
| VQ-BeT (one 84 px ResNet-18, GPT d512 x 8 x 11 tokens; config **[M]**) | 4.45 M | 92.9 | 225 inf/s against about 10 Hz **[M]** | yes, 45 MiB |
| RDT-1B (3 cameras x 2 frames, SigLIP so400m, 28-layer DiT, 5 steps) | 15,590 M (SigLIP 51%, adaptors + cross K/V over 4,374 image tokens 28%, DiT 21%) | 98.1 | 0.064 inf/s, 4.1 actions/s against about 6 Hz | no: 6.1 GiB of weights (stream a 160 MiB layer at a time), cross K/V cache 0.93 GiB |
| Depth Anything V2-S (518 px; 266 px) | 478.4 M (was 482.0 M before `conv2d_tm_agg` on layer_rn); 99.8 M (not re-run) | 93.9; 92.5 | 2.1 / 10.0 fps (perception, 10 to 30 Hz) | yes, about 95 MiB weights + up to 300 MiB activations |
| 3D Diffuser Actor (4 cameras, 100 DDPM steps; config **[M]**) | 111.2 M (was 115.7 M before `conv1x1_tm_c64`; ResNet-50 trunk 81%) | 89.7 | 9.0 Hz (keyframe) | yes, 18 MiB |
| V-JEPA 2-AC (one planned action: CEM 800 samples x 10 iterations; config **[M]**) | 5.35 T | 96.9 | 5,347 s an action (the GPU reference is about 16 s **[M]**) | no: 3.8 GiB encoder + 1.1 GiB predictor (a 96 MiB ViT-g layer fits; streaming not modelled) |
| SAM 2 Hiera-T video tracking (1024^2, 7 memory frames; **[M]**) | 2,951 M (memory attention 57%, key-chunked + `attn_merge_tm`: +0.17 M; cross-attention V folded into out_proj (1 head, kv_in_dim 64, rows of P sum to 1: `(W_o W_v)(P m) + W_o b_v + b_o`), P.V at head_dim 64 on the memory bank's channel-major copy: -748.6 M, `test_attn_key_chunks_chain.py`; windowed attention on `attn_scores_win` / `attn_v_win`: -24.0 M, pooled-query blocks -16.8 M, block counts **[M]**) | 95.4 | 0.34 fps against 10 to 30 | yes, 149 MiB weights, peak about 444 MiB untiled (memory bank also kept channel-major, 1 MiB a frame) |
| YOLOv8n (640^2; **[M]**) | 38.9 M (was 54.1 M; SiLU in `conv2d_tm_c3` / `conv2d_tm_c64b`, `conv2d_cm_s2` for the three stride-2 convs, `conv2d_tm_agg` for the Detect convs with cin 128 / 256, `conv2d_cm_s1` for the 80x80 Detect convs and cls @40) | 86.2 | 25.7 fps against 30 | yes, 12 MiB |
| RT-DETR-R18 (640^2; **[M]**) | 365.0 M (was 377.3 M before `deform_attn_tm`; value_proj into V^T assumed **[E]**) | 93.8 | 2.7 fps against 30 | yes, about 76 MiB |
| BEVFormer-tiny (6 cameras 480x800, ResNet-50, BEV 50x50, 3 + 6 layers; **[M]**) | 1,834 M (ResNet-50 x 6 cameras 81%, layer1 on `conv2d_cm_cps` / `pwconv2d_cm` -9.7 M, the 7x7 stem as `pwconv2d_cm` over host patches -8.0 M, its pool on `maxpool2d_cm_cps` -4.9 M; `deform_attn_tm` 11% with exact levels / points / point references, was 1,940 M padded; SCA 800 hit queries a camera **[E]**) | 86.2 | 0.55 fps against 12 | yes, about 123 MiB weights, peak about 404 MiB |
| PointPillars (KITTI, 12,000 pillars x 100 points, 496x432 BEV; **[M]**) | 289 M (2-D backbone 85%, neck deconvs on `conv_transpose2d_tm` 24.70 M; pillar feature net on `pfn_pillar` 4.0 M, 1.4%; voxelization and NMS on the host) | 94.7 (the PFN fold drops MACs the count includes) | 3.5 fps against 10 | yes, 18 MiB weights, peak about 200 MiB (PFN input streamed) |
| Cosmos Tokenizer CV8x8x8 encoder (17 frames 256^2; **[M]**) | 2,255 M a clip (causal 3x3x3 convs 96% on `conv2d_tm_agg`, `conv_in`'s first tap a frame on `conv2d_cm_s1` with `cm_tm_convert_bf` in and out, -7.9 M; mid-block attentions on `attn_scores_dot` / `attn_v_dot` and `attn_scores_frames` / `attn_v_frames`, -9.5 M; GroupNorm + swish on `groupnorm_mish_tm` 1.29 M (was 2.57 M **[E]**); Haar patcher folded into `conv_in`'s weights `W H` (linear, per 4x4x4 block; host sends the clip space-to-depth, Patcher3D structure **[M]**), was 3.34 M **[E]**) | 98.5 | 7.5 frames/s against 30 | yes, about 349 MiB weights, peak about 421 MiB |
| BAKU (2 cameras 128^2; **[M]**) | 9.92 M (ResNet-18 encoders 88%) | 92.3 | 101 Hz against 20 Hz | yes, about 115 MiB |

What the new kernels changed in these rows:

- **DreamerV3 decoder** (96 to 3, k5, 64x64): 9.63 M to 240,182 cycles (95.9%)
  on `conv2d_cm_smallcout`. **PerAct** `trans_decoder` (3x3x3, 64 to 1 at
  100^3, 25% of the keyframe at 1.2% utilization): 14.1 M cycles at 95.9%. The
  PerAct total above is the run before this kernel; the re-estimate is not a
  new pinned run.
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
- **Octo** attention uses `kv_tiles` (-24.6%), **Gato** and **HPT** `act`
  GELU / mish on the norms, **OpenVLA** decode `cm_row` (-13% of a step); these
  are already in the cycles of the pinned formulas, not in the table.
- **Refresh of 2026-12-08** (pinned formulas, layers swapped in the mapping
  scripts): `conv2d_tm_c64b` (ACT, MDT, HPT, Gato's patch conv; odd-sized
  odd sizes such as MDT's 21x21 gripper camera and Diffusion Policy's 19x19 / 21x21 came later and are not in these totals),
  `head_dim` 32 and `attn_decode_hd` (Gato), key-tile skipping (DINO-WM),
  any softmax group (RVT-2), `act_out` tanh / ELU (HPT, locomotion) and
  `gather_rows` embeddings (a few hundred to a few thousand cycles a model).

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

## Known gaps

From the whole-model mappings. Section (c) lists **proposals for a decision**;
none is implemented or scheduled.

### Kernel gaps still open

| Gap | Models and share | Note |
|---|---|---|
| cm path limits: a stem that writes cm directly (0.18 M an RT-1 image since `cm_tm_convert_bf`, 0.8%, not worth a kernel), stride 2 inside `dwconv2d_cm` (needs an accumulating `ACC.STRIDE`; `cm_decimate` is the extra pass, about 0.2 M an RT-1 image over a fused one **[E]**) | RT-1, NoMaD | depthwise MULT at most about 88% on cm, `dwconv2d_tm` 10 to 45% |
| Short-sequence attention key-lane fill (49 keys 33%, 17 keys 12%) | GR00T DiT, HPT (49 keys), CogACT | ISA-blocked: see proposals |
| `gemm_tm` `in_features` > 16384 (CR11.L of `cm_out`); `layernorm_rows` features > 4096 | OpenVLA OFT head (28672), GR00T connector (4608); under 0.1% | |
| `attn_*_tm` `lq` 2048; chained tests of the per-block `kv_tiles` split | PerAct, Octo, DINO-WM | `attn_scores_tm` / `attn_v_tm` now take `kv_tiles` (DINO-WM predictor attention -33.7% a sample) and `attn_softmax_tm` takes `lk` up to 8192 |
| Small-act and norm arms: `groupnorm_mish_tm` groups > 64 (the stats row packs sums in lanes `g` and `64 + g`: needs a second stats row), clamp act (no settable clamp in `ACTIVATE.EXACT`, no free CR in `gemm_tm`) | NoMaD, action clamping | each at most 0.5% of its model |
| K / V ring buffer readable by attention (or a vector-store append) | locomotion transformer: `cm_row` append is 2 cycles an output, 31% of the step | |
| 2-D ConvTranspose; 3-D global max / argmax over 1M voxels (about 1M cycles each) | DreamerV3 decoder (training only), PerAct | |

### Host-side work

| Class | Items | Model share |
|---|---|---|
| **Kernel-doable** | on-chip patchify beyond `patchify_tm` (pair-patch pack, ResNet stems; ACT ships 180 MB of im2col a step) | every ViT and ResNet policy |
| | now built: embedding gather of host-known ids (`gather_rows`), one-hot of on-chip indices for small tables (`onehot_gather`) | every language-conditioned model, DreamerV3, RT-1 |
| | diffusion scheduler updates (Octo, MDT, Mamba, HPT; Diffusion Policy is already on chip as `scale` + `gated_residual_rows`) | small |
| | argmax as a one-hot (`AGG.MAX`, compare, dot with an iota) | OpenVLA, RT-1, Gato, PerAct 1M voxels |
| | symlog / symexp, two-hot decode, tanh squash, unnormalise | needs the missing functions in (c) |
| | nearest 2x upsample, P64 to token-major repack, ACT temporal ensembling | small |
| | text encoders (T5, CLIP, USE), once per instruction | memory, not kernels |
| **ISA-blocked** | gather of indices computed on chip from a large table (the next token after argmax: a host round trip, or a one-hot GEMM costing the whole table), voxelisation scatter, farthest-point sampling, top-k / sort (TD-MPC2, DINO-WM CEM), categorical sampling (DreamerV3: 15,360 round trips a batch), point-cloud rendering (RVT-2: scatter and z-buffer, twice an inference, 6 MB a stage), no RNG (noise comes from host tables) | no LR load from XMEM, no data-dependent address |
| **Not a gap** | constant tables (RoPE, sinusoid, masks), offline weight folds (BatchNorm, `1 + w`, LayerScale), resize and normalise (folded into the first layer), the 1 kHz PD loop and obs history ring | |

### ISA proposals (for the user's decision)

Not decided and not implemented. The share is of the listed models' cycles
(or the stated saving), from the mapping notes.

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
