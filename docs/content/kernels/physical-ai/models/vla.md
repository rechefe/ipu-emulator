# Vision-language-action models

Large vision-language-action policies: a vision tower, a Llama- or Gemma-style language model and an action head or expert.

Cycles are the pinned kernel formulas at the model's shapes, SOL is
MACs / 128, and **[M]** / **[E]** mark a value no source confirmed and an
estimate no kernel pins (see [Method](../index.md#method)). The
kernels are described in the [catalogue](../kernels.md); what is still open
is on [Open items](../open-items.md).

## SmolVLA

- **SmolVLA (action chunk of 50)**: 3,311 M cycles a run, 98.2% of SOL. Rate: 0.30 chunks/s, about 15 actions/s. Fits 512 MiB: no, weights streamed.

SmolVLA is a 15-query-head, 5-KV-head (group 3), `head_dim` 64 Llama-style
stack: a VLM over a 241-token prefix and an action expert over 50 action
tokens that attends to the prefix, behind a SigLIP vision tower (12 layers,
hidden 768, 12 heads, 1024 tokens a camera, LayerNorm and GELU-tanh).

**One run is** one action chunk: 3 SigLIP images, the connector, the 16-layer VLM prefix (241 tokens), the 16-layer action expert over 10 flow steps (50 tokens).

Guide: [SmolVLA on the kernels](../guides/smolvla.md) walks one layer from model to kernel calls to cycles.

There are two mappings. The **token-major** one (features in the lanes) maps
the whole model and is what the stage table below measures. The **channel-major** one
(tokens in the lanes, the older kernels) is kept as the alternative; see
[Channel-major alternative](#channel-major-alternative).

### Stage table

Cycles and SOL in millions; the rows are grouped by stage.

| Stage (kernels) | Cycles | SOL | Utilization | Share |
|---|---|---|---|---|
| SigLIP patch embed (`gemm_tm`) | 14.3 | 14.2 | 99.1% | 0.4% |
| SigLIP LayerNorms, 2 a layer + post (`layernorm_rows`) | 3.5 | - | - | 0.1% |
| SigLIP q (token-major) and k, v (`cm_out`, bias folded) | 514.3 | 509.6 | 99.1% | 15.5% |
| SigLIP attention, 12 MHA of 1024 x 1024 | 468.1 | 453.0 | 96.8% | 14.1% |
| SigLIP out_proj + residual | 171.7 | 169.9 | 98.9% | 5.2% |
| SigLIP fc1 (`gelu_tanh`) + fc2 + residual | 1,371.0 | 1,359.0 | 99.1% | 41.4% |
| Connector 12288 to 960, 3 cameras | 17.8 | 17.7 | 99.2% | 0.5% |
| VLM q (token-major) and k, v (`cm_out`) | 48.1 | 46.3 | 96.3% | 1.5% |
| VLM attention, 15 / 5 heads, 241 x 241 | 15.5 | 13.9 | 89.7% | 0.5% |
| VLM o_proj + residual | 28.2 | 27.8 | 98.5% | 0.9% |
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
| **Total per action chunk** | **3,311.0** | **3,251.9** | **98.2%** | |

SigLIP is 77 percent of the cycles (three cameras of 1024 tokens), the
action expert 13 percent, the VLM prefix 10 percent. Every projection runs at
95.8 to 99.2 percent; what is left is attention (72 to 96 percent) and the
partly-empty output tiles of the K / V projections.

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

### Layer-to-kernel map

Per-layer map:

| Layer | Kernel | Note |
|---|---|---|
| SigLIP patch embedding | `gemm_tm`, bias, seed | host im2col of the 16 x 16 patches: Conv2d 16 stride 16 is a 1024 x 768 GEMM; the learned position embedding rides in as the seed (`has_residual`, seed = `pos_emb` + bias): 6,144 cycles a camera, no extra call |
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

### Assumptions behind the cycle counts

**Assumptions behind these numbers.**

- **SigLIP K / V run through `cm_out` with their biases folded away**
  (`gemm_tm/pack.py`'s `fold_kv_bias`: K's bias cancels in the softmax, V's
  moves into out_proj's bias). At 1024 tokens `cm_out` costs the same as the
  token-major path (4,761,659 cycles a projection, from the pinned formula; a
  full-size run exceeds the harness's 1,000,000-cycle case limit).
- **The cross-attention K / V projections are hoisted** out of the 10-step
  loop: they depend only on the prefix, so they run once per chunk instead
  of once a step (3.7 M cycles a run), which saves about 34 M cycles.
- **Host-side steps are not counted**: the embedding gathers, SigLIP's patch
  im2col, the connector's pixel shuffle and the sinusoidal timestep
  embedding. The expert's self-attention K / V are appended to the KV cache by
  `gemm_tm` itself (`cache_write`, see [KV-cache append](../kernels.md#kv-cache-append)), and that cost is counted.
- The cycle counts are the pinned formulas of each kernel, evaluated at the
  full-size shapes; the default test tier runs small cases and the full
  shapes sit in the nightly tier and each kernel's `[benchmark]`.

### Channel-major alternative

The earlier kernels (`rmsnorm`, `rope`, `swiglu_gate`, `gqa_scores`,
`gqa_attn_v`, documented in the [catalogue](../kernels.md)) put the tokens in the lanes. They stay as the
alternative mapping, and are the better choice when the token count fills the
lanes and the chain stays channel-major: at `lq = lk = 241` the channel-major
attention runs at 91 to 93 percent, against 90 percent for the token-major
chain with its softmax. At 50 tokens they are the worse choice (`rmsnorm`
720 x 50 uses 50 of 128 lanes; attention is 56.7 percent against 72 to 89
percent), and they have no projection kernel to chain with, so a
channel-major chain takes its GEMMs from the matmul family
([Linear layers](../../linear-layers.md)).

| Layer | Kernel | Layout and note |
|---|---|---|
| input / post-attention RMSNorm | `rmsnorm` | `[channels, tokens]`, channel-major |
| Q, K, V projections | the matmul family ([Linear layers](../../linear-layers.md)) | not in this page |
| RoPE on Q and K | `rope` | channel-major in and out; `cos` / `sin` gathered by the host per position id |
| `scale * Q K^T + mask` | `gqa_scores` | Q channel-major (as `rope` emits it), **K key-major** `[kv_heads, lk, head_dim]`, mask `[lk, lq]` |
| softmax over the keys | `softmax_columns` (block width 65 or more) or `softmax_columns_packed` (up to 64) | key-major blocks, one call per block ([Softmax](../../softmax.md)) |
| `P V` | `gqa_attn_v` | probabilities as `gqa_scores` wrote them, **V channel-major** `[kv_heads * head_dim, lk]`, O channel-major |
| output projection, down / up / gate projections | the matmul family | not in this page |
| `silu(gate) * up` | `swiglu_gate` | channel-major |
| residual adds | `residual_add` ([Normalization and shaping](../../normalization-and-shaping.md)) | elementwise over rows |

K is key-major and `rope` emits channel-major, so K needs a layout change
between the two that no kernel here provides (a host transpose today). Q and
V need none. The MobileViT attention kernels
([Attention](../../attention.md)) are the fixed-shape ancestors of this pair.

### Open items

- **Next optimisation targets, by absolute cycle gap to SOL** (per action
  chunk): SigLIP attention about 15 M (the softmax's 4 words a row-tile; a
  max or sum fusion into the neighbouring kernels does not fit the ISA, since
  AGG reduces only the MULT result), SigLIP MLP about 12 M, expert
  self-attention about 7 M (291 keys fill 76 percent of 3 key tiles), SigLIP
  q / k / v about 5 M.
- **Expert self-attention is capped at 76 percent lanes.** 291 keys fill 3
  key tiles of 128 lanes (`291 / 384`); `attn_scores_tm` runs at 72 percent
  there, the lowest row of the stage table.
- The token-major attention kernels require `head_dim` 64; the rest of the
  kernel limits are in [Open items](../open-items.md#kernel-limits).

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- smolvla` (tools/pai_mapping)

## pi0, pi0.5 and pi0-FAST

pi0 and pi0.5: three SigLIP so400m cameras, the Gemma-2B prefix and the Gemma-300M action expert over 10 flow steps (pi0.5 adds adaRMS and a 968-token prefix). pi0-FAST: the Gemma-2B decode at `lq` = 1.

- **pi0**: 17,316 M cycles a run, 98.8% of SOL. Rate: 0.058 inf/s, 2.9 actions/s. Fits 512 MiB: no, weights streamed.
- **pi0.5**: 19,847 M cycles a run, 98.9% of SOL. Rate: 0.05 inf/s, 2.5 actions/s. Fits 512 MiB: no, weights streamed.

**Layer to kernel:**

- SigLIP so400m (16 x 72) on `attn_scores_hd` / `attn_v_hd`; the linears on `gemm_tm`, `layernorm_rows`.
- Gemma 2B and the 300M expert (8 heads, 1 KV head, `head_dim` 256, MQA) on the same attention pair, `rope_tm` at 256, GeGLU on `gemm_tm` with `gate_act` = `gelu_tanh`.
- pi0.5 adaRMS: `rmsnorm_rows` `modulate` and `gated_residual_rows`; pi0's flow Euler update `x += dt v` is `gated_residual_rows` with gate = dt (105 cycles over 50 x 32).
- pi0-FAST decode: `lq` = 1 on `attn_scores_hd` / `attn_v_hd` or `attn_decode_hd`.

pi0's time is the Gemma-2B prefix (76%), mostly its GeGLU MLP.

| Model | Stage | Cycles | % of SOL |
|---|---|--:|--:|
| pi0 | SigLIP So400m x 3 cameras (256 tokens each) | 2,612M | 98.8 |
| | Gemma-2B prefix (816 tokens, 18 layers) | 13,170M | 98.8 |
| | Gemma-300M expert x 10 flow steps (51 tokens) | 1,534M | 98.3 |
| | **total: 0.058 inferences/s, 2.9 actions/s** | **17,316M** | **98.8** |
| pi0.5 | prefix 968 tokens, adaRMS expert (50 tokens) | 19,847M | 98.9 |

**Open items:**

- pi0's time is the Gemma-2B prefix (76%), mostly its GeGLU MLP; the weights stream (see [Memory fit](../index.md#memory-fit)).
- pi0.5's adaRMS scale / shift / gate split has no kernel (assumed free tile addressing).

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- pi0` (tools/pai_mapping)

## OpenVLA, OFT, MiniVLA and SpatialVLA

OpenVLA-7B: SigLIP and DINOv2-L vision, a Llama-2 7B prefill and decode. OFT swaps the decode for a parallel action head (1 or 2 images); MiniVLA uses Qwen2.5-0.5B. SpatialVLA (Gemma-2 2B) has no whole-model figure.

- **OpenVLA-7B**: 16,613 M (OFT 1 image 19,145 M, 2 images 34,346 M; decode K / V appended a row at a time) cycles a run, 98.6 (OFT 98.9, 98.9)% of SOL. Rate: 0.060 inf/s = 0.42 actions/s; OFT 2.9 / 1.6 actions/s. Fits 512 MiB: no, 27 GB of weights.

**Layer to kernel:**

- SigLIP (72) and DINOv2-L (64) on `attn_scores_hd` / `attn_v_hd`; the projector and DINOv2 MLP use `gemm_tm` `act_out` = `gelu` (erf).
- Llama-2 7B (32 x 128): `rope_tm` at 128, SwiGLU on `gemm_tm` (`gated`); decode on `attn_decode_hd`, and the K / V append on `gemm_tm` `cm_row` (270k to 140k, about 13% of a decode step).
- MiniVLA's Qwen2.5-0.5B: 14 / 2 heads, 64. SpatialVLA: Gemma-2 2B (8 / 4 heads, 256) with the attention logit softcap 50, GeGLU tanh.
- OFT action head: `layernorm_rows` at features 28672 (1,803 cycles). Token embeddings: `gather_rows` (1,662 cycles, 4 calls).

**Open items:**

- `gemm_tm` `in_features` > 16384 and `layernorm_rows` features > 4096 are limits the OFT head and the 27 GB of weights meet (under 0.1% of the model).
- The argmax of the next token is a host round trip or a one-hot GEMM (see ISA proposals).

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- openvla` (tools/pai_mapping)

## RDT-1B

- **RDT-1B (3 cameras x 2 frames, SigLIP so400m, 28-layer DiT, 5 steps)**: 15,592 M (SigLIP 51%, adaptors + cross K/V over 4,374 image tokens 28%, DiT 21%) cycles a run, 98.1% of SOL. Rate: 0.064 inf/s, 4.1 actions/s against about 6 Hz. Fits 512 MiB: no: 6.1 GiB of weights (stream a 160 MiB layer at a time), cross K/V cache 0.93 GiB.

**Layer to kernel:**

- SigLIP so400m 27 x 27 (729 keys) on the `_hd` attention pair; 32 x 64 DiT attention including the 4374-key image cross-attention.
- QK-norm on `rmsnorm_heads_tm` (`head_dim` 64).
- Adaptors and the cross K / V over 4,374 image tokens on `gemm_tm`.

**Open items:**

- Does not fit: 6.1 GiB of FP32 weights; weight paging (bf16 / int8 weights or streaming) is a system decision, documented only.

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- rdt1b` (tools/pai_mapping)

## GR00T N1.5

- **GR00T N1.5 (1 camera)**: 2,241 M cycles a run, 98.6% of SOL. Rate: 0.45 inf/s, 7.1 actions/s. Fits 512 MiB: not costed (3B parameters, streamed).

**Layer to kernel:**

- Qwen3-1.7B (16 / 8 heads, 128) with QK-norm as `rmsnorm_rows` over `[tokens * H, 128]`; attention on `attn_scores_hd` / `attn_v_hd`.
- The DiT (32 x 48, 49 tokens) on the `_hd` pair.

**Open items:**

- The DiT's 49-key attention runs at 33% (key-lane fill); the connector's 4608 features exceed `layernorm_rows`' 4096 (under 0.1%).

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- gr00t` (tools/pai_mapping)

## Octo-Base

- **Octo-Base (B / cached C)**: 518.1 M / 272.5 M cycles a run, 97.2% of SOL. Rate: 7.7 / 14.7 actions/s against about 5 Hz **[M]**. Fits 512 MiB: yes, 496 of 537 MB; T5-base runs on the host.

**Layer to kernel:**

- Attention on `attn_scores_hd` / `attn_v_hd` with `kv_tiles` (-24.6%); 12 x 64, about 660 tokens, 6,452,704 cycles a layer call at 81.0%.
- T5-base runs on the host.

**Open items:**

- Diffusion scheduler updates are on the host.

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- octo` (tools/pai_mapping)

## HPT

- **HPT-Large (2 cameras, one token a proprio scalar **[M]**)**: 42.9 M (was 44.7 M) cycles a run, 92.3% of SOL. Rate: 23.3 inf/s, about 186 actions/s. Fits 512 MiB: yes, 276 MB.

**Layer to kernel:**

- ResNet-18 stems on `conv2d_tm_c64b` (layer1) and the `conv2d_tm` family; norms on `layernorm_rows` `act` GELU / SiLU; `act_out` tanh on `gemm_tm`.
- Attention on the `_hd` pair (49 keys).

**Open items:**

- 49-key attention is key-lane-fill bound (see Short-sequence attention in the open items); the 3x3 64-channel conv is 5.6% of the model (`MULT.RC.VE2` proposal).

Per-layer breakdown: `bazel run //tools/pai_mapping:pai_mapping_bin -- hpt` (tools/pai_mapping)
