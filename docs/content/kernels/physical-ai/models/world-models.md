# World models

World models: latent dynamics, recurrent state-space models and video tokenizers.

Cycles are the pinned kernel formulas at the model's shapes, SOL is
MACs / 128, and **[M]** / **[E]** mark a config taken from memory and an
estimate no kernel pins (see [Method](../index.md#method)). The
kernels are described in the [catalogue](../kernels.md); what is still open
is on [Open items](../open-items.md).

## DreamerV3

- **DreamerV3-L, acting**: 5.57 M (was 9.0 M: cin 144 / 192 convs split in two `conv2d_tm` calls, `test_conv_cin_split_chain.py`; cout tails 16 / 64 on `conv2d_tm_agg`, 7.64 M before it; 2x2 pools on `maxpool2d_tm_ct` 7,236; norm over the split assumed **[E]**) cycles a run, 94.7% of SOL. Rate: 180 steps/s. Fits 512 MiB: yes, 371 MiB (imagination in chunks; 10.2 G cycles a batch, 95.4%).

**Layer to kernel:**

- Encoder: `conv2d_tm` (k 4 s2 p1, SiLU), cin 144 / 192 convs split in two `conv2d_tm` calls (`test_conv_cin_split_chain.py`), cout tails 16 / 64 on `conv2d_tm_agg`, 2x2 pools on `maxpool2d_tm_ct` (7,236).
- Decoder: `conv2d_cm_smallcout` (96 to 3, k5, 64x64: 9.63 M to 240,182 cycles, 95.9%).
- RSSM: `gemm_tm` gate GEMM, `layernorm_rows` (norm to SiLU via `rmsnorm_rows` `act`), `rnn_cell_tm` `dreamer`, `softmax_groups_tm` for the 32 x 32 categoricals, `onehot_gather` (103 cycles).

**DreamerV3 decoder** (96 to 3, k5, 64x64): 9.63 M to 240,182 cycles (95.9%) on `conv2d_cm_smallcout`.

**Open items:**

- The norm over a split tensor is assumed **[E]**; the next lever is the 96 -> 144 conv at 32x32 (61% of acting).
- Categorical sampling is ISA-blocked: 15,360 host round trips a batch.

Per-layer breakdown: `python -m pai_mapping dreamerv3` (tools/pai_mapping)

## TD-MPC2

- **TD-MPC2 5M / 19M / 48M (one MPPI step)**: 192.7 M / 632.4 M / 1,505.9 M cycles a run, 96.8 / 97.9 / 98.4% of SOL. Rate: 5.2 / 1.6 / 0.66 Hz against 50 Hz (DMControl): 9.6x / 32x / 76x short. Fits 512 MiB: yes, 35 / 96 / 226 MiB.

**Layer to kernel:**

- Latent MLP on `gemm_tm` and `layernorm_rows` `act` mish (batch 512, features 512: 15,884 cycles); SimNorm (groups of 8) on `softmax_groups_tm` (563 x 512: 50,271).

**Open items:**

- Top-k / sort and the MPPI sampling noise (1.3 MB of samples a step) are on the host (no RNG).

Per-layer breakdown: `python -m pai_mapping tdmpc2` (tools/pai_mapping)

## DINO-WM

- **DINO-WM**: encode 51.2 M; predictor 189 M a sample-step before key-tile skipping; default CEM plan 5.93 T (was 6.56 T) cycles a run, 93.5 encode; plan 93.3% of SOL. Rate: plan 1.65 h at 1 GHz. Fits 512 MiB: weights 160 MiB; CEM in groups of 5 samples (362 MiB).

**Layer to kernel:**

- DINOv2 encoder and the ViT predictor on `gemm_tm` and the token-major attention pair; the predictor attention uses `kv_tiles` key-tile skipping (58.99 M to 39.09 M a sample, -33.7%).

**Open items:**

- The CEM top-k is host-side; CEM runs in groups of 5 samples to fit XMEM (362 MiB).

Per-layer breakdown: `python -m pai_mapping dino_wm` (tools/pai_mapping)

## V-JEPA 2-AC

- **V-JEPA 2-AC (one planned action: CEM 800 samples x 10 iterations; config **[M]**)**: 5.35 T cycles a run, 96.9% of SOL. Rate: 5,347 s an action (the GPU reference is about 16 s **[M]**). Fits 512 MiB: no: 3.8 GiB encoder + 1.1 GiB predictor (a 96 MiB ViT-g layer fits; streaming not modelled).

**Layer to kernel:**

- ViT encoder and action-conditioned predictor on the token-major transformer kernels (`gemm_tm`, `layernorm_rows`, the `_hd` attention pair).

**Open items:**

- Does not fit (3.8 GiB encoder + 1.1 GiB predictor); weight paging is a system decision, documented only.

Per-layer breakdown: `python -m pai_mapping vjepa2_ac` (tools/pai_mapping)

## Cosmos Tokenizer CV8x8x8

- **Cosmos Tokenizer CV8x8x8 encoder (17 frames 256^2; **[M]**)**: 2,255 M a clip (causal 3x3x3 convs 96% on `conv2d_tm_agg`, `conv_in`'s first tap a frame on `conv2d_cm_s1` with `cm_tm_convert_bf` in and out, -7.9 M; mid-block attentions on `attn_scores_dot` / `attn_v_dot` and `attn_scores_frames` / `attn_v_frames`, -9.5 M; GroupNorm + swish on `groupnorm_mish_tm` 1.29 M (was 2.57 M **[E]**); Haar patcher folded into `conv_in`'s weights `W H` (linear, per 4x4x4 block; host sends the clip space-to-depth, Patcher3D structure **[M]**), was 3.34 M **[E]**) cycles a run, 98.5% of SOL. Rate: 7.5 frames/s against 30. Fits 512 MiB: yes, about 349 MiB weights, peak about 421 MiB.

**Layer to kernel:**

- Causal 3x3x3 convs (96% of the cycles) as depth-tap calls on `conv2d_tm_agg`; `conv_in`'s first tap a frame on `conv2d_cm_s1` with `cm_tm_convert_bf` in and out.
- Mid-block attentions: spatial 1024 x 1024 on `attn_scores_dot` / `attn_v_dot` (scores 4,209,670, 99.6% SOL, per clip 47.69 M to 38.21 M); temporal causal on `attn_scores_frames` / `attn_v_frames` (66,913 against the 73,728 estimate **[E]**).
- GroupNorm + swish exact on `groupnorm_mish_tm` (4 cycles a row, 1.29 M).

**Open items:**

- Host contract: the clip is sent space-to-depth (see the Host-side contracts in the open items).

Per-layer breakdown: `python -m pai_mapping cosmos_cv8x8x8` (tools/pai_mapping)
