# Guide: SmolVLA on the IPU kernels

How one model becomes a list of kernel calls, and what each call costs. The
model is SmolVLA; the method is the same for any model on the
[model pages](../models/vla.md). The results (total, stage table, utilization)
are on [Vision-language-action models](../models/vla.md#smolvla); this page
shows where they come from. You need to know transformers; you do not need to
know the IPU yet.

## 1. The model and one run

SmolVLA is a vision-language-action model. Three camera images go through a
SigLIP vision tower, a connector turns the patches into 64 tokens a camera, a
SmolLM2-style language model (the VLM) reads them with the text and the robot
state, and a small action expert turns noise into a chunk of 50 actions by
flow matching.

**One run is** one action chunk:

| Stage | What | Shape |
|---|---|---|
| SigLIP | 3 images, 12 layers, LayerNorm, GELU-tanh, plain multi-head attention | 1,024 tokens a image, width 768, 12 heads of 64, MLP 3,072 |
| Connector | pixel shuffle on the host, then one linear 12,288 to 960 | 64 tokens a image |
| VLM prefix | 16 layers, RMSNorm, RoPE, grouped-query attention, SwiGLU | 241 tokens (192 image, 48 text, 1 state), width 960, 15 query and 5 KV heads of 64, MLP 2,560 |
| Action expert | 16 layers over 10 flow steps; 8 layers self-attend, 8 cross-attend to the prefix | 50 action tokens, width 720, 15 and 5 heads of 64, MLP 2,048 |

The configuration is recalled from the model card, not fetched (marked **[M]**
in `tools/pai_mapping/pai_mapping/models/smolvla.py`). The prefix runs once a
chunk; the expert runs ten times, once a flow step, and re-reads the prefix's
keys and values every time.

## 2. Layouts

Every IPU kernel moves 128 lanes a cycle, so the first decision for a model is
which axis of each activation goes in the lanes. Two layouts matter here (the
full list is [Layouts](../index.md#layouts)).

| Layout | One row of XMEM holds | Row index |
|---|---|---|
| **Token-major** (tm; "features in lanes") | 128 consecutive features of one token | `t * ct + j`, `ct = ceil(features / 128)` |
| **Channel-major** (cm; "tokens in lanes") | one channel for 128 consecutive tokens (or keys) | `channel * tiles + tile` |

A projection `y = x W^T` with features in the lanes fills the lanes whatever
the token count: 960 outputs use 94 percent of them, 768 and 3,072 use all of
them. With tokens in the lanes the 50 action tokens would fill 39 percent. The
projections are about 85 percent of the model's MACs, so activations between
kernels are token-major (`gemm_tm`, `layernorm_rows`, `rmsnorm_rows`,
`rope_tm`, the Q input of `attn_scores_tm`, the O output of `attn_v_tm`); the
reasoning is on [Why token-major](../models/vla.md#why-token-major).

Attention is the exception. `Q K^T` needs K with the **keys in the lanes**
(one row a channel, 128 keys a row), and `P V` reads V the same way. So K and
V are written channel-major, by the projection itself: `gemm_tm` with
`cm_out = true` computes `K^T` and `V^T` directly, with no transpose kernel
between. The cost is that a 241-key prefix fills `241 / 256 = 94` percent of
two key tiles and a 50-token append straddles two tiles (section 5).

## 3. One SigLIP layer, end to end

One camera, one layer: 1,024 tokens, width 768. Each step names the kernel,
its parameters (set through CRs; one binary serves every shape) and the cycle
formula. A kernel's formula lives in its own test as `expected_cycles`, and
the same test runs the kernel on the emulator and asserts the formula holds
(`test_cycles_follow_the_header_formula` in `kernels/attention/attn_scores_tm/`,
for instance). `pai_mapping` imports that function; it never re-derives it.

| Step | Shape | Kernel and parameters | Formula (where) | Cycles |
|---|---|---|---|--:|
| LayerNorm 1 | 1,024 x 768 | `layernorm_rows` | `batch * (7 ct + 3) + ct + 8`, `ct` = 6 (`normalize/layernorm_rows/test_layernorm_rows.py`) | 46,094 |
| q_proj | 1,024 x 768 to 768, +bias | `gemm_tm`, `has_bias` | per token `2 + n_ve (in + ct_in + s) + agg tail`, times tokens, +9 (`linear/gemm_tm/test_gemm_tm.py`) | 4,763,657 |
| k_proj, v_proj | same, keys out | `gemm_tm`, `cm_out`, bias folded away | per key tile `6 + out (ct_in (nt + 1) + 1)`, 8 key tiles, +11 (same file, `cm_cycles`) | 4,761,659 each |
| scores | 12 heads, 1,024 x 1,024 | `attn_scores_tm`, `masked = false` | per head pair, per token `1 + 2 T 64` (`attention/attn_scores_tm/test_attn_scores_tm.py`) | 6,297,708 |
| softmax | same | `attn_softmax_tm` | `8 * heads * query pairs * T` + batch overhead (`attention/attn_softmax_tm/test_attn_softmax_tm.py`) | 394,492 |
| P V | same | `attn_v_tm` | per head, per query pair `128 T + 1` (`attention/attn_v_tm/test_attn_v_tm.py`) | 6,310,341 |
| out_proj | 1,024 x 768 to 768 | `gemm_tm`, `has_bias`, `has_residual` | as q_proj, `s = 2` | 4,769,801 |
| LayerNorm 2 | 1,024 x 768 | `layernorm_rows` | as above | 46,094 |
| fc1 | 1,024 x 768 to 3,072 | `gemm_tm`, `has_bias`, `act_out = 2` (`gelu_tanh`) | as q_proj, +2 for the activation | 19,048,459 |
| fc2 | 1,024 x 3,072 to 768 | `gemm_tm`, `has_bias`, `has_residual` | as out_proj | 19,036,169 |

The layer is **70,236,133 cycles**; its MACs divided by 128 (SOL, the cycles
at one full MAC row a cycle) are 69,206,016, so 98.5 percent. Three of the
ten steps deserve a closer look.

**The projections.** Take `q_proj`: `tokens = 1024`, `in = out = 768`, so
`ct_in = ct_out = 6`. The first five output tiles are VE tiles: per token and
tile, one `MULT.RC.VE` for each of the 768 input features (the weight row
times the token's scalar), plus `ct_in + s` cycles of tile overhead (`s` = 1 for a bias, 2 with a residual too). The last
output tile is cheaper by AGG (the lanes are then the input features), and
the kernel picks it when `in + 1 > ct_in * r` (here 769 against 768). The
per-token total is `2 + 5 (768 + 6 + 1) + (1 + 6 (128 + 1)) = 4,652`, and
`9 + 1024 * 4,652 = 4,763,657`: the number in the table. A residual add is
free: the residual row is the accumulator's seed, which is why `has_residual`
raises the formula by one cycle a tile instead of adding a kernel. The same
holds for the bias, and for `act_out`, which applies GELU-tanh as the result
leaves the accumulator.

**The attention.** `attn_scores_tm` runs two heads at a time. Its
per-token cost is `1 + 2 T 64` with `T = ceil(lk / 128) = 8` key tiles, so the
total is `6 pairs * 1,024 tokens * 1,025 = 6,297,600` plus 108 of overhead;
SOL is `heads * lq * lk * 64 / 128 = 6,291,456`. `attn_v_tm` is the same
shape. The softmax is the only step with no MACs; it costs 3 percent of the
attention.

**The residual stream.** `out_proj` and `fc2` carry `has_residual`: they read
the layer input as the accumulator seed and write the new stream, so no
`residual_add` call exists in this model.

Run three cameras by calling the same kernels 36 times (12 layers times 3):
the mapping prices a row with `calls = 36`.

### What changes in a VLM layer

Same projections, a different norm and a different attention; 241 tokens,
width 960. One layer is **19,766,765 cycles** at 98.0 percent of SOL.

- **RMSNorm** (`rmsnorm_rows`, `weight = false`): the host folds `diag(w)`
  into the next GEMM's weights, so the norm is 2 instruction words a token
  tile instead of 3 (3,872 cycles).
- **Projections** `q` 960 to 960 (`gemm_tm`, 1,759,068), and `k`, `v` 960 to
  320 with `cm_out` (622,743 each). `k` and `v` run at 93
  percent: 241 keys fill 94 percent of their 2 key tiles.
- **RoPE** on q in place (`rope_tm`, 5,788) and on K channel-major (`rope`,
  1,285, because K came out of `cm_out`). The host gathers `cos` and `sin`
  per position.
- **Grouped-query attention**: `attn_scores_tm` with `heads = 15`,
  `kv_heads = 5` and `masked = true` (the host builds the mask: padded
  language keys, the state token). A KV group serves 3 query heads, so a head
  pair that crosses a group boundary costs one extra instruction word, which
  is the `(pos + 1) == group` term in the formula.
- **SwiGLU**: `gate|up` is one `gemm_tm` with out = 2 x 2,560 (9,332,252),
  writing the gate and up tiles alternately; `down` is `gemm_tm` with
  `gated = true`, which computes `silu(g) * u` on its input pass (3
  instruction words a row), so there is no `swiglu_gate` call. The residual
  is its seed.

### What changes in an action-expert layer

Width 720 over 50 tokens. Eight layers self-attend, eight cross-attend; the
mapping prices them as two sequences of 80 calls (8 layers times 10 steps).

- **Self-attention layers (2,801,807 cycles).** `k` and `v` (720 to 320) use
  `cm_out` with `cache_write = true`, `key_offset = 241`, `cache_keys = 291`:
  they write the 50 new keys into columns 241 to 290 of the prefix's K^T / V^T
  region and store the rest of those rows back unchanged, so the cache is
  appended in place ([KV-cache append](../kernels.md#kv-cache-append)). `rope`
  then rotates K over the 3 key tiles of the cache (prefix keys take
  `cos = 1, sin = 0`, because the VLM already rotated them). Attention is
  `50 x 291` with a mask that is causal among the 50 action keys and open on
  the prefix.
- **Cross-attention layers (2,496,334 cycles).** K and V are computed from the
  prefix alone, so the host runs the 320 to 320 projections **once a chunk**
  (the "Expert cross K/V (hoisted)" stage: 8 layers, `cm_out`, 3.7 M cycles)
  instead of once a step. Each step then only does `q`, RoPE on q, attention
  `50 x 241` (no mask), `o_proj`, and the MLP.
- **The 10-step loop.** The steps are not a loop in the emulator: the mapping
  multiplies each expert row by `STEPS * 8`. Per step there is also the action
  input projection (`32 to 720`), the time MLP (`1440 to 720` with `silu`,
  then `720 to 720`), a final RMSNorm and the action output projection
  (`720 to 32`); 6.4 M cycles in all.

## 4. How `pai_mapping` expresses this

`tools/pai_mapping/pai_mapping/models/smolvla.py` is the whole mapping: one
function a stage, each line one kernel call and its call count. `m.at` opens a
stage; `m.ln`, `m.rms`, `m.gemm`, `m.attn` price a call with the kernel's own
`expected_cycles`; `m.add` takes a formula you load yourself. The SigLIP
layer of section 3 is these lines (`n = 36` layer calls):

```python
m.at("SigLIP (3 cameras)")
m.ln("LayerNorm 1", n, t, w)
m.gemm("q_proj 768->768 +b", (t, w, w), n, has_bias=True)
for nm in ("k_proj (bias folded), K^T", "v_proj (bias folded), V^T"):
    m.gemm(nm, (t, w, w), n, cm_out=True)
m.attn("12 heads 1024x1024", Att(12, 64, t, t), n)
m.gemm("out_proj 768->768 +b +residual", (t, w, w), n, **_BR)
m.ln("LayerNorm 2", n, t, w)
m.gemm("fc1 768->3072 +b, gelu_tanh", (t, w, 3072), n, has_bias=True, act_out=2)
m.gemm("fc2 3072->768 +b +residual", (t, 3072, w), n, **_BR)
```

`m.gemm` takes `(tokens, in, out)` and the `gemm_tm` parameters by name.
`m.attn` takes an `Att(heads, head_dim, lq, lk, masked, kv_heads)` and emits
three rows (scores, softmax, P V), choosing the token-major pair when it is
cheaper than the general-head-dim pair. The expert's cache append is one
keyword group on the same call:

```python
m.gemm(f"{c}_proj 720->320, appended to the KV cache at 241..290", (T, w, 320), n,
       cm_out=True, cache_write=True, key_offset=P, cache_keys=P + T)
```

and the hoisting is a stage of its own, outside the step multiplier:

```python
m.at("Expert cross K/V (hoisted)")
for c in "KV":
    m.gemm(f"k_proj 320->320 over 241 prefix tokens, {c}^T", (P, 320, 320), 8, cm_out=True)
```

Run it from the repo root. With Bazel:

```bash
bazel run //tools/pai_mapping:pai_mapping_bin -- smolvla
```

Without it, with the kernel test paths on `PYTHONPATH` (see the commands at the
top of [CLAUDE.md](https://github.com/rechefe/ipu-emulator/blob/master/CLAUDE.md)
and the kernel tests) and `tools/pai_mapping` added:

```bash
python -m pai_mapping smolvla
```

`python -m pai_mapping --list` prints every model id. The output is one row a
call group, then a total. A few real lines (`Util` is SOL over cycles):

```text
| Stage | Layer | Kernel | Calls | Cyc/call | Total | Util |
| SigLIP (3 cameras) | q_proj 768->768 +b | gemm_tm | 36 | 4,763,657 | 171,491,652 | 99% |
| SigLIP (3 cameras) | scores 12 heads 1024x1024 | attn_scores_tm | 36 | 6,297,708 | 226,717,488 | 100% |
| SigLIP (3 cameras) | fc1 768->3072 +b, gelu_tanh | gemm_tm | 36 | 19,048,459 | 685,744,524 | 99% |
| Expert, 10 steps x 16 la | scores self 15/5, 50x291, causal + prefix | attn_scores_tm | 80 | 146,769 | 11,741,520 | 74% |

3,299,133,166 cycles = 3,299.1 M, 0.30 runs/s at 1 GHz, SOL 3,240,090,632 cycles, utilization 98.2% (414.73 GMAC)
```

To add a model, copy the shape of `smolvla.py`: a module with `ID`, `TITLE`,
`DOCS_M`, `PORTED_M`, `DOCS_NOTE` and `build() -> Model`; one `m.at(stage)`
a stage; one `m.gemm` / `m.attn` / `m.conv` / `m.add` a layer. List the module
in `pai_mapping/registry.py`, pin its total in `test_totals.py`, and write the
model's page next to the others. If a layer has no kernel, say so with an
**[E]** row; never invent a formula. The README in `tools/pai_mapping`
has the checklist.

## 5. Where the cycles go

The stage table is on [Vision-language-action models](../models/vla.md#stage-table).
Its message is short: SigLIP is 77 percent of a run (three cameras of 1,024
tokens), the expert 13 percent, the VLM prefix 10 percent. The `gemm_tm` rows
are 94 to 99 percent of SOL because the kernel keeps one MULT word busy every
cycle; what is left comes from three places.

- **Attention** is the lowest-utilization large kernel. SigLIP's is 96.8
  percent, but its softmax (394,492 cycles a layer) does no MACs. Attention
  is 15.9 percent of all cycles in the mapping.
- **Partly-empty key tiles.** The expert's self-attention has 291 keys in 3
  tiles of 128: `291 / 384` is 76 percent. `attn_scores_tm` runs at 74
  percent there, the lowest row of the table. The VLM's 241 keys fill 94
  percent of 2 tiles.
- **K / V projections** with few outputs. `cm_out` writes keys in the lanes,
  so the work scales with key tiles, not tokens: a 50-token append pays for
  the two tiles it straddles (89 percent), and the hoisted cross-attention
  projections (320 inputs fill 83 percent of 3 input tiles) run at 82
  percent.

Everything else (norms, RoPE) is under 0.5 percent of a run.

## 6. What the emulator proves, and what it does not

The 3,299 M total is a sum of formulas at full shape. No test runs 3.3 G
cycles of SmolVLA on the emulator. What runs on the emulator are small
chains whose structure is SmolVLA's, with each step held to its kernel's
formula and the end result held to torch in float64. Run one with
`python -m pytest -p no:cacheprovider -q <file>` from `kernels/`, with the
kernel test paths on `PYTHONPATH`; the chain files below took 291 s
together (the layer chain adds about a minute).

| Test | Runs | Proves |
|---|---|---|
| `kernels/attention/test_attn_tm_chain.py` | `attn_scores_tm`, `attn_softmax_tm`, `attn_v_tm` on one `Chain`; the VLM prefix (241 x 241 masked), expert self (50 x 291) and cross (50 x 241) at real lengths with fewer heads, SigLIP-style MHA at 256 tokens | the three kernels hand S and P over in XMEM and match SmolVLA's eager attention (the expert's self-attention chain measures 120,490 cycles at 72.5 percent, the prefix 194,469 at 89.6 percent, at the reduced head counts); each step's cycles equal its formula; its `test_full_size_table` evaluates the formulas at the four full shapes and fixes utilization floors (SigLIP above 96.5, prefix above 88, expert cross above 88, expert self above 71 percent) |
| `kernels/attention/test_kv_cache_chain.py` | `gemm_tm` `cm_out` writes the prefix K / V, `gemm_tm` `cache_write` appends 10 keys, `rope` rotates the whole cache, then the attention triple with a causal mask | the append-in-place path of section 3, with the prefix columns bit-unchanged; its 10 steps total 10,884 cycles at the small shape |
| `kernels/linear/gemm_tm/test_kv_cache.py` | the cache region across steps at SmolVLA's key geometry (241 prefix, 50 appended, 291 keys) | each step overwrites the previous step's keys and no others |
| `kernels/linear/gemm_tm/test_gemm_tm.py` | every SmolVLA linear at its real token count (the `SMOLVLA` table) | each runs near SOL; formulas equal emulator cycles on the small cases |
| `kernels/attention/test_smolvla_layer_chain.py` | One whole layer, `layernorm_rows` or `rmsnorm_rows` through the MLP, at reduced shapes (3 heads, width 192, 20 to 24 tokens): the SigLIP layer (LayerNorm, q / k / v with bias, `cm_out` K and V, scores, softmax, P V, `out_proj` with the layer input as seed, LayerNorm, `fc1` with `gelu_tanh`, `fc2` with the residual) and the VLM layer (RMSNorm with `weight = false` and the weight folded into the GEMMs, RoPE on q and on channel-major K, 3 query heads over 1 KV head with a padded-key mask, `o_proj` + residual, RMSNorm, the interleaved gate\|up GEMM, the `gated` down GEMM + residual) | each step's output stays in XMEM as the next step's input (no host copy but the weights, masks and `cos` / `sin`); the layer output matches torch in float64 (max error 3.5e-6 SigLIP, 2.8e-6 VLM); every step's cycles equal its kernel's `expected_cycles` (SigLIP 65,326 in all, VLM 39,167), so the per-step formulas of section 3 hold back to back, with each step reading the previous one's layout |
| `kernels/attention/test_gqa_chain.py` | the older channel-major chain `gqa_scores`, softmax, `gqa_attn_v` | the alternative mapping, kept for comparison |

What these do **not** prove: a whole layer at the real shapes (the layer chain
runs the same steps at reduced ones, and the action-expert layer with its KV-cache
append is the separate `test_kv_cache_chain.py`, not one chain with the MLP), the weight streaming (the totals assume it is free), the host work
(im2col, the pixel shuffle, masks, `cos` / `sin`, the timestep embedding) or
the model's accuracy end to end. One detail: the mapping prices cross-attention
unmasked (96,511 cycles of scores), the chain test's table masked (98,019). The totals rest on the formulas, which each
kernel's tests pin against the emulator at small shapes, and on the rule that
a formula is used at a shape only inside the kernel's tested range.

## See also

- [Vision-language-action models](../models/vla.md#smolvla): the totals, stage table and open items.
- [Kernel catalogue](../kernels.md) and [Open items](../open-items.md).
- [Layouts](../index.md#layouts).
