# Physical-AI kernels

The first kernels written for robot-policy models: SmolVLA, OpenVLA, pi0
(Llama-style transformers) and DP3 / Diffusion Policy (a temporal UNet). They
are the pieces those models need between the GEMMs and that no earlier family
covered.

| Kernel | Op | Family | Used by | What |
|---|---|---|---|---|
| `rmsnorm` | `rmsnorm` | `kernels/normalize` | SmolVLA, OpenVLA, pi0 | Llama-style RMSNorm over the channel axis |
| `rope` | `rope` | `kernels/elementwise` | SmolVLA, OpenVLA, pi0 | half-split rotary position embedding with host cos / sin |
| `swiglu_gate` | `swiglu_gate` | `kernels/elementwise` | SmolVLA, OpenVLA, pi0 | the `silu(gate) * up` of a SwiGLU MLP |
| `groupnorm_mish` | `groupnorm_mish` | `kernels/normalize` | DP3 / Diffusion Policy | GroupNorm, Mish and an optional FiLM |

All four run in the **FP32 element format only**: they use `ACTIVATE.EXACT`
(`rsqrt`, `silu`, `softplus`, `tanh`), the emulator-only FP32 store, and have no
NX8 variant. Each is a folder under `kernels/<family>/<kernel>/` (its `.asm`,
with the design notes in its header, its `kernel.toml` and `reference.py`),
run and tested as `//kernels/<family>/<kernel>`.

They share three properties:

- **One binary for every shape.** Counts (channels, tiles, heads, the rows to
  walk, the group size) are CR values, so every case of a kernel renders the
  same program. Nothing in the `.asm` branches on a shape in Jinja.
- **Channel-major layout** for everything but GroupNorm's per-channel
  parameters: one XMEM row per `(channel, 128-token tile)`, tokens in the
  lanes, row `ch * tiles + tile` with `tiles = ceil(tokens / 128)`, zero
  padding past `tokens`. This is the layout of `layernorm` and
  `l2_normalize_channels` ([Normalization and shaping](normalization-and-shaping.md)),
  so their outputs feed these kernels in place.
- **The host owns anything that is not a tensor op.** Position ids, the
  cos / sin they select, the FiLM vectors and the learned weights are inputs;
  the kernels never see a position, a timestep or a `theta`.

## Picking one

Ask the registry; a query names the shape and the kernel's op:

```bash
bazel run //kernels:query -- rmsnorm channels=960 tokens=241
bazel run //kernels:query -- rope heads=15 head_dim=64 tokens=241
bazel run //kernels:query -- swiglu_gate channels=2048 tokens=50
bazel run //kernels:query -- groupnorm_mish channels=512 T=16 groups=8 film=true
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

## `groupnorm_mish`

```
mu_g, var_g = mean, biased variance over the cpg = channels / groups channels of group g and all T steps
z[c, t]     = (x[c, t] - mu_g) * rsqrt(var_g + eps) * gamma[c] + beta[c]
m           = z * tanh(softplus(z))                                     (Mish)
y           = scale[c] * m + bias[c]    when film, else m               (scale, not 1 + scale)
```

The `Conv1dBlock` epilogue of the DP3 / Diffusion Policy temporal UNet
(GroupNorm, then Mish), plus the FiLM that the `ConditionalResidualBlock1D`
applies afterwards. Run as `//kernels/normalize/groupnorm_mish`.

Query: `bazel run //kernels:query -- groupnorm_mish channels=C T=T groups=G film=true`.

| Parameter | Domain |
|---|---|
| `channels` | 1..4096, a multiple of `groups` |
| `T` | 1..128 (time steps, in the lanes) |
| `groups` | 1..64 |
| `eps` | float, default `1e-5` as FP32 holds it |
| `film` | bool, default false; a run-time branch, the same binary |

| Tensor | Shape | Layout |
|---|---|---|
| `x` (input), `y` (output) | `[channels, T]` | **one channel per row**, row `c`, the `T` steps in lanes `0..T-1`, zero past `T` |
| `gamma`, `beta` | `[channels]` | `ceil(channels / 128)` rows, channel `c` in lane `c % 128` of row `c // 128` |
| `scale`, `bias` | `[channels]` | the FiLM vectors, same layout |

`scale` and `bias` are **always passed**, and ignored when `film` is false: the
film branch reads their CRs and one binary needs them bound in every case.
Computing them (the conditioning MLP over the timestep embedding) is the
host's, or an earlier kernel's, job.

The group statistics use one AGG per channel row: the sum of `x` goes to lane
`g` and the sum of `x^2` to lane `64 + g` of the accumulator (hence
`groups <= 64`), then the per-group scalars are computed lane-wise over the `G`
lanes and broadcast back to the channel rows by element index. Because the
variance is `E[x^2] - mu^2` in FP32, a group whose spread is far below its mean
loses about `1e-7 * mu^2 / var` of its variance; a constant group (`var = 0`)
gives `rsqrt(eps)`, about 316, so the last-bit error of `mu` becomes about
`3e-5` of `z`. Both stay inside the tier. Tolerance tier: `TRANSCENDENT`
(`softplus` and `tanh` over an `rsqrt` chain).

**Cost.** MULT is the busy slot, measured at 11.2 cycles per channel row with
FiLM and 10.1 without:

| Shape (channels x T, groups 8) | With FiLM | Without |
|---|---|---|
| 512 x 16 | 5749 | 5201 |
| 2048 x 4 | 22897 | 20705 |

That is about `11 * channels` (film) or `10 * channels` plus `2 * groups` and
roughly 30 cycles a 128-channel block and about 25 overall. The slot floor of
this dataflow is 11 MULT words a row with FiLM (2 for the statistics, 2
normalize, 2 `z`, 2 for `scale * z`, 1 `tanh` pass, 2 output), and
the run keeps MULT 98 percent busy; without FiLM it is 10 ACC words a row at
89 percent MULT.

## Known limits and future work

- **Lanes wasted at small token counts.** All four kernels put tokens in the
  lanes. A decode step or a short action chunk (SmolVLA's 50 action tokens fill
  50 of 128 lanes; `rmsnorm 720 x 50`, `rope ... tokens=50`) uses part of
  every row, and the cycle counts above are per row, not per useful element.
  `groupnorm_mish` is worse: it holds one channel per row with `T` steps in the
  lanes, and DP3's `T` is 4 to 16, so 112 to 124 lanes of every row are idle.
  Packing `128 / T` channels a row (as the MobileViT packed layout does, see
  [Normalization and shaping](normalization-and-shaping.md)) is future work.
- **Channel-major, not time-major.** `groupnorm_mish` takes `x` as
  `[channels, T]` rows. The time-major DP3 chain is the next piece; until it
  lands, a layout change between a time-major neighbour and this kernel is not
  provided by any kernel here.
- **FP32 only.** `ACTIVATE.EXACT` has no NX8 form; an INT8 variant needs
  `silu`, `softplus` and `tanh` through the hardware `ACTIVATE.QUANTIZE`
  LUT path (`generic`).
- **Fixed bounds.** `rmsnorm` is limited to 4096 channels, `groupnorm_mish` to
  4096 channels, 128 steps and 64 groups, and the kernels refuse a query
  outside them rather than run. `groupnorm_mish` requires `channels % groups == 0`.
- **Variance precision.** See the `groupnorm_mish` note above: `E[x^2] - mu^2`
  is FP32, so a group with a large mean and a tiny spread loses precision.
