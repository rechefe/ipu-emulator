# Guide: DP3 on the IPU kernels

How one model, DP3 (3D Diffusion Policy), becomes a list of kernel calls with a
cycle count, and how to write that list for a model of your own. It assumes you
know the model family (a point-cloud encoder and a 1-D conditional UNet that
denoises an action chunk) and nothing about this repository. The numbers on the
page are from running `python -m pai_mapping dp3` and the kernel tests named
in each section; the whole-model summary is on
[Robot policies](../models/policies.md#dp3).

## 1. The model and one run

DP3 maps a point cloud and a robot state to a chunk of 16 actions of 26 values.

- **Point encoder** (`PointNetEncoderXYZ`): two observation frames of 512 points. Each point goes through three Linear + LayerNorm + ReLU layers (3 to 64 to 128 to 256), a max over each frame's points, and a `final_projection` (Linear 256 to 64 + LayerNorm). A `state_mlp` (24 to 64 to 64) embeds the robot state. The result, with the step embedding, is the 384-wide condition.
- **Conditional UNet** (`ConditionalUnet1D`): channels 512, 1024, 2048 over a horizon of 16 steps, that halves twice (16, 8, 4) and doubles twice. Every level has two `ConditionalResidualBlock1D`. Each block is two `Conv1dBlock` (Conv1d with kernel 5, GroupNorm(8), Mish) with the condition applied between them as FiLM, plus a residual path.

**One run** is one inference: the point encoder once and 10 denoising steps of the
UNet. It runs at batch 1, `T` (time steps) 4 to 16 and 512 to 2048 channels.
The encoder is 0.5 percent of the cycles; 99.5 percent is the 10 UNet steps.

## 2. The layout: time-major

A kernel puts one axis in the 128 lanes of a row (the XMEM unit: one vector of
128 elements). The choice decides how much of every row is useful. DP3's
UNet has `T` = 4 to 16 steps and 512 to 2048 channels, so:

- Tokens in the lanes (channel-major) would use 4 to 16 of 128 lanes: over 87 percent of every row idle.
- **Time-major** (tm) puts **one time step in a row and the channels in the lanes**: row `t * tiles + tile`, `tiles = ceil(channels / 128)`, channel `c` in lane `c % 128` of tile `c // 128`. Every lane carries a channel, whatever `T` is.

A 1-D convolution is also easy to write in this layout. Output step `t` is a sum
over the taps `kk` of (a weight row of 128 output channels) times (the scalar
`x[t * stride + kk - pad, i]`), and `x[t', i]` is one element of row `t'`. The
UNet's downsampling and upsampling only change which rows `t'` a step reads.

The time-major row (channels in lanes) is the same shape as the
features-in-lanes row of a batch-1 linear (`gemv_act`). So a linear output feeds
`groupnorm_mish_tm`'s `scale` and `bias` as they lie in XMEM, and a `conv1d_tm`
output feeds `groupnorm_mish_tm` and back, with no layout kernel between
them. The point encoder is the exception: it is channel-major (points in the
lanes, 1024 of them), and no kernel converts it to time-major, so that
crossing is on the host (an [open item](../open-items.md)). The layouts of all
the kernels are in the [overview](../index.md#layouts).

## 3. The model, layer by layer

Each step below is: shape, kernel, the cycle formula and where it lives, the
cycles. Formulas live in the kernel's own test file, as `expected_cycles` (or
`cycle_model`), and that test checks them against an emulator run, so they are
exact. Terms: `ct_in = ceil(cin / 128)`, `ct_out = ceil(cout / 128)`.

### 3.1 The point encoder

Points ride the lanes of a channel-major plane, frame-major, each frame starting on
a 128-point tile: 2 frames of 512 points are 8 tiles. Each layer's output rows are
the next layer's input rows, resident in XMEM.

| Layer | Kernel | Formula (file) | Cycles |
|---|---|---|--:|
| 3 to 64, 1024 points | `pointnet_layer` | `cycle_model(cin, cout, points)` (`kernels/linear/pointnet_layer/test_pointnet_layer.py`) | 4,359 |
| 64 to 128 | `pointnet_layer` | the same | 71,135 |
| 128 to 256 | `pointnet_layer` | the same | 273,279 |
| max over each frame's points, 256 channels | `maxpool_points` | `3 + frames * (4 + 2 * blocks + channels * max(3, ftiles))` (`kernels/pooling/maxpool_points/test_maxpool_points.py`) | 2,067 |
| `final_projection` Linear 256 to 64, batch 2 | `gemv_act` | `expected_cycles(batch, inp, out, act_in, act_out)` (`kernels/linear/gemv_act/test_gemv_act.py`) | 536 |
| `state_mlp` 24 to 64 ReLU, 64 to 64, batch 2 | `gemv_act` | the same | 67, 146 |

`pointnet_layer` fuses Linear, LayerNorm and ReLU: it needs `cin + 5` MULT
words an output row, and the host pre-centres the weights so the LayerNorm needs no
mean pass. `maxpool_points` writes its result features-in-lanes, the layout
`gemv_act` reads, so the pool feeds `final_projection` directly. The projection's
LayerNorm(64) is `layernorm_rows` (28 cycles at batch 2; see
[section 6](#6-what-the-chain-tests-prove)); the package prices it as its own row.

### 3.2 One `ConditionalResidualBlock1D`

Take `down0.1` at `T` = 16 with 512 channels. The package prices it as five rows
(output of `python -m pai_mapping dp3`):

```text
| down0.1 @16 conv1 512->512                         | conv1d_tm         | 10 | 152,985 | 1,529,850 | 107% |
| down0.1 @16 block0 GroupNorm+Mish +FiLM            | groupnorm_mish_tm | 10 |     512 |     5,120 |    - |
| down0.1 @16 conv2 512->512                         | conv1d_tm         | 10 | 152,985 | 1,529,850 | 107% |
| down0.1 @16 block1 GroupNorm+Mish                  | groupnorm_mish_tm | 10 |     377 |     3,770 |    - |
| down0.1 @16 FiLM cond encoder Mish+Linear 384->1024| gemv_act          | 10 |   3,120 |    31,200 |  98% |
```

The five rows add up to 309,979 cycles a step, of which the two convolutions are 98.7
percent.

**`conv1d_tm`, kernel 5, padding 2.** `y[t, o] = b[o] + SUM_{i, kk} w[o, i, kk] * x[t * stride + kk - pad, i]`.
The output row is accumulated in one accumulator, seeded with the bias row, then
one MULT per (tap, input channel): a host-packed weight row (128 output
channels) times one scalar of `x`. The convolution has no padded copy of `x`.
At the edges the taps that would read the zero padding are **clipped**: the kernel
takes, per output step, the range of taps that fall inside `0..T-1` as run-time
bounds and does not issue the others. At `T` = 16, kernel 5, pad 2 the 16 output
steps have 74 taps in range, not 80.

Formula (`expected_cycles` in `kernels/convolutions/conv1d_tm/test_conv1d_tm.py`):

```python
cycles = 3 + (ct_in > 1) + 2
for t in range(t_out):
    tlo = t * stride - pad
    ntaps = min(k, t_in - tlo) - max(0, -tlo)
    cycles += (t > 0) + 2 + (tlo < 0) + (tlo + k > t_in)
    cycles += ct_out * (ntaps * (cin + ct_in) + 3)
```

For `cin = cout = 512`, `T = 16`: 6 cycles of setup, 51 of step words, and
`4 * (74 * 516 + 16 * 3)` = 152,928 of MULT rows (516 = the 512 input
channels plus one x row a tile): **152,985**. The cost is one weight row per
MULT, a LOAD-bound kernel at about 99 percent MULT occupancy, with no weight
reuse across `t`. The test `test_cycles_follow_the_header_formula` pins this for
every shape. Other DP3 shapes, from the package: first block 26 to 512 at `T` 16:
8,240; 1x1 residual 26 to 512: 1,972 (`k = 1`, `pad = 0`); downsample 512 at `T` 16, kernel 3,
stride 2, pad 1: 47,598 (output `T` 8); final 1x1 512 to 26: 8,357.

**`groupnorm_mish_tm` with FiLM.** `z = GroupNorm(x)`, `m = mish(z)`, then
`y = scale[c] * m + bias[c]` (the FiLM; block 1 has none). Statistics are over each
of the 8 groups of channels and all `T` rows. One call, one binary; `film` is a
run-time branch. Its cycles are pinned by name in `DP3_CYCLES`
(`kernels/normalize/groupnorm_mish_tm/test_act_and_cycles.py`, test
`test_dp3_shapes_keep_their_cycles`): 512 channels at `T` 16 are 377 plain and 512 with FiLM. It
is 0.17 percent of the model: the convolutions pay for the block.

**The FiLM encoder (`gemv_act`).** `scale, bias = Linear(Mish(cond))`, 384 to `2C`.
`gemv_act` is a batch-small linear with `act_in` and `act_out` chosen at run time
(none, ReLU, Mish): `Mish` on the input is `act_in = 2`. Formula
(`kernels/linear/gemv_act/test_gemv_act.py`):

```python
6 + 2 * (act_in > 0) + 2 * batch * ct_in + (act_out > 0) + (act_out == 2) \
  + batch * (2 + ct_out * (inp + ct_in + 1))
```

For 384 to 1024 at batch 1 with `act_in` = 2: **3,120** cycles. The output has
`scale` in its first `C` entries and `bias` in the next `C`, in exactly
`groupnorm_mish_tm`'s `scale` and `bias` layout, so it is passed in place. All 12
encoders read the same `Mish(cond)`, so `concat_linears` (`kernels/linear/gemv_act/pack.py`)
can fuse them into one call of 28,672 outputs; the mapping prices them one a block.

**The timestep MLP.** Linear 128 to 512 with Mish, then 512 to 128, both
`gemv_act`: 532 and 533 cycles a step (`act_out` = 2 and none). The sinusoidal
embedding is host work.

**The residual.** A block with `cin != cout` has a 1x1 `conv1d_tm` on its input;
for example `down0.0`'s 26 to 512 (1,972) or `up0.0`'s 4096 to 1024 (132,209).
The add itself (`residual_add`, or `gated_residual_rows` with gate 1) and the skip
concatenations are **not priced** in this model.

### 3.3 Down, mid and up

| Part | Kernel | Shape | Cycles a call |
|---|---|---|--:|
| `Downsample1d` | `conv1d_tm`, `k = 3 stride = 2 pad = 1` | 512 at `T` 16 to 8 | 47,598 |
| | | 1024 at `T` 8 to 4 | 90,930 |
| `Upsample1d` | `conv_transpose1d_tm` (kernel 4, stride 2, pad 1) | 1024 at `T` 4 to 8 | 115,816 |
| | | 512 at `T` 8 to 16 | 62,184 |

`conv_transpose1d_tm` is the same engine as `conv1d_tm`: it splits the output by parity into
two stride-1, 2-tap convolutions (`y[2m] = b + W1 x[m] + W3 x[m-1]`,
`y[2m+1] = b + W2 x[m] + W0 x[m+1]`), so it never multiplies the zeros of a
zero-stuffed input, and the edge taps are clipped the same way. Its formula is
`expected_cycles(cin, cout, t_in)` in
`kernels/convolutions/conv_transpose1d_tm/test_conv_transpose1d_tm.py`:

```python
cycles = 4 + (ct_in > 1) + 3
for j in range(2 * t_in):
    tlo = j // 2 - 1 + j % 2
    ntaps = min(2, t_in - tlo) - max(0, -tlo)
    cycles += 2 * (j > 0) + 2 + (tlo < 0) + (tlo + 2 > t_in)
    cycles += ct_out * (ntaps * (cin + ct_in) + 3)
```

The level order is: `down0` (2 blocks, 512, `T` 16), downsample, `down1` (1024, `T` 8), downsample,
`down2` (2048, `T` 4), two `mid` blocks (2048, `T` 4), `up0` (2 blocks at 1024, `T` 4),
`ConvTranspose1d`, `up1` (2 blocks at 512, `T` 8), `ConvTranspose1d`, and the final
`Conv1dBlock` (512, `T` 16) with a 1x1 conv to the 26 actions. The first block of each `up` level takes the skip
concatenated with the upsampled input, so its `cin` is `2 * b` (4096 for `up0.0`).

### 3.4 Where the cycles go

From the package, over the whole run:

| Kernel | Cycles | Share |
|---|--:|--:|
| `conv1d_tm` | 68,208,130 | 95.6% |
| `conv_transpose1d_tm` | 1,780,000 | 2.5% |
| `gemv_act` | 882,439 | 1.2% |
| `pointnet_layer` + `maxpool_points` | 350,840 | 0.5% |
| `groupnorm_mish_tm` | 120,930 | 0.17% |
| `layernorm_rows` | 28 | 0.00004% |
| total | 71,342,367 | |

## 4. Why DP3 shows 129 percent of the standard SOL

SOL (speed of light) is the multiply-accumulates divided by 128, the MACs one MULT word does a
cycle. For DP3 the package counts a convolution's MACs over the **zero-padded** input,
`cin * cout * k * t_out`, the standard count a framework reports. That is 11.79 G MAC, **92,083,800**
SOL cycles. The run takes **71,342,367** cycles, so the utilization is **129.1 percent**: more than 100
because the time-major kernels clip the taps that read padding, and never spend a
MULT on them (`conv1d_tm` above: 74 taps, not 80).

The share of taps that touch real data is small at small `T`:

| Convolution | `T` | Nominal taps | Real taps | Real share |
|---|--:|--:|--:|--:|
| k 5, pad 2 | 16 | 80 | 74 | 92.5% |
| k 5, pad 2 | 8 | 40 | 34 | 85.0% |
| k 5, pad 2 | 4 | 20 | 14 | 70.0% |
| k 3, stride 2, pad 1 (downsample) | 16 | 24 | 23 | 95.8% |

So the 142 percent of the convolutions at `T` 4 (the 2048-channel blocks) is
`1 / 0.7` of a kernel that is at the LOAD floor. The **real-tap SOL** is the MACs over the real taps
only (the padding and the `conv_transpose1d_tm` edge taps removed): 9,025.6 M MAC,
**70,512,120** cycles. Our cycles against that are **98.8 percent**
(70,512,120 / 71,342,367 = 98.84). That is the honest figure: the kernels are within
about 1.2 percent of the minimum work for the data that is really there.

The real-tap SOL is not a column of the package's output. It was computed for this
page as the nominal MACs less `cin * cout * (nominal taps - real taps)` for every
convolution (the real tap count is the second value `_taps` in `dp3.py` returns, and
the same count of `conv_transpose1d_tm`'s clipped taps). The cost table on the
[policies page](../models/policies.md#dp3) is from the earlier script, whose total
was 71,314,949 cycles (98.9 percent real-tap); the 27 k difference is `conv1d_tm`'s
current formula.

## 5. How `pai_mapping/models/dp3.py` says it

`tools/pai_mapping/pai_mapping/models/dp3.py` is the whole mapping: 130 lines of
Python. The model (a `Model`) is a list of rows (name, kernel, calls, cycles of one call,
MACs). Cycles come from the kernel's own formula, loaded from its test file, never
written again in the mapping:

```python
from pai_mapping.core import Model, cycles_of, kernel_test

class _Unet:
    def __init__(self, m: Model, calls: int) -> None:
        self.m, self.n = m, calls
        self.conv_cycles = cycles_of("convolutions", "conv1d_tm")

    def conv(self, name, cin, cout, t, ksp):
        k, stride, pad = ksp
        t_out, _ = _taps(t, k, stride, pad)
        cyc = self.conv_cycles(cin, cout, t, k, stride, pad)
        self.m.add(name, "conv1d_tm", self.n, cyc, cin * cout * k * t_out)
        return t_out
```

`cycles_of(family, kernel)` imports `kernels/<family>/<kernel>/test_<kernel>.py` and
returns its `expected_cycles`. The last argument of `add` is the MACs, for the
utilization. The block is then three lines of structure:

```python
def resblock(self, name, cin, cout, t):
    self.conv(f"{name} conv1 {cin}->{cout}", cin, cout, t, (K, 1, K // 2))
    self.gn(f"{name} block0", cout, t, True)
    self.conv(f"{name} conv2 {cout}->{cout}", cout, cout, t, (K, 1, K // 2))
    self.gn(f"{name} block1", cout, t, False)
    self.film(name, cout)
    if cin != cout:
        self.conv(f"{name} residual 1x1 {cin}->{cout}", cin, cout, t, (1, 1, 0))
```

and the UNet is a loop over the levels (`down{i}.0`, `down{i}.1`, downsample, then `mid`,
then `up`, whose `resblock` takes `2 * b` input channels), with the step count
as the `calls` of every row (`STEPS = 10`). The encoder rows load the cost model of
`pointnet_layer` and `maxpool_points` the same way (`kernel_test(...).cycle_model`).

**What is not a formula.** The GroupNorm + Mish cycles are a table, `GN`, keyed by
(channels, `T`, FiLM), the kernel's measured counts pinned by
`test_dp3_shapes_keep_their_cycles`. Three shapes have a measured point: (512, 16),
(1024, 8) and (2048, 4). The UNet also runs (512, 8) and (1024, 4) (the `up` blocks),
which have none, so they take the nearest, (1024, 8), and the row is tagged
**[E]** (an estimate with no kernel pinning it):

```python
GN_NEAREST = {(512, 8): (1024, 8), (1024, 4): (1024, 8)}
```

Eight of the GroupNorm rows are [E] (the two blocks and two norms of each of `up0` and `up1`).
They are 37,320 cycles, 0.05 percent of the model. The `GN` table is the only hand-written cost in the
file; the other costs are kernel formulas. The residual adds (267 cycles a block
in the chain test) are not in the mapping.

### Run it

With Bazel (from the repository root):

```bash
bazel run //tools/pai_mapping:pai_mapping_bin -- dp3
bazel test //tools/pai_mapping:test_totals       # every total pinned, DP3's 71,342,367 included
```

Without Bazel, with the repository's source directories on `PYTHONPATH` (the list is
in the [tools README](https://github.com/rechefe/ipu-emulator/blob/master/tools/pai_mapping/README.md)) and `tools/pai_mapping` added:

```bash
python -m pai_mapping dp3
python -m pai_mapping --list        # the ids
```

The output is one row a layer, then the totals. The last lines, as printed:

```text
| UNet denoising steps (x1 | final 1x1 512->26 | conv1d_tm | 10 | 8,357 | 83,570 | 20% |

71,342,367 cycles = 71.3 M, 14.02 runs/s at 1 GHz, SOL 92,083,800 cycles, utilization 129.1% (11.79 GMAC)
Obs encoder (once) 0.4 M (0%, 94% SOL); UNet denoising steps (x10) 71.0 M (100%, 129% SOL)
```

(The stage name is cut to 24 characters in the table.) The cost table on the
[policies page](../models/policies.md#dp3) gives 71,314,949 as the total: it is from the
earlier script. The package now prices `conv1d_tm` on its current formula, which is
about 27 k cycles higher over a run, and gives **71,342,367**; both round to 71.3 M.

### Add a model

1. Create `tools/pai_mapping/pai_mapping/models/<id>.py` with `ID`, `TITLE`, `DOCS_M`, `PORTED_M`, `DOCS_NOTE` and `build() -> Model`. Group rows with `m.at("stage")`.
2. Price every layer with a kernel's formula: `m.conv(name, Conv(...))` routes a convolution to the cheapest kernel, `m.gemm`, `m.attn`, `m.ln` do the common layers, and `m.add(name, kernel, calls, cycles, macs)` takes a formula from `cycles_of(family, kernel)`. Do not re-derive a formula: load it. Tag a layer you cannot price from a kernel **[E]**.
3. List the module in `registry.py` and pin its total in `test_totals.py`; a model change moves the pin and the docs row in the same PR.

The full list, with the lint commands, is in the tools README. Choose the layout
first (section 2), then the kernels from the [catalogue](../kernels.md) (or
`bazel run //kernels:query -- conv1d cin=512 cout=512 t_in=16 k=5 pad=2`).

## 6. What the chain tests prove

The mapping adds up kernel formulas. A **chain test** runs consecutive kernels on the
emulator, each one's output rows in XMEM being the next one's input, and compares the
end result with the torch module. Three cover DP3, all plain pytest tests (the first takes about two minutes, the third about three):

| Test | Chain | What it proves |
|---|---|---|
| `kernels/linear/test_pointnet_chain.py` | `pointnet_layer` x 3, then `maxpool_points`, on 2 frames of 512 points and of 100 | The encoder's output matches `PointNetEncoderXYZ` in float64 (rtol 1e-4); each layer's `y` is the next one's `x` with no host copy; the pool never reads the padding lanes. Measured cycles per step: **4,359, 71,135, 273,279, 2,067**, total **350,840**. |
| `kernels/normalize/test_layernorm_rows_chain.py` | `gemv_act`, then `layernorm_rows` | `final_projection` (Linear 256 to 64 + LayerNorm, batch 2) matches torch; a `gemv_act` output is `layernorm_rows`' input in place. Measured: `gemv_act` **536**, `layernorm_rows` **28**. |
| `kernels/convolutions/test_dp3_block_chain.py` | The FiLM encoder (`gemv_act`, Mish on its input), `conv1d_tm` (k5), `groupnorm_mish_tm` with FiLM, `conv1d_tm`, `groupnorm_mish_tm`, then the residual, at 512 channels and T = 16; also the first block, 26 to 512, with its 1x1 residual `conv1d_tm` | A whole `ConditionalResidualBlock1D` matches torch in float64 (rtol 2e-4, max error 8e-6 and 1.1e-5); the encoder's `y` is `groupnorm_mish_tm`'s `scale` and `bias` in place and each convolution's `y` is the next norm's `x`. Measured cycles per step: **3,120, 152,985, 512, 152,985, 377** (the 26 to 512 block: 8,240 for the first convolution, 1,972 for the 1x1 residual), each equal to the formula and to the rows of section 3.2; the residual add (`residual_add_rows`, not priced in the mapping) takes 267. |

The four encoder step counts of the first test are the same numbers the package prints
for those rows (4,359, 71,135, 273,279, 2,067, and 536 for the projection), so for the encoder the
formula total and the chained emulator run **agree exactly**: the 0.5 percent of
the model the chain covers is measured, not estimated. The chain's 350,840 cycles is
the package's 4,359 + 71,135 + 273,279 + 2,067; the package's encoder stage, 351,617,
adds the three `gemv_act` rows (536 + 67 + 146) and the 28 cycles of
`layernorm_rows` (measured by the second test).

**What no test chains.** The third test runs one block (two resolutions of it, 512 and
26 input channels), not the whole UNet: the downsample, the skip concatenations, the
`conv_transpose1d_tm` upsample and the mid blocks at 1024 and 2048 channels run only
against their own formulas (`conv1d_tm`, `conv_transpose1d_tm`, `gemv_act` and
`groupnorm_mish_tm`'s DP3 shapes, see section 3). The block's hand-over (the shared row
layout of section 2) is run; between blocks it is the same layout. The crossing from the
point encoder to the UNet is on the host and is not costed. One bookkeeping detail of the
chain test: `groupnorm_mish_tm` names its row-major layout (`gn_rows`, `gn_vec`) as a pack, which at
`w64 = 0` is the default layout `conv1d_tm` and `gemv_act` write, so the test re-labels
the resident rows (no copy).

## Where to go next

- The kernels used here: [catalogue](../kernels.md) (`conv1d_tm`, `groupnorm_mish_tm`, `gemv_act`, `pointnet_layer`).
- The same UNet in Diffusion Policy: [Robot policies](../models/policies.md#diffusion-policy).
- What is open: [Open items](../open-items.md).
