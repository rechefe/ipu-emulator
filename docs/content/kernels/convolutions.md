# Convolutions

## Query vocabulary

One schema per op (`kernels/query_schemas.toml`), checked when the registry
loads: a kernel that leaves it is kept out of routing, with the reason.

| Op | Parameters |
|---|---|
| `conv2d` | `cin`, `cout`, `h_in`, `w_in`, `kh`, `kw`, `sh`, `sw`, `ph`, `pw`, `act`, `residual`, `x_p64`, `y_p64` |
| `dwconv2d` | `channels`, `h_in`, `w_in`, `kh`, `kw`, `sh`, `sw`, `ph`, `pw`, `act`, `x_p64`, `y_p64` |

`act` is 0 none, 1 ReLU, 2 SiLU; `x_p64` and `y_p64` are 1 for the tensor stored
two pixels a row (the P64 kernels), 0 one pixel a row. A depthwise convolution
(`groups = channels`) is a `dwconv2d` query, a dense one a `conv2d` query. The
older channel-major kernels below answer the same queries as the pixel-major
ones (`conv2d_tm`, `dwconv2d_tm`) at a higher cost, so the pixel-major kernel
wins where both accept. They add one parameter of their own, `has_bias`, which
is no schema parameter: a query that names it reaches only the kernels that
have it, and picks among the entries below. The retired names (`in_channels`,
`out_channels`, `height`, `width`, `kernel_size`, `stride`, `padding`,
`groups`, `dilation`, `apply_relu`) are no kernel's parameters.

## Routing

The width tables below are for `has_bias=False, act=0`. Over the same ranges,
each `(has_bias, act)` combination routes to one entry of
`kernels/convolutions/registry.toml` (`conv_universal`, `pointwise_conv_unified`
and `depthwise_conv_universal` only; the other kernels take one combination):

| `has_bias` | `act` | 3x3 (`conv2d`) | Pointwise (1x1) | Depthwise, stride 1 (`dwconv2d`) |
|---|---|---|---|---|
| `False` | 0 | `conv_universal` | `pointwise_conv_unified` | `depthwise_conv_universal` |
| `True` | 1 | `conv_universal_bn_activation` | `pointwise_conv_unified_bn_activation` | `depthwise_conv_universal_bn_activation` |
| `False` | 1 | `conv_universal_bn_activation` (a zero bias) | `pointwise_conv_unified_bn_activation` (a zero bias) | `depthwise_conv_universal_relu` |
| `True` | 0 | `conv_universal_bias` | `pointwise_conv_unified_bias` | `depthwise_conv_universal_bias` |

The `_bias` entries and `depthwise_conv_universal_relu` are new in E07-20;
before it these queries were refused.

```bash
bazel run //kernels:query -- conv2d cin=8 cout=8 \
    kh=3 kw=3 sh=1 sw=1 ph=1 pw=1 \
    has_bias=false act=0 h_in=64 w_in=w --sweep w=1..640
```

**Standard conv** (`kh=kw=3, sh=sw=1`), by width, `h_in=64`:

```
w 1..128                     conv_universal
w 129..383                   (not covered)
w = 384                      conv_universal_wide384
w 385..511                   (not covered)
w = 512                      conv_universal_wide384
w 513..639                   (not covered)
w = 640                      conv_universal_wide384
```

`conv_universal_wide384` (`//kernels/convolutions/conv_universal_wide384`) takes
every width that is a multiple of 128 from 384 up, with an even `cout`.
Its program is rendered for each case from the case's values: `cpr` (column
chunks a row, `w_in / 128`) and `h_in`.

`conv_universal` and `conv_universal_bn_activation` run as
`//kernels/convolutions:conv_universal` and
`//kernels/convolutions:conv_universal_bn_activation`, two entries of
`kernels/convolutions/registry.toml` over one program,
`kernels/convolutions/conv_universal_tpl`, and answer `bazel run //kernels:query`
with the same parameters, every geometry one required. The `_bn_activation`
entry takes `act=1` with or without a bias (a zero one), and
`conv_universal_bias` (`//kernels/convolutions:conv_universal_bias`) takes
`has_bias=True, act=0`.

The pointwise and depthwise variants (`pointwise_conv_unified`,
`pointwise_conv_unified_bn_activation`, `pointwise_conv_unified_bias`,
`depthwise_conv_universal`, `depthwise_conv_universal_bn_activation`,
`depthwise_conv_universal_bias`, `depthwise_conv_universal_relu`) are entries of the same
`registry.toml` over two programs, `kernels/convolutions/pointwise_conv_tpl` and
`kernels/convolutions/depthwise_conv_tpl`, and run as
`//kernels/convolutions:<name>`. `pointwise_conv_unified_bn_activation` takes
`act=1` with or without a bias (a zero one);
`depthwise_conv_universal_bn_activation` requires both the bias and ReLU, and
`depthwise_conv_universal_relu` takes ReLU without a bias (the same program
over a zero bias).

`conv_first_layer` covers only `3x256x256 -> 16x128x128`, stride 2, bias+ReLU.
It runs as `//kernels/convolutions/conv_first_layer` and answers
`bazel run //kernels:query -- conv2d ...` with the same parameters.

**Pointwise** (`kh=kw=1`), by width, `h_in=64`:

```
w 1..128                     pointwise_conv_unified
w 129..140                   (not covered)
```

`cin` must be a multiple of 8, `cout` a multiple of 4.

**Depthwise, stride=1** (`dwconv2d`, `kh=kw=3`), by width, `h_in=64`:

```
w 1..128                     depthwise_conv_universal
w 129..140                   (not covered)
```

**Depthwise, stride=2** (`dwconv2d`, `kh=kw=3`, `sh=sw=2`), by width, `h_in=128`:

```
w 1..15                      (not covered)
w = 16                       depthwise_conv_stride2_narrow
w 17..31                     (not covered)
w = 32                       depthwise_conv_stride2_narrow
w 33..63                     (not covered)
w = 64                       depthwise_conv_stride2_narrow
w 65..127                    (not covered)
w = 128                      depthwise_conv_stride2_128
w 129..140                   (not covered)
```

**Depthwise, stride=2, `w_in=16`**, by `h_in`:

```
h 1..15                      (not covered)
h = 16                       depthwise_conv_stride2_16
h 17..31                     (not covered)
h = 32                       depthwise_conv_stride2_narrow
h 33..63                     (not covered)
h = 64                       depthwise_conv_stride2_narrow
```

At width 16 `depthwise_conv_stride2_narrow` needs a height that is a multiple
of 32. The old kernel registry (before E07) also answered it for heights 4
and 36, which its kernel then refused to build.

`kh` is 1 or 3, the convolution is dense or depthwise, and the dilation is 1.

The tables list the older kernels: where `conv2d_tm` or `dwconv2d_tm` accepts
the query too (no `has_bias` in it), they are the cheaper answer and
`bazel run //kernels:query` names them; the older kernel is then an alternative.
The compiler binds a kernel's tensors by name (`x`, `wb`, `y`): the older
kernels take their weights and bias as `filters` (or `w` and `b`) and `x` as
`[C, H, W]`, so a compiler candidate reaches one only through an adapter. The
stride-2 depthwise kernels have one (`ipu_compiler.patterns.conv2d`): a 3x3
convolution with a zero bias and no activation is also offered to them, `x` and
`out` as `[C, H, W]` and `filters = [bias | 9 taps]`, so MobileViT-S's 16x16
downsample can run on `depthwise_conv_stride2_16`.

## Tiled kernels

`conv1x1`, `conv3x3_relu` and `conv3x3_relu_cin1` (`//kernels/convolutions/<name>`)
take the `conv2d` schema's parameters (`cin`, `h_in`, `w_in`, `cout`, `kh`,
`kw`, `sh`, `sw`, `ph`, `pw`, `act`), every one required and none with a
default. They have no `has_bias`: a query that names it never reaches them.

```bash
bazel run //kernels:query -- conv2d cin=1 h_in=64 w_in=64 \
    cout=64 kh=3 kw=3 sh=1 sw=1 ph=1 pw=1 act=1
```

| Kernel | `kh`, `kw` | `ph`, `pw` | `act` | Cost | Note |
|---|---|---|---|---|---|
| `conv1x1` | 1 | 0 | 0 | 1 | bias added, no ReLU |
| `conv3x3_relu` | 3 | 1 | 1 | 2 | |
| `conv3x3_relu_cin1` | 3 | 1 | 1 | 1 | `cin = 1` only; preferred over `conv3x3_relu` there |

Each takes `x` (`[cin, h_in, w_in]`), `w` (`[cout, cin, k, k]`) and `b`
(`[cout]`), and writes `y` (`[cout, h_in, w_in]`), all FP32. The program's tiled
layout (one row per channel, padded row and column tile; the 3x3 kernels' tiles
carry a one-column halo) is the family's pack transforms
(`kernels/convolutions/pack.py`).

## Stride-2 depthwise

`depthwise_conv_stride2_narrow`, `depthwise_conv_stride2_128` and
`depthwise_conv_stride2_16` (`//kernels/convolutions/<name>`) run two programs
on one machine state (each kernel's `stages.py`). Stage 1 runs
`depthwise_conv_tpl`'s program (the plain `depthwise_conv_universal` one) at
full resolution into a scratch region; stage 2, the kernel's own program,
decimates it with `ACC.STRIDE` into the output `out`. The run's cycles are the
two stages' sum, and `--debug` stops in both. `depthwise_conv_stride2_16`
packs two channels per output chunk. None takes a bias or ReLU.

## `residual_add`

Elementwise `y = a + b` over `[channels, height, width]` FP32, one channel per
128-element row: `//kernels/elementwise/residual_add` (E07-06). Queried by
`num_channels` (at most 1024):

```bash
bazel run //kernels:query -- residual_add num_channels=64
bazel run //kernels/elementwise/residual_add -- --benchmark
```

## Data layout

`input_path` / `output_path`: raw `[channels, height, width]` float32.
`kernel_path`: `[out, in / groups, k, k]` float32. `bias_path` (bias kernels):
`[cout]` float32.
