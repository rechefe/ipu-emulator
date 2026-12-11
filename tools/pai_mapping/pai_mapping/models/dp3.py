"""DP3 (3D Diffusion Policy), one inference = the point encoder once and 10 UNet denoising steps, FP32, 1 GHz.

Config: PointNetEncoderXYZ (3 -> 64 -> 128 -> 256 with LayerNorm + ReLU, max over each frame's
points, final projection 256 -> 64 + LayerNorm) on 2 observation frames x 512 points, a state MLP
24 -> 64 -> 64; a ConditionalUnet1D (diffusion-policy style) with down dims 512 / 1024 / 2048,
kernel 5, GroupNorm(8), FiLM, horizon 16, action dim 26, step embedding 128 + global condition
256 (cond dim 384). The UNet's convolutions are counted over the zero-padded input, so the MACs
(and the "SOL") are the nominal ones: the time-major kernels clip the padding taps, which is why
the utilization passes 100 percent (98.9 percent of the real-tap SOL).

Route: conv1d_tm (the 1x1 residual convolutions too), conv_transpose1d_tm for the upsample,
gemv_act for the one-token MLPs (the FiLM encoder takes Mish on its input), pointnet_layer and
maxpool_points for the encoder. GroupNorm + Mish at the UNet's shapes: the kernel's pinned
cycles (``DP3_CYCLES``, plain 512 x 16 from its benchmark); [E] (512, 8) and (1024, 4) have no
measured point and take the nearest, (1024, 8).
"""

from __future__ import annotations

from pai_mapping.core import Model, cycles_of, kernel_test, taps, unet_gn_cycles

ID = "dp3"
TITLE = "DP3 (point encoder + 10 UNet steps)"

A, T0, K, STEPS, COND = 26, 16, 5, 10, 384
DIMS = (A, 512, 1024, 2048)


class _Unet:
    def __init__(self, m: Model, calls: int) -> None:
        self.m, self.n = m, calls
        self.conv_cycles = cycles_of("convolutions", "conv1d_tm")

    def conv(self, name: str, cin: int, cout: int, t: int, ksp: tuple[int, int, int]) -> int:
        k, stride, pad = ksp
        t_out = (t + 2 * pad - k) // stride + 1
        cyc = self.conv_cycles(cin, cout, t, k, stride, pad)
        self.m.add(name, "conv1d_tm", self.n, cyc, cin * cout * taps(t, k, stride, pad))
        return t_out

    def gn(self, name: str, channels: int, t: int, film: bool) -> None:
        cyc, tag = unet_gn_cycles(channels, t, film)
        self.m.add(f"{name} GroupNorm+Mish" + (" +FiLM" if film else "") + tag,
                   "groupnorm_mish_tm", self.n, cyc, 0, tag)  # fmt: skip

    def film(self, name: str, out: int) -> None:
        cyc = cycles_of("linear", "gemv_act")(1, COND, 2 * out, 2, 0)
        self.m.add(f"{name} FiLM cond encoder Mish+Linear {COND}->{2 * out}", "gemv_act", self.n,
                   cyc, COND * 2 * out)  # fmt: skip

    def resblock(self, name: str, cin: int, cout: int, t: int) -> None:
        self.conv(f"{name} conv1 {cin}->{cout}", cin, cout, t, (K, 1, K // 2))
        self.gn(f"{name} block0", cout, t, True)
        self.conv(f"{name} conv2 {cout}->{cout}", cout, cout, t, (K, 1, K // 2))
        self.gn(f"{name} block1", cout, t, False)
        self.film(name, cout)
        if cin != cout:
            self.conv(f"{name} residual 1x1 {cin}->{cout}", cin, cout, t, (1, 1, 0))


def _encoder(m: Model) -> None:
    m.at("Obs encoder (once)")
    layer = kernel_test("linear", "pointnet_layer").cycle_model
    pool = kernel_test("pooling", "maxpool_points").cycle_model
    points = 2 * 512
    for cin, cout in ((3, 64), (64, 128), (128, 256)):
        m.add(f"pointnet_layer {cin}->{cout} ({points} points)", "pointnet_layer", 1,
              layer(cin, cout, points), cin * cout * points)  # fmt: skip
    m.add("maxpool_points 256 channels, 2 frames", "maxpool_points", 1, pool(256, 2, 512))
    gemv = cycles_of("linear", "gemv_act")
    m.add("final_projection 256->64 (batch 2)", "gemv_act", 1, gemv(2, 256, 64, 0, 0), 2 * 256 * 64)
    ln = cycles_of("normalize", "layernorm_rows")
    m.add("final_projection LayerNorm(64) (batch 2)", "layernorm_rows", 1, ln(2, 64))
    m.add("state_mlp 24->64 relu (batch 2)", "gemv_act", 1, gemv(2, 24, 64, 0, 1), 2 * 24 * 64)
    m.add("state_mlp 64->64 (batch 2)", "gemv_act", 1, gemv(2, 64, 64, 0, 0), 2 * 64 * 64)


def _unet(m: Model) -> None:
    m.at("UNet denoising steps (x10)")
    u = _Unet(m, STEPS)
    gemv = cycles_of("linear", "gemv_act")
    m.add("timestep MLP 128->512 Mish", "gemv_act", STEPS, gemv(1, 128, 512, 0, 2), 128 * 512)
    m.add("timestep MLP 512->128", "gemv_act", STEPS, gemv(1, 512, 128, 0, 0), 512 * 128)
    t, pairs = T0, list(zip(DIMS[:-1], DIMS[1:], strict=True))
    for i, (a, b) in enumerate(pairs):
        u.resblock(f"down{i}.0 @{t}", a, b, t)
        u.resblock(f"down{i}.1 @{t}", b, b, t)
        if i < len(pairs) - 1:
            t = u.conv(f"down{i} downsample {b}", b, b, t, (3, 2, 1))
    for j in range(2):
        u.resblock(f"mid{j} @{t}", 2048, 2048, t)
    convt = cycles_of("convolutions", "conv_transpose1d_tm")
    for i, (a, b) in enumerate(reversed(pairs[1:])):
        u.resblock(f"up{i}.0 @{t}", 2 * b, a, t)
        u.resblock(f"up{i}.1 @{t}", a, a, t)
        m.add(f"up{i} ConvTranspose1d {a}->{a} @{t}", "conv_transpose1d_tm", STEPS,
              convt(a, a, t), a * a * 2 * 2 * t)  # fmt: skip
        t *= 2
    u.conv("final conv 512->512", 512, 512, t, (K, 1, K // 2))
    u.gn("final conv", 512, t, False)
    u.conv("final 1x1 512->26", 512, A, t, (1, 1, 0))


def build() -> Model:
    m = Model(TITLE)
    _encoder(m)
    _unet(m)
    return m
