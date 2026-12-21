"""Diffusion Policy (CNN, hybrid image), one inference, FP32, 1 GHz.

Default: the robomimic setup, 2 cameras cropped to 76 px, 2 observation steps (4 images an
inference), a ResNet-18 with GroupNorm and a spatial-softmax head, ConditionalUnet1D with down
dims 512 / 1024 / 2048 (kernel 5, GroupNorm, FiLM, horizon 16), action dim 10, 100 DDPM steps.
Variants: ``ddim10`` (10 DDIM steps), ``pusht`` (Push-T, 1 camera cropped to 84 px, action dim
2, 100 DDPM steps) and ``pusht_ddim10``.

Route: the ResNet stem as a host-im2col gemm_tm with GroupNorm (4 groups) + relu, layer 1 on
the P64 layout (conv2d_tm_c64b at even sizes, conv2d_tm_c64 at 19 x 19 / 21 x 21) with the
`w64` GroupNorm, the other stages on conv2d_tm, block exits on gated_residual_rows (relu),
the keypoint head on gemm_tm + spatial_softmax_tm; the UNet on conv1d_tm, groupnorm_mish_tm (with
FiLM), conv_transpose1d_tm, gemv_act, the ResBlock exit add on gated_residual_rows (gate 1).
GroupNorm is groupnorm_mish_tm's formula (the encoder's) and its pinned DP3 cycles (the UNet's);
the UNet points the kernel does not pin are tagged [E] (``core.UNPINNED_UNET_GN``). [E] The scheduler's ``scale`` is 5 rows + 2 cycles
(measured on the emulator, no kernel test pins it).
"""

from __future__ import annotations

from pai_mapping.core import (
    Conv,
    Model,
    cycles_of,
    gated_residual_cycles,
    gn_cycles,
    pool_cycles,
    taps,
    unet_gn_cycles,
)

ID = "diffusion_policy"
TITLE = "Diffusion Policy (robomimic, 2 cameras, 100 DDPM steps)"
VARIANTS = {
    "ddim10": "robomimic, 10 DDIM steps",
    "pusht": "Push-T, 1 camera, 100 DDPM steps",
    "pusht_ddim10": "Push-T, 10 DDIM steps",
}

ENC = "ResNet-18 image"
UNET = "UNet1D step"


def _encoder(m: Model, crop: int, images: int) -> None:
    m.at(ENC)
    h1 = (crop + 6 - 7) // 2 + 1
    hp = (h1 + 2 - 3) // 2 + 1
    h2 = hp
    sizes = []
    for _ in range(3):
        h2 = (h2 + 2 - 3) // 2 + 1
        sizes.append(h2)
    h2, h3, h4 = sizes
    m.gemm("stem 7x7 s2 3->64 (host im2col)", (h1 * h1, 147, 64), images, has_bias=True)
    m.add("stem GN+relu", "groupnorm_mish_tm act=relu", images, gn_cycles(128, h1 * h1, 4))
    m.add("maxpool 3x3 s2 -> P64", "maxpool2d_tm", images, pool_cycles(64, h1, h1))
    m.conv("layer1 conv 3x3 64->64 (x4)", Conv(64, 64, hp, hp, cm=False), 4 * images)
    w2 = (hp + 1) // 2
    m.add("layer1 GN (x4)", "groupnorm_mish_tm w64 (P64)", 4 * images,
          gn_cycles(128, hp * w2, 4) + (hp % 2) * (2 * hp + 5))  # fmt: skip
    m.add("layer1 add+relu (x2)", "gated_residual_rows act=relu (P64, 128 lanes)", 2 * images,
          gated_residual_cycles(hp * w2, 128))  # fmt: skip
    cin = 64
    for li, (cout, hin, ho) in enumerate(((128, hp, h2), (256, h2, h3), (512, h3, h4)), start=2):
        m.conv(
            f"layer{li}.0 conv1 3x3 s2 {cin}->{cout}",
            Conv(cin, cout, hin, hin, 3, 2, 1, cm=False),
            images,
        )
        m.conv(
            f"layer{li}.0 downsample 1x1 s2", Conv(cin, cout, hin, hin, 1, 2, 0, cm=False), images
        )
        m.conv(
            f"layer{li} conv 3x3 {cout}->{cout} (x3)",
            Conv(cout, cout, ho, ho, cm=False),
            3 * images,
        )
        m.add(f"layer{li} GN (x5 incl. downsample)", "groupnorm_mish_tm (emulator run)", 5 * images,
              gn_cycles(cout, ho * ho, cout // 16))  # fmt: skip
        m.add(f"layer{li} add+relu (x2)", "gated_residual_rows act=relu", 2 * images,
              gated_residual_cycles(ho * ho, cout))  # fmt: skip
        cin = cout
    n = h4 * h4
    m.gemm("spatial softmax: keypoint 1x1 512->32", (n, 512, 32), images, has_bias=True)
    ss = cycles_of("softmax", "spatial_softmax_tm")(32, h4, h4)
    m.add("spatial softmax: softmax + E[x], E[y]", "spatial_softmax_tm", images, ss)


def _unet(m: Model, adim: int, cond: int, steps: int) -> None:
    m.at(UNET)
    conv1d = cycles_of("convolutions", "conv1d_tm")
    gemv = cycles_of("linear", "gemv_act")
    convt = cycles_of("convolutions", "conv_transpose1d_tm")

    def conv(name: str, cin: int, cout: int, t: int, ksp: tuple[int, int, int]) -> None:
        k, s, p = ksp
        macs = cin * cout * taps(t, k, s, p)
        m.add(name, "conv1d_tm", steps, conv1d(cin, cout, t, k, s, p), macs)

    m.add("timestep MLP 128->512 (Mish)", "gemv_act", steps, gemv(1, 128, 512, 0, 2), 128 * 512)
    m.add("timestep MLP 512->128", "gemv_act", steps, gemv(1, 512, 128, 0, 0), 512 * 128)
    blocks = [("down0", adim, 512, 16), ("down0", 512, 512, 16), ("down1", 512, 1024, 8),
              ("down1", 1024, 1024, 8), ("down2", 1024, 2048, 4), ("down2", 2048, 2048, 4),
              ("mid", 2048, 2048, 4), ("mid", 2048, 2048, 4), ("up0", 4096, 1024, 4),
              ("up0", 1024, 1024, 4), ("up1", 2048, 512, 8), ("up1", 512, 512, 8)]  # fmt: skip
    for lvl, ci, co, t in blocks:
        conv(f"{lvl} ResBlock {ci}->{co} conv k5 (block0)", ci, co, t, (5, 1, 2))
        cyc, tag = unet_gn_cycles(co, t, True)
        m.add(
            f"{lvl} ResBlock {ci}->{co} GN+Mish+FiLM", "groupnorm_mish_tm film", steps, cyc, 0, tag
        )
        conv(f"{lvl} ResBlock {co}->{co} conv k5 (block1)", co, co, t, (5, 1, 2))
        cyc, tag = unet_gn_cycles(co, t, False)
        m.add(f"{lvl} ResBlock {co} GN+Mish", "groupnorm_mish_tm", steps, cyc, 0, tag)
        if ci != co:
            conv(f"{lvl} ResBlock {ci}->{co} residual 1x1", ci, co, t, (1, 1, 0))
        m.add(f"{lvl} ResBlock {co} residual add (out = block2 + res)", "gated_residual_rows (gate 1)",
              steps, gated_residual_cycles(t, co))  # fmt: skip
        m.add(f"{lvl} ResBlock {co} FiLM cond Mish+Linear {cond}->{2 * co}", "gemv_act", steps,
              gemv(1, cond, 2 * co, 2, 0), cond * 2 * co)  # fmt: skip
    for c, t in ((512, 16), (1024, 8)):
        conv(f"down Conv1d k3 s2 {c}", c, c, t, (3, 2, 1))
    for c, t in ((1024, 4), (512, 8)):
        m.add(f"up ConvTranspose1d k4 s2 {c}", "conv_transpose1d_tm", steps, convt(c, c, t),
              c * c * 2 * (2 * t - 1))  # fmt: skip
    conv("final Conv1dBlock 512 k5 conv", 512, 512, 16, (5, 1, 2))
    m.add("final GN+Mish", "groupnorm_mish_tm", steps, unet_gn_cycles(512, 16, False)[0])
    conv("final Conv1d 1x1 512->adim", 512, adim, 16, (1, 1, 0))
    # scheduler: scale (5 rows + 2, measured) + gated_residual_rows; DDPM adds the noise term.
    res = gated_residual_cycles(16, adim)
    m.add("scheduler update: scale [E] + gated_residual_rows" + (" x2 (DDPM)" if steps == 100 else ""),
          "scale + gated_residual_rows", steps, 5 * 16 + 2 + res * (2 if steps == 100 else 1), 0, " [E]")  # fmt: skip


def _build(robomimic: bool, steps: int) -> Model:
    crop, cams, adim, low = (76, 2, 10, 9) if robomimic else (84, 1, 2, 2)
    images = 2 * cams
    m = Model(TITLE)
    _encoder(m, crop, images)
    _unet(m, adim, 128 + 2 * (cams * 64 + low), steps)
    return m


def build() -> Model:
    return _build(True, 100)


def ddim10() -> Model:
    return _build(True, 10)


def pusht() -> Model:
    return _build(False, 100)


def pusht_ddim10() -> Model:
    return _build(False, 10)
