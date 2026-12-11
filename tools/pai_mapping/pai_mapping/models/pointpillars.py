"""PointPillars (KITTI, OpenPCDet ``pointpillar.yaml``), FP32, 1 GHz. [M]: partly recalled.

Range x 0..69.12, y -39.68..39.68 m, pillar 0.16 m -> BEV grid 496 x 432; at most
12,000 non-empty pillars of MAX_POINTS_PER_VOXEL = 32 points (OpenPCDet; the paper's N is 100),
9 features a point. PFN: Linear 9->64 +
BN + ReLU, max over the points. Backbone (SECOND): block1 4 x conv3x3 64 @248x216,
block2 6 x 128 @124x108, block3 6 x 256 @62x54 (first of each stride 2); neck: ConvT
64->128 k1, 128->128 k2, 256->128 k4 to 248x216, concat 384; SSD head 1x1 384->72.

Route: pfn_pillar for the PFN (4 feature rows + 1 stats row a pillar, the host's
voxelization provides them), conv_transpose2d_tm for the neck deconvs, the head as
three 1x1 convs chained with the residual accumulate. [E] canvas zeroing 1 cycle a
pixel row; pixel-shuffle-free (conv_transpose2d_tm writes the upsampled rows);
sigmoid / softmax on the head. Voxelization, NMS and box decode are HOST.
"""

from __future__ import annotations

from pai_mapping.core import Conv, Model, cdiv, kernel_test

ID = "pointpillars"
TITLE = "PointPillars (KITTI, 12,000 pillars x 32 points, 496x432 BEV)"

PILLARS, POINTS, H, W = 12000, 32, 496, 432
PFN, SCATTER, BACKBONE, NECK, HEAD = (
    "Pillar feature net",
    "Scatter to BEV",
    "Backbone (3 blocks)",
    "Neck (deconvs)",
    "SSD head + decode",
)


def _pfn_cycles(pillars: int, cout: int) -> int:
    return kernel_test("linear", "pfn_pillar").cycle_model(pillars, cout)


def _backbone(m: Model) -> list[tuple[int, int]]:
    """Three blocks; returns each block's output (h, w)."""
    m.at(BACKBONE)
    h, w, cin, outs = H, W, 64, []
    for nb, co in ((4, 64), (6, 128), (6, 256)):
        for i in range(nb):
            conv = Conv(cin if i == 0 else co, co, h, w, 3, 2 if i == 0 else 1, 1, act=1)
            ho, wo = conv.out
            m.conv(f"conv3x3 {conv.cin}->{co} s{conv.stride} @{ho}x{wo}", conv)
            h, w, cin = ho, wo, co
        outs.append((h, w))
    return outs


def _neck(m: Model, outs: list[tuple[int, int]]) -> None:
    (h1, w1), (h2, w2), (h3, w3) = outs
    m.at(NECK)
    m.conv(f"deconv 64->128 k1 @{h1}x{w1}", Conv(64, 128, h1, w1, 1, 1, 0, act=1))
    m.convt(f"deconv 128->128 k2 s2 @{h2}x{w2}", 128, 128, (h2, w2, 2))
    m.convt(f"deconv 256->128 k4 s4 @{h3}x{w3}", 256, 128, (h3, w3, 4))


def _head(m: Model, h: int, w: int) -> None:
    m.at(HEAD)
    for i in range(3):
        conv = Conv(128, 72, h, w, 1, 1, 0, res=1 if i else 0)
        m.conv(f"head 1x1 128->72 (partial {i}, residual-chained)", conv)
    m.add(
        f"sigmoid cls ({h * w} px x 18) + dir softmax [E]",
        "[E] ACTIVATE rows",
        1,
        3 * h * w,
        0,
        " [E]",
    )
    m.add("NMS + box decode + score threshold: HOST", "HOST", 1, 0)


def build() -> Model:
    m = Model(TITLE)
    macs = PILLARS * POINTS * 9 * 64  # the real 9 -> 64 MACs; the kernel's fold does fewer
    m.at(PFN).add(
        "PFN on 12,000 pillars (4 feature rows + stats row)",
        "pfn_pillar",
        1,
        _pfn_cycles(PILLARS, 64),
        macs,
    )
    m.at(SCATTER)
    m.add("zero the canvas 214,272 pixel rows [E]", "[E] row stores", 1, H * W, 0, " [E]")
    m.add(
        "scatter 12,000 pillar rows (host indices)",
        "gather_rows scatter",
        1,
        cdiv(PILLARS, 15) * (3 + 15 * 2),
    )
    outs = _backbone(m)
    _neck(m, outs)
    _head(m, *outs[0])
    return m
