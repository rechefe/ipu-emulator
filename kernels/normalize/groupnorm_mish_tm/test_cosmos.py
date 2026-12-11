"""groupnorm_mish_tm on the Cosmos CV8x8x8 encoder's GroupNorm(32) + swish.

Cosmos normalizes each ResnetBlock3d input over the whole (T, H, W) clip:
the frames stacked as one pixel-major map (conv2d_tm_agg's layout, T =
frames * H * W rows) is this kernel's x with no conversion, act 3 = swish
(act 0 for the attention blocks' plain GroupNorm: the same words).

The cycles are ``48 + 4 T tiles + 7 G + tile_extra``, tile_extra 0 / 7 / 17
for 1 / 2 / 4 tiles. The default tier pins the formula against the emulator
on cosmos_small (32 groups over 1, 2 and 4 tiles at T 64, both acts). The
real shapes (cases cosmos and cosmos_l0, T 3072 and 20480) are nightly
cases, and a folder's own tests run in the default tier only, so their
figures below are the formula's: the nightly run checks their outputs
against the golden, and ``REAL`` matched the emulator when the cases were
measured by hand.
"""

from __future__ import annotations

from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32

TILE_EXTRA = {1: 0, 2: 7, 4: 17}

#: (channels, T): cycles; T = 5 x 64 x 64 (level 0) or 3 x 32 x 32.
REAL = {
    (128, 20480): 82_192,
    (256, 20480): 164_119,
    (256, 3072): 24_855,
    (512, 3072): 49_441,
}


def formula(channels, rows, groups):
    tiles = -(-channels // 128)
    return 48 + 4 * rows * tiles + 7 * groups + TILE_EXTRA[tiles]


def test_real_shapes_from_the_formula():
    for (c, t), cycles in REAL.items():
        assert formula(c, t, 32) == cycles, (c, t)


def test_cosmos_small_follows_the_formula(cases, run_case):
    runs = [c for c in cases if c.name.startswith("cosmos_small[")]
    assert len(runs) == 6, [c.name for c in runs]  # 3 widths x 2 acts
    for case in runs:
        result = run_case(case, FP32)
        assert result.passed, (case.name, result.describe())
        v = case.values
        assert result.cycles == formula(v["channels"], v["T"], v["groups"]), (
            case.name,
            result.cycles,
        )
