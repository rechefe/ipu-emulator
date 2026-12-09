"""groupnorm_mish_tm on the Cosmos CV8x8x8 encoder's GroupNorm(32) + swish.

Cosmos normalizes each ResnetBlock3d input over the whole (T, H, W) clip:
the frames stacked as one pixel-major map (conv2d_tm_agg's layout, T =
frames * H * W rows) is this kernel's x with no conversion, act 3 = swish
(act 0 for the attention blocks' plain GroupNorm: the same words).

* the cycles are ``48 + 4 T tiles + 7 G + tile_extra``, tile_extra 0 / 7 /
  17 for 1 / 2 / 4 tiles (measured, the four real shapes below);
* the model mapping's estimate was ``8 T tiles + 40`` (cosmos_detail.py,
  "[E] 8 cycles a (token, tile) row"): the kernel is under half of it.
"""

from __future__ import annotations

from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32

TILE_EXTRA = {1: 0, 2: 7, 4: 17}

#: (channels, T): the measured cycles; T = 5 x 64 x 64 (level 0) or 3 x 32 x 32.
REAL = {
    (128, 20480): 82_192,
    (256, 20480): 164_119,
    (256, 3072): 24_855,
    (512, 3072): 49_441,
}


def formula(channels, rows, groups):
    tiles = -(-channels // 128)
    return 48 + 4 * rows * tiles + 7 * groups + TILE_EXTRA[tiles]


def estimate(channels, rows):
    """The mapping's [E] figure this replaces."""
    return 8 * rows * -(-channels // 128) + 40


def test_real_shapes_formula_and_old_estimate():
    for (c, t), cycles in REAL.items():
        assert formula(c, t, 32) == cycles, (c, t)
        assert cycles < estimate(c, t) / 2 + 300, (c, t)


def _run(cases, run_case, prefix):
    runs = [c for c in cases if c.name == prefix or c.name.startswith(prefix + "[")]
    for case in runs:
        result = run_case(case, FP32)
        assert result.passed, (case.name, result.describe())
        v = case.values
        assert result.cycles == formula(v["channels"], v["T"], v["groups"]), (
            case.name,
            result.cycles,
        )
        if (v["channels"], v["T"]) in REAL:
            assert result.cycles == REAL[v["channels"], v["T"]], (case.name, result.cycles)
    return runs


def test_cosmos_small(cases, run_case):
    """Default tier: the real shapes' words (32 groups of 16, 4 tiles) at T 64."""
    assert len(_run(cases, run_case, "cosmos_small")) in (0, 2)  # 0: another tier


def test_cosmos_real_shapes(cases, run_case):
    """Nightly tier: the real shapes run (golden and cycles)."""
    runs = _run(cases, run_case, "cosmos") + _run(cases, run_case, "cosmos_l0")
    assert len(runs) in (0, 4)  # 0: another tier
