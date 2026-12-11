"""groupnorm_mish's cycles and MULT occupancy, pinned against the emulator.

The count is derived from the program's words (groupnorm_mish.asm, STAGES),
with C channels, G groups, tiles = ceil(C / 128) and S segments (group x
128-channel tile intersections):

    S0 4, S1 2 C + G, S2 10 + [tiles = 1],
    W2 1 + S + G + 2 tiles - 1 + [tiles > 1],
    W3 4 + S + G + 3 tiles - 2 + [tiles > 1],
    E  plain 7 + 2 C + 2 tiles + [tiles > 1]; film adds 2 C + 4 tiles

    cycles = 24 + 4 C + 3 G + 2 S + 7 tiles + 2 [tiles > 1] + film (2 C + 4 tiles)

T is in the lanes, so it costs nothing. The 4 C is the MULT floor (two
stats products and two z products a channel row; film two more).
"""

from __future__ import annotations

import pytest

from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


def segments(channels: int, groups: int) -> int:
    """Pieces of [0, C) cut at every group end and every 128-channel tile end."""
    cpg = channels // groups
    cuts = {k * cpg for k in range(1, groups)} | set(range(LANES, channels, LANES))
    return len(cuts) + 1


def expected_cycles(channels: int, groups: int, film: bool) -> int:
    tiles = -(-channels // LANES)
    multi = int(tiles > 1)
    plain = 24 + 4 * channels + 3 * groups + 2 * segments(channels, groups)
    plain += 7 * tiles + 2 * multi
    return plain + (2 * channels + 4 * tiles if film else 0)


def test_the_header_table():
    """groupnorm_mish.asm's CYCLES table, from the formula (the runs below pin it)."""
    assert expected_cycles(512, 8, False) == 2142
    assert expected_cycles(512, 8, True) == 3182
    assert expected_cycles(1024, 8, False) == 4218
    assert expected_cycles(1024, 8, True) == 6298
    assert expected_cycles(2048, 8, False) == 8386
    assert expected_cycles(2048, 8, True) == 12546
    assert expected_cycles(4096, 8, False) == 16722


def test_cycles_follow_the_formula(cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        v = case.values
        want = expected_cycles(v["channels"], v["groups"], v["film"])
        assert result.cycles == want, (case.name, result.cycles, want)


@pytest.mark.parametrize(
    "name", ["default", "dp3[channels=2048,film=false]", "widest[film=false]", "widest[film=true]"]
)
def test_mult_is_busy_97_to_99_percent(cases, run_case, name):
    """The header's "MULT is busy 97-99% of the run" at DP3's shapes."""
    (case,) = [c for c in cases if c.name == name]
    stats = run_case(case, FP32).stats
    assert 0.97 <= stats.mult_active_cycles / stats.cycles <= 0.99, name
