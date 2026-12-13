"""groupnorm_mish_tm on conv2d_tm_c64's P64 map (``w64 = W``), in place.

* P64 runs the words of the one-tile run it is stored as (2C lanes, cpg * 2
  a group, T = H * w2 rows), plus 2 H + 5 for an odd W's pad correction:
  the exact cycle formula, checked against that run;
* the pad halves hold junk (pack.py): an odd-width case passing its golden
  proves the correction takes them out of the statistics;
* a one-tile, T >= 2, plain run costs ``48 + 4 T + 7 G`` (checked here on
  the twin runs), so Diffusion Policy's layer1 GroupNorm (19 x 19 x 64,
  GroupNorm(4) + ReLU: T = 190 rows) is 48 + 760 + 28 + 43 = 879 cycles.
"""

from __future__ import annotations

import dataclasses

from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32


def _twin(case):
    """The row-major one-tile case P64 ``case`` is stored as."""
    v = dict(case.values)
    w = v.pop("w64")
    h, w2 = v["T"] // w, (w + 1) // 2
    v.update(channels=2 * v["channels"], T=h * w2)
    return dataclasses.replace(case, name=case.name + "-twin", values=v), h, w % 2


def plain_one_tile(rows, groups):
    """A one-tile, T >= 2 run without film (any act)."""
    return 48 + 4 * rows + 7 * groups


def test_p64_runs_its_twin_plus_the_pad_correction(cases, run_case):
    p64 = [c for c in cases if c.name.startswith("p64")]
    assert len(p64) >= 6
    for case in p64:
        result = run_case(case, FP32)
        assert result.passed, (case.name, result.describe())
        twin, h, odd = _twin(case)
        base = run_case(twin, FP32)
        assert base.passed, (twin.name, base.describe())
        assert result.cycles == base.cycles + odd * (2 * h + 5), (case.name, result.cycles)
        v = twin.values
        if v["T"] >= 2 and not v.get("film", False):
            assert base.cycles == plain_one_tile(v["T"], v["groups"]), (twin.name, base.cycles)


def test_dp_layer1_cycles(cases, run_case):
    (case,) = [c for c in cases if c.name == "p64_dp"]
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    assert result.cycles == plain_one_tile(190, 4) + 2 * 19 + 5 == 879
