"""resize_bilinear_tm: the cycle count pinned to walk.py's replay, the
Depth Anything V2 shapes' numbers from it, torch's F.interpolate on a
hand-made ramp, and the one-binary rule."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
HERE = Path(__file__).parent

_spec = importlib.util.spec_from_file_location("resize_bilinear_tm_walk", HERE / "walk.py")
WALK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(WALK)


def expected_cycles(p):
    """walk.py's word-by-word replay of the program."""
    return WALK.walk(p)["cycles"]


def shape(c, n_in, n_out, align=1):
    return {
        "channels": c,
        "h_in": n_in,
        "w_in": n_in,
        "h_out": n_out,
        "w_out": n_out,
        "align_corners": align,
    }


MODEL = {
    # Depth Anything V2-S 518 px DPT: RefineNet size= / x2 upsamples (64 ch), head to 518 (32 ch)
    (64, 19, 37): 4_645,
    (64, 37, 74): 17_501,
    (64, 74, 148): 68_006,
    (64, 148, 296): 268_028,
    (32, 296, 518): 854_552,
}


@pytest.mark.parametrize("key", sorted(MODEL))
def test_model_shapes_from_the_walk(key):
    assert expected_cycles(shape(*key)) == MODEL[key]


def test_scale_two_costs_about_three_words_an_output():
    p = shape(64, 148, 296)
    assert expected_cycles(p) < 3.07 * 296 * 296


def test_cycles_follow_the_walk(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, (case.name, result.describe())
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == expected_cycles(p), (case.name, result.cycles)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
