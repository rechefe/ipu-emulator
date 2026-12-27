"""resize_bilinear_tm: the cycle count pinned to walk.py's replay and, at
reduced DPT shapes, to literal emulator counts; a hand-made ramp against
torch's F.interpolate and against the exact interpolated ramp; the
one-binary rule."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.chain import Chain
from ipu_harness.cycles import cycle_formula
from ipu_harness.manifest import load_manifest
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
HERE = Path(__file__).parent

_spec = importlib.util.spec_from_file_location("resize_bilinear_tm_walk", HERE / "walk.py")
WALK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(WALK)


expected_cycles = cycle_formula(load_manifest(Path(__file__).parent))


def shape(c, n_in, n_out, align=1):
    return {
        "channels": c,
        "h_in": n_in,
        "w_in": n_in,
        "h_out": n_out,
        "w_out": n_out,
        "align_corners": align,
    }


#: Emulator counts at reduced Depth Anything V2 DPT shapes (the RefineNet
#: size= upsample 19 -> 37 at 4 -> 7 rows; a 70-wide output in chunks).
MEASURED = {
    "dpt_size[align_corners=0]": 880,
    "dpt_size[align_corners=1]": 880,
    "chunks[align_corners=1]": 1_174,
}


@pytest.mark.parametrize("name", sorted(MEASURED))
def test_reduced_model_shapes_at_their_measured_cycles(cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    assert result.cycles == MEASURED[name], (name, result.cycles)


@pytest.mark.parametrize("align", [0, 1])
def test_a_ramp_matches_f_interpolate(kernel, align):
    """x[h, w, c] = 3 h - 2 w + c / 8 + 1 (5 x 6 x 130: 2 tiles) to 9 x 11.
    Bilinear interpolation reproduces a ramp: with align_corners 1 the output
    is the ramp at the sample point, h (h_in - 1) / (h_out - 1), exactly."""
    hi, wi, ho, wo, ch = 5, 6, 9, 11, 130
    h, w, c = np.meshgrid(np.arange(hi), np.arange(wi), np.arange(ch), indexing="ij")
    x = (3.0 * h - 2.0 * w + c / 8.0 + 1.0).astype(np.float32)
    p = {"channels": ch, "h_in": hi, "w_in": wi, "h_out": ho, "w_out": wo, "align_corners": align}
    step = Chain(FP32).run(kernel, p, {"x": x})
    assert step.result.passed, step.result.describe()
    y = np.asarray(step.result.outputs["y"], dtype=np.float64)
    want = F.interpolate(
        torch.from_numpy(x.astype(np.float64)).permute(2, 0, 1)[None],
        size=(ho, wo),
        mode="bilinear",
        align_corners=bool(align),
    )[0].permute(1, 2, 0)
    np.testing.assert_allclose(y, want.numpy(), rtol=1e-5, atol=1e-4)
    if align:
        oy, ox, oc = np.meshgrid(np.arange(ho), np.arange(wo), np.arange(ch), indexing="ij")
        ramp = 3.0 * oy * (hi - 1) / (ho - 1) - 2.0 * ox * (wi - 1) / (wo - 1) + oc / 8.0 + 1.0
        np.testing.assert_allclose(y, ramp, rtol=1e-5, atol=1e-4)
    assert y.std() > 1.0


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
