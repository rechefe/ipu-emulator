"""groupnorm_cm: the cycle formula pinned, the pad ring stored zero (so y
feeds pwconv2d_cm / dwconv2d_cm), the output normalised per group, the model
shapes from the formula, the shape limits, and the one-binary rule."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.params import PlanError, plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128
HERE = Path(__file__).parent

_spec = importlib.util.spec_from_file_location("groupnorm_cm_pack", HERE / "pack.py")
PACK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PACK)

NAMES = ["default", "acts", "tiles", "odd"]


def expected_cycles(p):
    """The header's count: stats, final, spread, apply."""
    c, g = p["channels"], p["groups"]
    nb = PACK.geometry(p)["nb"]
    tiles = -(-c // LANES)
    return 19 + p["act"] + 4 * c * nb + 3 * c + 3 * g + 16 * tiles


def shape(c, g, hw, act=3, pad=1):
    return {"channels": c, "groups": g, "h": hw, "w": hw, "pad": pad, "act": act}


def test_model_shapes_from_the_formula():
    assert expected_cycles(shape(32, 2, 48)) == 2_700  # groupnorm_mish_tm 9 278
    assert expected_cycles(shape(96, 6, 48)) == 8_024  # 9 306
    assert expected_cycles(shape(144, 9, 24)) == 3_969  # 4 726


@pytest.mark.parametrize("name", NAMES)
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == expected_cycles(p), (case.name, result.cycles)


@pytest.mark.parametrize("name", ["default", "tiles"])
def test_pad_ring_zero_and_groups_normalised(kernel, cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    p = plan.params
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    nb = PACK.geometry(p)["nb"]
    raw = np.frombuffer(result.raw_outputs["y"], dtype=np.float32)
    flat = raw[: p["channels"] * nb * LANES].reshape(p["channels"], nb * LANES)
    ring = np.ones(nb * LANES, dtype=bool)
    ring[PACK.pixel_index(p).ravel()] = False
    assert np.all(flat[:, ring] == 0.0)
    if p["act"] == 0:  # undo gamma / beta: each group has mean 0, variance 1
        t = inputs_for(case, plan).tensors
        y = np.asarray(result.outputs["y"], dtype=np.float64)
        gamma = np.asarray(t["gamma"], dtype=np.float64)[:, None, None]
        beta = np.asarray(t["beta"], dtype=np.float64)[:, None, None]
        z = ((y - beta) / gamma).reshape(p["groups"], -1)
        np.testing.assert_allclose(z.mean(axis=1), 0.0, atol=1e-4)
        np.testing.assert_allclose(z.var(axis=1), 1.0, rtol=1e-3)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"


@pytest.mark.parametrize(
    "bad",
    [
        shape(32, 2, 180),  # nb = ceil((182 * 181 + 1) / 128) = 258 > 255
        shape(32, 2, 180),  # nb = ceil((182 * 181 + 1) / 128) = 258
        {**shape(32, 2, 8), "h": 1024, "w": 40},  # nb = ceil((1026 * 41 + 1) / 128) = 329
        shape(192, 4, 8),  # cpg 48 does not divide 128, above 128 channels
    ],
)
def test_out_of_range_shapes_are_refused(kernel, bad):
    with pytest.raises(PlanError, match="shape_ok"):
        plan_case(kernel, bad, FP32)


@pytest.mark.parametrize(
    "good",
    [
        shape(32, 2, 179),  # nb = ceil((181 * 180 + 1) / 128) = 255, the largest square
        shape(192, 3, 8),  # cpg 64
        shape(384, 3, 8),  # cpg 128
        shape(128, 1, 179),  # cpg 128 below 129 channels: cpg * nb = 32640 <= 32767
    ],
)
def test_the_limits_edges_are_accepted(kernel, good):
    plan_case(kernel, good, FP32)
