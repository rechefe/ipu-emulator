"""dwconv2d_cm: the cycle formula pinned, the pad ring stored zero (so y
feeds pwconv2d_cm), the model-shape utilisation from the formula, the pack
round trip, and the one-binary rule."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128
HERE = Path(__file__).parent

_spec = importlib.util.spec_from_file_location("dwconv2d_cm_pack", HERE / "pack.py")
PACK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PACK)

NAMES = ["default", "k5", "wide", "small"]


def expected_cycles(p):
    """The header's count: start + prime + dispatch, per channel 1 + nb blocks."""
    k, g = p["k"], PACK.geometry(p)
    kp = (k - 1) // 2
    hi = (127 + kp * g["pitch"] + kp) // LANES
    mode = p["act"] + 2 * (k - 3)
    return 7 + hi + mode + p["channels"] * (1 + g["nb"] * (k * k + 1))


def utilisation(p):
    """MACs / (128 cycles) from the formula (real pixels only)."""
    return p["h"] * p["w"] * p["channels"] * p["k"] ** 2 / (LANES * expected_cycles(p))


def shape(c, hw, k=3, act=0):
    return {"channels": c, "h": hw, "w": hw, "k": k, "pad": (k - 1) // 2, "act": act}


def test_model_shapes_from_the_formula():
    nomad_s1 = shape(32, 48)
    rt1_s1 = shape(40, 150, act=1)
    rt1_s2 = shape(192, 75, act=1)
    assert expected_cycles(nomad_s1) == 6_440  # dwconv2d_tm 63 804
    assert expected_cycles(rt1_s1) == 72_050  # dwconv2d_tm_c64 226 215
    assert expected_cycles(rt1_s2) == 88_521  # dwconv2d_tm 312 778
    assert utilisation(nomad_s1) > 0.8
    assert utilisation(rt1_s1) > 0.87


@pytest.mark.parametrize("name", NAMES)
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == expected_cycles(p), (case.name, result.cycles)


@pytest.mark.parametrize("name", ["default", "k5", "wide"])
def test_pad_ring_is_stored_zero(kernel, cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    p = plan_case(kernel, case.values, FP32, case=case.decl).params
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    nb = PACK.geometry(p)["nb"]
    raw = np.frombuffer(result.raw_outputs["y"], dtype=np.float32)
    flat = raw[: p["channels"] * nb * LANES].reshape(p["channels"], nb * LANES)
    ring = np.ones(nb * LANES, dtype=bool)
    ring[PACK.pixel_index(p).ravel()] = False
    assert np.all(flat[:, ring] == 0.0)
    y = np.asarray(result.outputs["y"])
    assert y.std() > 0.05 and np.count_nonzero(y) > 0.4 * y.size


def test_pack_round_trips(kernel, cases):
    (case,) = [c for c in cases if c.name == "k5"]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    t = inputs_for(case, plan).tensors
    for tensor, pack in (("x", PACK.cm_plane), ("wb", PACK.dw_cm_weights)):
        a = np.asarray(t[tensor], dtype=np.float64)
        rows = pack.to_rows(a, plan)
        assert rows.shape == (pack.rows(a.shape, plan), LANES)
        np.testing.assert_array_equal(pack.from_rows(rows, plan, a.shape), a)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
