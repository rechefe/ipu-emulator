"""pwconv2d_cm: the cycle formula pinned, the pad ring stored zero (so y
feeds the next cm kernel), the model-shape utilisation from the formula, the
pack round trip, and the one-binary rule."""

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

_spec = importlib.util.spec_from_file_location("pwconv2d_cm_pack", HERE / "pack.py")
PACK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PACK)

NAMES = ["default", "project_res", "wide_cin", "big_cin", "edges", "identity"]


def expected_cycles(p):
    """The header's count: start + dispatch, per output channel 2 + nb rows
    (big cin: CH chunk reloads a row)."""
    res = int(p["res"])
    mode = p["act"] + 4 * res
    nb = PACK.geometry(p)["nb"]
    cin, ch = p["cin"], PACK.chunks(p["cin"])
    if ch == 1:
        return 5 + mode + p["cout"] * (2 + nb * (cin + 1 + res))
    one = cin - 255 * (ch - 1) == 1
    return 14 + mode + p["cout"] * nb * (cin + 1 + res + 2 * ch - one)


def utilisation(p):
    """MACs / (128 cycles) from the formula (real pixels only)."""
    return p["h"] * p["w"] * p["cin"] * p["cout"] / (LANES * expected_cycles(p))


def shape(cin, cout, hw, act=0, res=False):
    return {"cin": cin, "cout": cout, "h": hw, "w": hw, "pad": 1, "act": act, "res": res}


def test_model_shapes_from_the_formula():
    nomad_project = shape(32, 16, 48)
    rt1_project = shape(40, 24, 150)
    rt1_expand = shape(24, 144, 150, act=1)
    assert expected_cycles(nomad_project) == 10_597  # conv2d_tm 92 311
    assert expected_cycles(rt1_project) == 177_173  # conv2d_tm_c64 1 507 956
    assert expected_cycles(rt1_expand) == 648_294  # conv2d_tm 1 440 912
    assert utilisation(nomad_project) > 0.86
    assert utilisation(rt1_project) > 0.95
    assert utilisation(rt1_expand) > 0.93
    rt1_s4 = shape(576, 96, 19, res=True)  # three chunks
    assert expected_cycles(rt1_s4) == 14 + 4 + 96 * 4 * (576 + 2 + 6)
    assert utilisation(rt1_s4) > 0.68  # the 19 x 19 plane fills 70% of its rows


@pytest.mark.parametrize("name", NAMES)
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == expected_cycles(p), (case.name, result.cycles)


@pytest.mark.parametrize("name", ["default", "project_res"])
def test_pad_ring_is_stored_zero(kernel, cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    p = plan.params
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    nb = PACK.geometry(p)["nb"]
    raw = np.frombuffer(result.raw_outputs["y"], dtype=np.float32)
    flat = raw[: p["cout"] * nb * LANES].reshape(p["cout"], nb * LANES)
    ring = np.ones(nb * LANES, dtype=bool)
    ring[PACK.pixel_index(p).ravel()] = False
    assert np.all(flat[:, ring] == 0.0)
    y = np.asarray(result.outputs["y"])
    assert y.std() > 0.05 and np.count_nonzero(y) > 0.4 * y.size


def test_pack_round_trips(kernel, cases):
    (case,) = [c for c in cases if c.name == "project_res"]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    t = inputs_for(case, plan).tensors
    for tensor, pack in (("x", PACK.cm_plane), ("r", PACK.cm_plane), ("wb", PACK.cm_pw_weights)):
        a = np.asarray(t[tensor], dtype=np.float64)
        rows = pack.to_rows(a, plan)
        assert rows.shape == (pack.rows(a.shape, plan), LANES)
        np.testing.assert_array_equal(pack.from_rows(rows, plan, a.shape), a)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
