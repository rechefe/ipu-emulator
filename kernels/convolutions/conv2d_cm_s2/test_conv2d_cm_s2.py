"""conv2d_cm_s2: every case against torch (golden), the cycle formula pinned
against the emulator, the ring stored zero, the YOLOv8n shapes old vs new,
and the one-binary rule."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128
HERE = Path(__file__).parent

_spec = importlib.util.spec_from_file_location("conv2d_cm_s2_pack", HERE / "pack.py")
PACK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PACK)


def expected_cycles(p):
    """Setup 6, dispatch mode + 1 (+1 qa 2); per output row a prologue (5 at
    qa 0, else 6), 9 (10 at qa 2) a channel, 3 to store, 5 a weight chunk past
    the first; one wrap word an output channel; the last 2 prologue words and
    HALT."""
    cin, cout, ho, wo = (int(p[n]) for n in ("cin", "cout", "ho", "wo"))
    qa = -(-(wo + 2) // LANES) - 1
    nch = -(-cin // 28)
    rows = cout * PACK.nbq(p)
    per_row = (5 if qa == 0 else 6) + (10 if qa == 2 else 9) * cin + 3 + 5 * (nch - 1)
    return 6 + qa + 3 * int(p["act"]) + 1 + (qa == 2) + rows * per_row + cout + 3


def utilisation(p):
    """Real MACs / (128 cycles)."""
    macs = p["ho"] * p["wo"] * p["cin"] * p["cout"] * 9
    return macs / (LANES * expected_cycles(p))


#: YOLOv8n 640 (BN folded, SiLU): today's kernel and cycles, this kernel's, and
#: the cm_phase_split call that feeds it (test_cm_phase_split.MODEL; the stem's
#: phase planes come from the host)
YOLO = {
    "stem": (
        {"cin": 3, "cout": 16, "ho": 320, "wo": 320, "act": 1},
        "conv2d_tm_c3",
        2_355_204,
        504_224,
        0,
    ),
    "p2": (
        {"cin": 16, "cout": 32, "ho": 160, "wo": 160, "act": 1},
        "conv2d_tm_c3",
        3_097_604,
        998_830,
        151_011,
    ),
    "p3": (
        {"cin": 32, "cout": 64, "ho": 80, "wo": 80, "act": 1},
        "conv2d_tm",
        1_955_961,
        1_001_805,
        103_955,
    ),
}


@pytest.mark.parametrize("name", sorted(YOLO))
def test_yolov8n_shapes_old_vs_new(name):
    p, _old_kernel, old, new, split = YOLO[name]
    assert expected_cycles(p) == new
    assert new + split < old / 1.7
    assert utilisation(p) > (0.65 if name == "stem" else 0.9)


def test_cases_against_torch_and_the_cycle_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, (case.name, result.describe())
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == expected_cycles(p), (case.name, result.cycles)


@pytest.mark.parametrize("name", ["default", "qa1"])
def test_pad_ring_is_stored_zero(kernel, cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    p = plan_case(kernel, case.values, FP32, case=case.decl).params
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    nbq = PACK.nbq(p)
    raw = np.frombuffer(result.raw_outputs["y"], dtype=np.float32)
    flat = raw[: p["cout"] * nbq * LANES].reshape(p["cout"], nbq * LANES)
    ring = np.ones(nbq * LANES, dtype=bool)
    ring[PACK._PACK.pixel_index(PACK.out_plan(p).params).ravel()] = False
    assert np.all(flat[:, ring] == 0.0)
    assert np.count_nonzero(flat[:, ~ring]) > 0.9 * flat[:, ~ring].size


def test_pack_round_trips(kernel, cases):
    from ipu_harness.cases import inputs_for

    for case in cases:
        plan = plan_case(kernel, case.values, FP32, case=case.decl)
        t = inputs_for(case, plan).tensors
        for tensor, pack in (("x", PACK.phase_split), ("wb", PACK.s2_weights)):
            a = np.asarray(t[tensor], dtype=np.float64)
            rows = pack.to_rows(a, plan)
            assert rows.shape == (pack.rows(a.shape, plan), LANES)
            np.testing.assert_array_equal(pack.from_rows(rows, plan, a.shape), a)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
