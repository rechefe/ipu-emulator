"""conv2d_cm_s1: every case against torch (golden), the cycle formula pinned
against the emulator, the ring stored zero, the YOLOv8n Detect cls @80 cycles
and MAC use by hand, and the one-binary rule."""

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

_spec = importlib.util.spec_from_file_location("conv2d_cm_s1_pack", HERE / "pack.py")
PACK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PACK)


def expected_cycles(p):
    """Setup 4 (+1 to reach the act 1 body); a wrap (next output channel) 3,
    the last one 1 then HALT; an output row 9 cin taps + 2 nch + 4."""
    cin, cout, h, w = (int(p[n]) for n in ("cin", "cout", "h", "w"))
    nb = -(-((h + 2) * (w + 1) + 1) // LANES)
    nch = -(-cin // 28)
    return 4 + int(p["act"]) + 3 * cout + 2 + cout * nb * (9 * cin + 2 * nch + 4)


def utilisation(p):
    """Real MACs / (128 cycles)."""
    macs = p["h"] * p["w"] * p["cin"] * p["cout"] * 9
    return macs / (LANES * expected_cycles(p))


def test_yolov8n_p3_cycles_and_utilisation():
    """YOLOv8n's Detect cls @80 3x3 convs (64 -> 80, 80 -> 80) by hand: nb =
    ceil((82 * 81 + 1) / 128) = 52, nch = 3, so 4 + 1 + 3 * 80 + 2 + 80 * 52 *
    (9 cin + 6 + 4) cycles; MACs 80 * 80 * cin * 80 * 9."""
    p3 = {"cin": 64, "cout": 80, "h": 80, "w": 80, "act": 1}
    assert expected_cycles(p3) == 247 + 4160 * 586 == 2_438_007
    assert utilisation(p3) == 294_912_000 / (128 * 2_438_007)  # 94.50%
    p3["cin"] = 80
    assert expected_cycles(p3) == 247 + 4160 * 730 == 3_037_047
    assert utilisation(p3) == 368_640_000 / (128 * 3_037_047)  # 94.83%


def test_cases_against_torch_and_the_cycle_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, (case.name, result.describe())
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == expected_cycles(p), (case.name, result.cycles, expected_cycles(p))


@pytest.mark.parametrize("name", ["default", "chunks"])
def test_pad_ring_is_stored_zero(kernel, cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    p = plan_case(kernel, case.values, FP32, case=case.decl).params
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    nb = PACK.geometry(p)["nb"]
    raw = np.frombuffer(result.raw_outputs["y"], dtype=np.float32)
    flat = raw[: p["cout"] * nb * LANES].reshape(p["cout"], nb * LANES)
    ring = np.ones(nb * LANES, dtype=bool)
    ring[PACK.pixel_index(p).ravel()] = False
    assert np.all(flat[:, ring] == 0.0)
    assert np.count_nonzero(flat[:, ~ring]) > 0.9 * flat[:, ~ring].size


def test_pack_round_trips(kernel, cases):
    from ipu_harness.cases import inputs_for

    for case in cases:
        plan = plan_case(kernel, case.values, FP32, case=case.decl)
        t = inputs_for(case, plan).tensors
        for tensor, pack in (("x", PACK.cm_plane), ("wb", PACK.s1_weights)):
            a = np.asarray(t[tensor], dtype=np.float64)
            rows = pack.to_rows(a, plan)
            assert rows.shape == (pack.rows(a.shape, plan), LANES)
            np.testing.assert_array_equal(pack.from_rows(rows, plan, a.shape), a)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
