"""conv2d_cm_s1: every case against torch (golden), the cycle formula pinned
against the emulator, the ring stored zero, the YOLOv8n Detect head shapes
old vs new, and the one-binary rule."""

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


_bf_spec = importlib.util.spec_from_file_location(
    "cm_tm_convert_bf_walk", HERE.parent / "cm_tm_convert_bf" / "walk.py"
)
BF = importlib.util.module_from_spec(_bf_spec)
_bf_spec.loader.exec_module(BF)
_pw_spec = importlib.util.spec_from_file_location(
    "pwconv2d_cm_test", HERE.parent / "pwconv2d_cm" / "test_pwconv2d_cm.py"
)
PW = importlib.util.module_from_spec(_pw_spec)
_pw_spec.loader.exec_module(PW)


def convert(channels, hw, to_cm):
    """cm_tm_convert_bf (stride 1, pad 1) from its walk."""
    p = {"channels": channels, "h": hw, "w": hw, "pad": 1, "stride": 1, "to_cm": to_cm}
    return BF.walk(p)["cycles"]


def s1(cin, cout, hw):
    return expected_cycles({"cin": cin, "cout": cout, "h": hw, "w": hw, "act": 1})


def pw(cin, cout, hw):
    return PW.expected_cycles(
        {"cin": cin, "cout": cout, "h": hw, "w": hw, "pad": 1, "act": 0, "res": False}
    )


#: YOLOv8n 640 Detect head (BN folded, SiLU), the cls branch per level (hw,
#: cin): today's cycles (conv2d_tm; conv2d_tm_agg for the 128 / 256 -> 80
#: first convs) for 3x3 cin -> 80, 3x3 80 -> 80, 1x1 80 -> 80, against the cm
#: path: cm_tm_convert_bf the input (tm -> cm), conv2d_cm_s1 twice,
#: pwconv2d_cm, cm_tm_convert_bf the output (cm -> tm).
CLS = {
    80: (64, (3_752_986, 4_659_290, 563_447), (53_943, 2_438_007, 3_037_047, 337_125, 100_531)),
    40: (128, (1_814_162, 1_145_810, 140_927), (29_270, 1_306_167, 817_847, 90_885, 27_327)),
    20: (256, (872_498, 277_070, 35_267), (17_434, 745_207, 233_847, 26_085, 8_097)),
}

#: the box branch's first two 3x3 convs (cin -> 64, 64 -> 64): today
#: conv2d_tm_agg (40, 20) or conv2d_tm_c64b (80), then conv2d_tm_c64b; on the
#: cm path both conv2d_cm_s1 (the input's conversion is the cls branch's)
BOX = {
    80: ((2_036_064, 2_036_064), (1_950_407, 1_950_407)),
    40: ((1_814_162, 498_964), (1_044_935, 525_255)),
    20: ((872_498, 119_814), (596_167, 150_215)),
}


@pytest.mark.parametrize("hw", sorted(CLS))
def test_yolov8n_detect_cls_old_vs_new(hw):
    cin, old, new = CLS[hw]
    got = (
        convert(cin, hw, True),
        s1(cin, 80, hw),
        s1(80, 80, hw),
        pw(80, 80, hw),
        convert(80, hw, False),
    )
    assert got == new
    assert sum(new) < 0.9 * sum(old)
    assert new[1] < old[0] and new[2] < old[1] and new[3] + new[4] < old[2]


@pytest.mark.parametrize("hw", sorted(BOX))
def test_yolov8n_detect_box_old_vs_new(hw):
    cin = {80: 64, 40: 128, 20: 256}[hw]
    old, new = BOX[hw]
    assert (s1(cin, 64, hw), s1(64, 64, hw)) == new
    assert new[0] < old[0] and sum(new) < sum(old)


def test_yolov8n_p3_utilisation():
    assert utilisation({"cin": 64, "cout": 80, "h": 80, "w": 80, "act": 1}) > 0.94
    assert utilisation({"cin": 80, "cout": 80, "h": 80, "w": 80, "act": 1}) > 0.94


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
