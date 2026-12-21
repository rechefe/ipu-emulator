"""dwconv2d_tm_c64: its cycle model, the pad pixel's junk staying out, the
pack layout, and the one-binary rule."""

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


def _load(name):
    spec = importlib.util.spec_from_file_location(f"dwconv2d_tm_c64_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PACK = _load("pack")
_SPEC = importlib.util.spec_from_file_location(
    "dwconv2d_tm_c64_family_pack", HERE.parent / "pack.py"
)
FAMILY_PACK = importlib.util.module_from_spec(_SPEC)  # the family's P64 transforms
_SPEC.loader.exec_module(FAMILY_PACK)


def expected_cycles(p):
    """The header's count (dwconv2d_tm_c64.asm CYCLES)."""
    h_in, kh, sh, ph, act = (p[k] for k in ("h_in", "kh", "sh", "ph", "act"))
    g = PACK.geometry(p)
    kwu, w2 = g["kwu"], g["w2"]
    h_out = (h_in + 2 * ph - kh) // sh + 1
    total = 5 + act + 2
    for ho in range(h_out):
        hlo = ho * sh - ph
        khmin, khend = max(0, -hlo), min(kh, h_in - hlo)
        nkh = khend - khmin
        total += 4 + khmin + (hlo * w2 > (h_in - kh) * w2)
        for q in g["pairs"]:
            start = 5 + 2 * q["lo"] + 2 * q["hi"] if q["e"] else 1
            total += start + nkh * (q["n"] + kwu) + 1
    return total


def _case(kernel, cases, name):
    case = [c for c in cases if c.name.split("[")[0] == name][0]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan, inputs_for(case, plan).tensors


@pytest.mark.parametrize("name", ["default", "even", "k5_s2", "k3_s2", "k5_s1", "nopad"])
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == expected_cycles(p), (case.name, result.cycles, expected_cycles(p))


def test_the_pad_pixel_is_junk_and_never_weighted(kernel, cases):
    """The odd-width cases pass their golden with PAD_JUNK in every pad half;
    every lane that would weight a pad column is zero."""
    _, plan, ins = _case(kernel, cases, "default")
    p = plan.params
    assert p["w_in"] % 2
    rows = FAMILY_PACK.pixels64_pad_junk.to_rows(ins["x"], plan)
    assert np.all(rows.reshape(p["h_in"], -1, LANES)[:, -1, 64:] == FAMILY_PACK.PAD_JUNK)
    wb = PACK.dwconv2d_tm_c64_weights.to_rows(PACK.pack_wb(np.ones((40, 1, 3, 3))), plan)
    g = PACK.geometry(p)
    for blk, jj in enumerate(g["e_pairs"]):
        c0 = 2 * jj * p["sw"] - p["pw"]
        taps = wb[1 + blk * 3 * g["kwu"] : 1 + (blk + 1) * 3 * g["kwu"]].reshape(3, g["kwu"], LANES)
        for u in range(g["kwu"]):
            for half, col in ((0, c0 + u), (1, c0 + u + 1)):
                if not 0 <= col < p["w_in"]:
                    assert not taps[:, u, 64 * half : 64 * half + 64].any()


def test_pack_round_trips(kernel, cases):
    _, plan, _ = _case(kernel, cases, "k5_s2")
    rng = np.random.default_rng(5)
    w, b = rng.normal(size=(64, 1, 5, 5)), rng.normal(size=64)
    wb = PACK.pack_wb(w, b)
    rows = PACK.dwconv2d_tm_c64_weights.to_rows(wb, plan)
    assert rows.shape == (PACK.dwconv2d_tm_c64_weights.rows(wb.shape, plan), LANES)
    np.testing.assert_array_equal(PACK.dwconv2d_tm_c64_weights.from_rows(rows, plan, wb.shape), wb)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
