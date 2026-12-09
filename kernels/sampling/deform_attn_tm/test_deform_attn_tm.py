"""deform_attn_tm: the cycle count pinned to tables.cycles (word by word),
RT-DETR-R18's decoder layer from it, one program for every shape, and a
sampled output that is neither zero nor the zero-padding-free one."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
HERE = Path(__file__).parent

_spec = importlib.util.spec_from_file_location("deform_attn_tm_tables", HERE / "tables.py")
TABLES = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TABLES)

RTDETR = {"queries": 300, "heads": 8, "h0": 80, "w0": 80, "h1": 40, "w1": 40, "h2": 20, "w2": 20}


def test_rtdetr_decoder_layer():
    # 300 queries x 8 heads: 25,611 a query (3,201 a head, P.V 2,213 of it).
    assert TABLES.cycles(RTDETR) == 7_683_305
    # The mapping's dense-tent estimate: 6,432,000 [E] + attn_v_hd 5,366,910.
    assert TABLES.cycles(RTDETR) < 0.66 * (6_432_000 + 5_366_910)


def test_cycles_follow_the_count(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, (case.name, result.describe())
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == TABLES.cycles(p), (case.name, result.cycles)


def test_every_case_renders_one_program(kernel, cases):
    # One program a (levels, points, ref_groups); the level shapes and the
    # query count are CRs.
    cache = AssemblyCache()
    forms = set()
    for case in cases:
        plan = plan_case(kernel, case.values, FP32, case=case.decl)
        forms.add(tuple(plan.params[k] for k in ("levels", "points", "ref_groups")))
        assemble(plan, cache)
    assert cache.assembled == len(forms), f"{cache.assembled} programs, {len(forms)} forms"


def test_output_is_a_real_sample(cases, run_case):
    (case,) = [c for c in cases if c.name == "default"]
    result = run_case(case, FP32)
    out = np.asarray(result.outputs["out"])
    assert result.passed, result.describe()
    assert np.all(np.isfinite(out))
    assert np.abs(out).max() > 0.05
    assert len(np.unique(np.round(out, 6))) > out.size // 2


BEV = {"heads": 8, "h1": 1, "w1": 16, "h2": 1, "w2": 16}


def test_bevformer_tiny_layers():
    # Before: 3 levels x 4 points only, a 1-level layer padded with 2 dummy
    # (1 x 16) levels, SCA's 8 points as 2 passes of 4 (queries x 2).
    tsa_old = TABLES.cycles({**BEV, "queries": 2500, "h0": 50, "w0": 50, "h1": 50, "w1": 50})
    sca_old = TABLES.cycles({**BEV, "queries": 1600, "h0": 15, "w0": 25})
    dec_old = TABLES.cycles({**BEV, "queries": 900, "h0": 50, "w0": 50})
    assert (tsa_old, sca_old, dec_old) == (42_507_505, 6_212_805, 8_923_505)
    # After: TSA 2 frames x 4 points (a ref a frame), SCA 1 level x 8 points
    # (4 z-anchor refs) in one pass, the decoder 1 level x 4 points.
    pts = {"ref_groups": 1, "points": 4}
    tsa = TABLES.cycles(
        {**BEV, **pts, "levels": 2, "queries": 2500, "h0": 50, "w0": 50, "h1": 50, "w1": 50}
    )
    sca = TABLES.cycles(
        {**BEV, "levels": 1, "points": 8, "ref_groups": 4, "queries": 800, "h0": 15, "w0": 25}
    )
    dec = TABLES.cycles({**BEV, **pts, "levels": 1, "queries": 900, "h0": 50, "w0": 50})
    assert (tsa, sca, dec) == (40_187_509, 2_552_809, 7_258_509)
    # The model: 3 encoder layers (TSA + 6 cameras' SCA), 6 decoder layers.
    saved = 3 * (tsa_old - tsa) + 18 * (sca_old - sca) + 6 * (dec_old - dec)
    assert saved == 82_829_892
