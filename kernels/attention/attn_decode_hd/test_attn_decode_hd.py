"""attn_decode_hd: the header's cycle count, one program for every case, and
the fused call against the three-kernel path it replaces (attn_scores_hd +
attn_softmax_tm + attn_v_hd at lq = 1, their pinned formulas)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128
_FAMILY = Path(__file__).resolve().parent.parent


def expected_cycles(heads, kv_heads, head_dim, lk):
    """Per head 3 + T D (scores) + softmax (T = 1: 6, else 4 T + 1) + P V
    (T = 1: ncb (w + 1) + ncb - 1, else ncb T (w + 1) + ncb) + tail 3; per
    KV group 1; 2 a 128-lane crossing of the head offsets; re-pack 5 (6
    with one block) + 3 a virtual head + 2 a full O row + 1 a partial last
    one + 3; 4 to start."""
    t = -(-lk // LANES)
    w = min(head_dim, LANES)
    ncb = head_dim // w
    hd = heads * head_dim
    soft = 6 if t == 1 else 4 * t + 1
    pv = ncb * (w + 1) + ncb - 1 if t == 1 else ncb * t * (w + 1) + ncb
    per_head = 3 + t * head_dim + soft + pv + 3
    tail = kv_heads + 2 * (hd // LANES)
    repack = 5 + (ncb == 1) + 3 * heads * ncb + 2 * (hd // LANES) + (hd % LANES != 0) + 3
    return 4 + heads * per_head + tail + repack


def _formula(folder):
    spec = importlib.util.spec_from_file_location(
        f"decode_vs_{folder}", _FAMILY / folder / f"test_{folder}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.expected_cycles


def three_call_cycles(heads, kv_heads, head_dim, lk):
    """attn_scores_hd (unmasked) + attn_softmax_tm + attn_v_hd at lq = 1."""
    scores = _formula("attn_scores_hd")(heads, kv_heads, head_dim, 1, lk, False)
    softmax = _formula("attn_softmax_tm")(heads, 1, lk)
    pv = _formula("attn_v_hd")(heads, kv_heads, head_dim, 1, lk)
    return scores + softmax + pv


def test_cycles_follow_the_header_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        want = expected_cycles(p["heads"], p["kv_heads"], p["head_dim"], p["lk"])
        assert result.cycles == want, (case.name, result.cycles, want)


@pytest.mark.parametrize(
    ("heads", "kv", "d", "lk"),
    [(4, 4, 48, 16), (24, 24, 48, 300), (32, 32, 128, 300), (8, 1, 256, 20), (14, 2, 64, 1000)],
)
def test_fused_beats_the_three_calls(heads, kv, d, lk):
    assert expected_cycles(heads, kv, d, lk) < three_call_cycles(heads, kv, d, lk)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    words = {assemble(plan_case(kernel, c.values, FP32, case=c.decl), cache).words for c in cases}
    assert len(words) == 1
