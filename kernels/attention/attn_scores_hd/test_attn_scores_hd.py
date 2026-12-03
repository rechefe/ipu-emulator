"""attn_scores_hd: the cycle count of the header, outputs a broken kernel could
not produce, one program for every case."""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


def expected_cycles(  # noqa: PLR0913 -- one argument per shape parameter
    heads, kv_heads, head_dim, lq, lk, masked, softcap=False, q_tiles=0
):
    """Per head 10 + per KV group 1 + per (head, query) 2 + T (D + masked);
    the phantom query of an odd lq 1 + T a head; 2 a 128-lane crossing of
    the head offsets; softcap: 3 + lq tq - heads (q / cap, a shorter dispatch), with a mask 2 + per head
    np (5 T + 3) + 1 (adding m / cap); 7 to start and stop."""
    t, npq = -(-lk // LANES), -(-lq // 2)
    tq = max(q_tiles, -(-heads * head_dim // LANES))
    seed = int(masked and not softcap)
    cycles = 7 + 10 * heads + heads * lq * (2 + t * (head_dim + seed))
    cycles += (lq % 2) * heads * (1 + t) + kv_heads + 2 * (heads * head_dim // LANES)
    if softcap:
        cycles += 3 + lq * tq - heads  # q / cap; one dispatch word less a head
        if masked:
            cycles += 2 + heads * (npq * (5 * t + 3) + 1)
    return cycles


def _plan(kernel, case):
    return plan_case(kernel, case.values, FP32, case=case.decl)


def test_cycles_follow_the_header_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = _plan(kernel, case).params
        want = expected_cycles(
            p["heads"],
            p["kv_heads"],
            p["head_dim"],
            p["lq"],
            p["lk"],
            p["masked"],
            bool(p["softcap_inv"]),
            p["q_tiles"],
        )
        assert result.cycles == want, (case.name, result.cycles, want)


def test_softcap_bounds_the_scores(cases, run_case):
    """tanh softcap: unmasked scores lie in (-1, 1) (s / cap before the
    softmax's cap), and are not all saturated."""
    (case,) = [c for c in cases if c.name == "softcap[masked=false]"]
    result = run_case(case, FP32)
    s = np.asarray(result.outputs["s"])
    assert np.abs(s).max() < 1.0
    assert 0.01 < np.abs(s).max()


@pytest.mark.parametrize("name", ["default", "head_dims[head_dim=72]", "mqa"])
def test_scores_are_not_degenerate(cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    result = run_case(case, FP32)
    s = np.asarray(result.outputs["s"], np.float64)
    live = s[(s > -1e29) & (s != 0.0)]
    assert live.size > 50 and live.std() > 0.5


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    words = {assemble(_plan(kernel, c), cache).words for c in cases}
    assert len(words) == 1
