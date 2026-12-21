"""attn_merge_tm: the header's cycle count, a merge a broken kernel could not
produce, and one program for every case."""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.chain import Chain
from ipu_harness.params import PlanError, plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


def _cdiv(a, b):
    return -(-a // b)


def shape(chunks, lq, heads=1, head_dim=256):
    return {"chunks": chunks, "heads": heads, "head_dim": head_dim, "lq": lq}


def expected_cycles(p):
    """6 to start and stop, 2 a head; per group of 128 queries (stats row)
    12 C + 6, one more where the head goes on; per round of two chunks
    (k < NR = ceil(C / 2)) 3 (4 but the last) + RH (5, 2 more after the first
    round, 1 + C % 2 more in the last); per O row 2 in the first round and 3
    in each later one."""
    c, heads, lq = p["chunks"], p["heads"], p["lq"]
    rh = -(-p["head_dim"] // LANES)
    nbh = _cdiv(_cdiv(lq, 2), 64)
    nr = -(-c // 2)
    rounds = sum(
        3 + (k < nr - 1) + rh * (5 + 2 * (k > 0) + (k == nr - 1) * (1 + c % 2)) for k in range(nr)
    )
    head = nbh * (12 * c + 6 + rounds) + nbh - 1 + rh * lq * (2 + 3 * (nr - 1))
    return 6 + heads * (2 + head)


def _plan(kernel, case):
    return plan_case(kernel, case.values, FP32, case=case.decl)


def test_cycles_follow_the_header_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        assert result.cycles == expected_cycles(_plan(kernel, case).params), case.name


def test_sam2_memory_attention_merge_is_small(kernel):
    """SAM 2 cross-attention, one 2048-query block (1 head x 256) over 4 key
    chunks (28736 keys: 8192 x 3 + 4160), run: 21,895 cycles, against
    ~4.7e8 for the block's chunked scores, softmax and P.V."""
    p = shape(4, 2048)
    rng = np.random.default_rng(2048)
    o = rng.uniform(-1.0, 1.0, (4 * 2048, 256)).astype(np.float32)
    nbh = 16
    m = np.zeros((4 * nbh, LANES), np.float32)
    m.reshape(4, -1)[:, :2048] = rng.normal(0.0, 8.0, (4, 2048))
    rv = np.zeros_like(m)
    rv.reshape(4, -1)[:, :2048] = 1.0 / rng.uniform(1.0, 8192.0, (4, 2048))
    step = Chain(FP32).run(kernel, p, {"oc": o, "mc": m, "rc": rv}, check=True)
    assert step.result.passed, step.result.describe()
    assert step.result.cycles == expected_cycles(p) == 21895


def test_the_merge_weights_every_chunk(kernel, cases, run_case):
    """The output is neither one chunk's output nor their plain mean: the
    weights follow l_c 2^(c m_c); with spread 2000 the low-max chunks get
    weight 0 (exp2 underflows, as torch's float64 nearly does)."""
    for name in ("default", "large_logits"):
        (case,) = [c for c in cases if c.name == name]
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = _plan(kernel, case).params
        c, lq = p["chunks"], p["lq"]
        oc = np.asarray(inputs_for(case, _plan(kernel, case)).tensors["oc"])
        oc = oc.reshape(c, lq, -1)
        o = np.asarray(result.outputs["o"])
        for k in range(c):
            assert np.abs(o - oc[k]).max() > 1e-2
        assert np.abs(o - oc.mean(0)).max() > 1e-2
        if name == "large_logits":
            # each query takes (nearly) one chunk: the one whose max dominates
            best = np.abs(o[:, None, :] - oc.transpose(1, 0, 2)).max(-1).min(-1)
            assert (best < 1e-3).mean() > 0.9


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    words = {assemble(_plan(kernel, c), cache).words for c in cases}
    assert len(words) == 1


@pytest.mark.parametrize("bad", [{"heads": 2, "head_dim": 64}, {"heads": 3, "head_dim": 72}])
def test_heads_need_whole_o_rows(kernel, bad):
    with pytest.raises(PlanError):
        plan_case(kernel, shape(2, 4) | bad, FP32)
