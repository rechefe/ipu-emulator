"""attn_scores_win: the cycle count of the header, outputs a broken kernel
could not produce, one program for every case."""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.chain import Chain
from ipu_harness.params import PlanError, check_params, plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


def expected_cycles(heads, head_dim, win, windows, q_stride=1):
    """Per head 5 + per query n + 1 + per window 1, straddling 7 + per
    query 2 n + 2 + per window 1; the phantom row of an odd lq 1, a tile
    step 1; 4 to start and stop. lq = windows nq (nq = n / q_stride^2)."""
    lq = win // q_stride**2 * windows
    cycles = 4
    for h in range(heads):
        off = head_dim * h % LANES
        if off + head_dim > LANES:
            cycles += 7 + lq * (2 * win + 2)
        else:
            cycles += 5 + lq * (win + 1)
        cycles += windows + lq % 2 + (off + head_dim >= LANES)
    return cycles


def test_cycles_follow_the_header_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        want = expected_cycles(p["heads"], p["head_dim"], p["win"], p["windows"], p["q_stride"])
        assert result.cycles == want, (case.name, result.cycles, want)


def test_one_hot_keys_pick_exact_channels(kernel):
    """q of head h one-hot at channel c_h, k[token, D h + c_h] = token + 1 / 4:
    every score is exactly k's value of its own window's key (window
    isolation, straddling head lanes, both tiles), lanes past n 0."""
    heads, d, n, nw = 3, 96, 5, 3
    lq, ct = n * nw, 3
    q = np.zeros((lq, ct * LANES), np.float32)
    k = np.zeros((lq, ct * LANES), np.float32)
    chans = [5, 40, 90]  # head 1's channel 40 is past its tile-0 lanes (96 + 40 = 136)
    for h, c in enumerate(chans):
        q[:, d * h + c] = 1.0
        k[:, d * h + c] = (np.arange(lq) + 1 + h) / 4
    params = {"heads": heads, "head_dim": d, "win": n, "windows": nw}
    step = Chain(FP32).run(kernel, params, {"q": q, "k": k}, check=True)
    assert step.result.passed, step.result.describe()
    s = np.asarray(step.result.outputs["s"]).reshape(heads, -1, LANES)
    for h in range(heads):
        for qi in range(lq):
            w = qi // n
            want = (np.arange(w * n, w * n + n) + 1 + h) / 4
            np.testing.assert_array_equal(s[h, qi, :n], want)
            np.testing.assert_array_equal(s[h, qi, n:], 0.0)
        np.testing.assert_array_equal(s[h, lq], 0.0)


def test_pooled_queries_read_their_own_windows_keys(kernel):
    """q_stride 2: query w nq + i (nq = n / 4) scores K rows w n .. w n + n
    - 1 exactly (one-hot q, k = token index), not the unpooled w nq + j."""
    heads, d, n, nw = 2, 96, 16, 3
    nq, ct = n // 4, 2
    lq, lk = nq * nw, n * nw
    q = np.zeros((lq, ct * LANES), np.float32)
    k = np.zeros((lk, ct * LANES), np.float32)
    for h, c in enumerate([7, 50]):  # head 1's channel 50 is in tile 1 (96 + 50 = 146)
        q[:, d * h + c] = 1.0 + h
        k[:, d * h + c] = np.arange(lk) + 1
    params = {"heads": heads, "head_dim": d, "win": n, "windows": nw, "q_stride": 2}
    step = Chain(FP32).run(kernel, params, {"q": q, "k": k}, check=True)
    assert step.result.passed, step.result.describe()
    assert step.result.cycles == expected_cycles(heads, d, n, nw, 2)
    s = np.asarray(step.result.outputs["s"]).reshape(heads, -1, LANES)
    for h in range(heads):
        for qi in range(lq):
            w = qi // nq
            np.testing.assert_array_equal(
                s[h, qi, :n], (1.0 + h) * np.arange(w * n + 1, w * n + n + 1)
            )
            np.testing.assert_array_equal(s[h, qi, n:], 0.0)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    words = {assemble(plan_case(kernel, c.values, FP32, case=c.decl), cache).words for c in cases}
    assert len(words) == 1


def test_pooled_windows_are_multiples_of_4(kernel):
    """Pooled queries (q_stride 2) need win % 4 == 0: nq = win / 4 is refused
    unless whole."""
    with pytest.raises(PlanError, match="not a whole number"):
        check_params(kernel, {"heads": 1, "win": 6, "windows": 2, "q_stride": 2})
    check_params(kernel, {"heads": 1, "win": 8, "windows": 2, "q_stride": 2})
