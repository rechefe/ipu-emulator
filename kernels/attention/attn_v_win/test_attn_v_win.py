"""attn_v_win: the header's cycle count, outputs a broken kernel could not
produce (a one-hot e gathers its own window's V exactly, scaled by rv; O's
padding lanes are 0), one program for every case."""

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
    """Pass 1: per head 2 + lq + 5 per batch of 128 queries; pass 2: per
    tile lq (n + 1) (one head) or lq (2 n + 2) (two heads) + windows + 6 (7
    for one head after a straddle), + 2 a head its step passes; 6 to start
    and stop. lq = windows nq (nq = n / q_stride^2)."""
    lq = win // q_stride**2 * windows
    nbq, ct = -(-lq // LANES), -(-heads * head_dim // LANES)
    cycles = 6 + heads * (2 + lq + 5 * nbq)
    nxt = head_dim
    for t in range(ct):
        ha = LANES * t // head_dim
        if nxt < LANES and ha < heads - 1:
            cycles += lq * (2 * win + 2)
        else:
            cycles += lq * (win + 1) + (nxt < LANES)
        cycles += windows + 6
        nxt -= LANES
        while nxt <= 0:
            nxt += head_dim
            cycles += 2
    return cycles


def test_cycles_follow_the_header_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        want = expected_cycles(p["heads"], p["head_dim"], p["win"], p["windows"], p["q_stride"])
        assert result.cycles == want, (case.name, result.cycles, want)


def test_one_hot_e_gathers_its_window(kernel):
    """Query q of head h attends only key (q + h) % n of its own window with
    rv = 2^((h + q) % 3): o[q, D h + c] = rv v[w n + key, D h + c] exactly,
    across a tile shared by two heads; lanes past heads D are 0."""
    heads, d, n, nw = 3, 96, 5, 3
    lq, ct = n * nw, 3
    np2 = 2 * (-(-lq // 2))
    e = np.zeros((heads, np2, LANES), np.float32)
    rv = np.zeros((heads, LANES), np.float32)
    keys = (np.arange(lq)[None, :] + np.arange(heads)[:, None]) % n
    for h in range(heads):
        e[h, np.arange(lq), keys[h]] = 1.0
        rv[h, :lq] = 2.0 ** ((h + np.arange(lq)) % 3)
    v = np.zeros((lq, ct * LANES), np.float32)
    v[:, : heads * d] = np.random.default_rng(7).uniform(-1, 1, (lq, heads * d))
    params = {"heads": heads, "head_dim": d, "win": n, "windows": nw}
    ins = {"e": e.reshape(-1, LANES), "rv": rv, "v": v}
    step = Chain(FP32).run(kernel, params, ins, check=True)
    assert step.result.passed, step.result.describe()
    o = np.asarray(step.result.outputs["o"]).reshape(lq, heads, d)
    for h in range(heads):
        src = (np.arange(lq) // n) * n + keys[h]
        want = v[src, d * h : d * (h + 1)] * rv[h, :lq, None]
        np.testing.assert_array_equal(o[:, h], want)
    raw = np.frombuffer(bytes(step.result.raw_outputs["o"]), np.float32).reshape(lq, -1)
    np.testing.assert_array_equal(raw[:, heads * d :], 0.0)


def test_pooled_queries_gather_their_own_window(kernel):
    """q_stride 2: query w nq + i (nq = n / 4) of head h attends key (i +
    h) % n of window w, V row w n + key (not w nq + key), scaled by rv."""
    heads, d, n, nw = 4, 96, 16, 3
    nq, ct = n // 4, 3
    lq, lk = nq * nw, n * nw
    np2 = 2 * (-(-lq // 2))
    e = np.zeros((heads, np2, LANES), np.float32)
    rv = np.zeros((heads, LANES), np.float32)
    keys = (np.arange(lq)[None, :] % nq * 3 + np.arange(heads)[:, None]) % n
    for h in range(heads):
        e[h, np.arange(lq), keys[h]] = 1.0
        rv[h, :lq] = 2.0 ** ((h + np.arange(lq)) % 3)
    v = np.zeros((lk, ct * LANES), np.float32)
    v[:, : heads * d] = np.random.default_rng(9).uniform(-1, 1, (lk, heads * d))
    params = {"heads": heads, "head_dim": d, "win": n, "windows": nw, "q_stride": 2}
    ins = {"e": e.reshape(-1, LANES), "rv": rv, "v": v}
    step = Chain(FP32).run(kernel, params, ins, check=True)
    assert step.result.passed, step.result.describe()
    assert step.result.cycles == expected_cycles(heads, d, n, nw, 2)
    o = np.asarray(step.result.outputs["o"]).reshape(lq, heads, d)
    for h in range(heads):
        src = (np.arange(lq) // nq) * n + keys[h]
        np.testing.assert_array_equal(o[:, h], v[src, d * h : d * (h + 1)] * rv[h, :lq, None])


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
