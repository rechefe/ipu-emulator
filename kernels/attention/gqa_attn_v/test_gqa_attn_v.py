"""gqa_attn_v: the header's cycle count, one program for every case, and
outputs a broken kernel could not produce.

- A one-hot P (query i of head h attends only to key (i + 7 h) % lk) gathers
  V exactly: o[h, c, i] = v[h // group, c, (i + 7 h) % lk], across key tiles,
  query tiles and lane slots (a wrong key index, tile, head, group or slot
  shows up), packed and not; O's padding lanes are zero and empty slots
  (filled with NaN-free junk) never leak.
- pack_heads 0 and 1 give the same O.
- The default case is a weighted mean of V: inside V's range, spread, not 0.
"""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.chain import Chain
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


def shape_of(heads, kv_heads, lq, pack_heads=1):
    """(hpr, blocks, tiles) as kernel.toml derives them."""
    group = heads // kv_heads
    hpr = max(1, min(group, LANES // lq)) if pack_heads else 1
    return hpr, kv_heads * -(-group // hpr), -(-hpr * lq // LANES)


def expected_cycles(heads, kv_heads, head_dim, lq, lk, pack_heads=1):  # noqa: PLR0913 -- one argument per shape parameter
    """Per output row lk + ktiles + 1 (blocks head_dim tiles rows), per
    (unit, tile) 2, per unit 1, per kv head 1, 5 to start and stop. Packed
    (hpr > 1), the unpack: head_dim + 2 words a head, 1 a kv head, 4."""
    hpr, blocks, tiles = shape_of(heads, kv_heads, lq, pack_heads)
    ktiles = -(-lk // LANES)
    cycles = blocks * head_dim * tiles * (lk + ktiles + 1) + 2 * blocks * tiles
    cycles += blocks + kv_heads + 5
    if hpr > 1:
        cycles += heads * (head_dim + 2) + kv_heads + 4
    return cycles


def load_floor(heads, kv_heads, head_dim, lq, lk, pack_heads=1):  # noqa: PLR0913 -- one argument per shape parameter
    """The LOAD floor: lk P rows + ktiles V rows an output row."""
    _, blocks, tiles = shape_of(heads, kv_heads, lq, pack_heads)
    return blocks * head_dim * tiles * (lk + -(-lk // LANES))


def _plan(kernel, case):
    return plan_case(kernel, case.values, FP32, case=case.decl)


def test_cycles_follow_the_header_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = _plan(kernel, case).params
        want = expected_cycles(
            p["heads"], p["kv_heads"], p["head_dim"], p["lq"], p["lk"], p["pack_heads"]
        )
        assert result.cycles == want, (case.name, result.cycles, want)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    words = {assemble(_plan(kernel, c), cache).words for c in cases}
    assert len(words) == 1


def test_smolvla_prefix_is_near_the_load_floor():
    """The SmolVLA prefix call (15 / 5 heads of 64, 241 x 241): 99.6% of the
    LOAD floor (pinned formula)."""
    shape = (15, 5, 64, 241, 241)
    cycles = expected_cycles(*shape)
    assert cycles == 468_565  # the nightly smolvla_prefix case, run
    assert round(load_floor(*shape) / cycles, 3) == 0.996


def pack(per_head, heads, kv, filler, pack_heads=1):
    """``[heads, lk, lq]`` -> gqa_scores' packed ``[blocks, lk, hpr * lq]``."""
    lk, lq = per_head.shape[1:]
    group = heads // kv
    hpr = max(1, min(group, 128 // lq)) if pack_heads else 1
    units = -(-group // hpr)
    out = np.full((kv * units, lk, hpr * lq), filler, per_head.dtype)
    for h in range(heads):
        g, j = divmod(h, group)
        k, m = divmod(j, hpr)
        out[g * units + k, :, m * lq : (m + 1) * lq] = per_head[h]
    return out


@pytest.mark.parametrize(
    ("heads", "kv", "lq", "lk"),
    [(4, 2, 50, 291), (4, 2, 241, 130), (6, 2, 50, 130), (10, 2, 30, 7)],
)
def test_one_hot_p_gathers_v(kernel, heads, kv, lq, lk):
    d = 6
    keys = (np.arange(lq)[None, :] + 7 * np.arange(heads)[:, None]) % lk  # [heads, lq]
    p = np.zeros((heads, lk, lq), np.float32)
    for h in range(heads):
        p[h, keys[h], np.arange(lq)] = 1.0
    v = np.random.default_rng(5).uniform(-1, 1, size=(kv * d, lk)).astype(np.float32)
    params = {"heads": heads, "kv_heads": kv, "head_dim": d, "lq": lq, "lk": lk}
    step = Chain(FP32).run(kernel, params, {"p": pack(p, heads, kv, 3.0), "v": v}, check=True)
    assert step.result.passed, step.result.describe()
    o = np.asarray(step.result.outputs["o"]).reshape(heads, d, lq)
    vg = v.reshape(kv, d, lk)
    for h in range(heads):
        np.testing.assert_array_equal(o[h], vg[h // (heads // kv)][:, keys[h]])
    lanes = np.frombuffer(bytes(step.result.raw_outputs["o"]), np.float32).reshape(-1, 128)
    tiles = -(-lq // 128)
    assert lanes.shape[0] == heads * d * tiles
    np.testing.assert_array_equal(lanes[tiles - 1 :: tiles, lq - 128 * (tiles - 1) :], 0.0)


def test_pack_heads_zero_and_one_agree(kernel):
    heads, kv, d, lq, lk = 6, 2, 8, 40, 9
    rng = np.random.default_rng(11)
    p = rng.uniform(0, 1, (heads, lk, lq)).astype(np.float32)
    v = rng.uniform(-1, 1, (kv * d, lk)).astype(np.float32)
    params = {"heads": heads, "kv_heads": kv, "head_dim": d, "lq": lq, "lk": lk}
    outs = []
    for pack_heads in (0, 1):
        inputs = {"p": pack(p, heads, kv, 0.5, pack_heads), "v": v}
        step = Chain(FP32).run(kernel, {**params, "pack_heads": pack_heads}, inputs, check=True)
        assert step.result.passed, step.result.describe()
        outs.append(np.asarray(step.result.outputs["o"]))
    np.testing.assert_array_equal(outs[0], outs[1])


def test_default_case_is_not_degenerate(cases, run_case):
    (case,) = [c for c in cases if c.name == "default"]
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    o = np.asarray(result.outputs["o"], dtype=np.float64)
    assert np.abs(o).max() <= 1.0, "a convex combination of V left V's range"
    assert o.std() > 0.05, "output is (near) constant"
    assert np.count_nonzero(o == 0) < o.size // 100, "output is mostly zero"
