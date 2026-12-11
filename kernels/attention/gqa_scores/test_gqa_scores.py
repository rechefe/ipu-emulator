"""gqa_scores: the header's cycle count, one program for every case, and
outputs a broken kernel could not produce.

- Each query head reads its own KV group and lands in its own lane slot: with
  Q[h] = h + 1 and K[g] = g + 1, every score of head h is scale * head_dim *
  (h + 1) * (h // group + 1) (a wrong group, a head read twice, a shifted
  block or a slot shifted onto its neighbour shows up), packed and not.
- An empty slot of a last unit is finite; pack_heads = 0 gives the unpacked
  layout, and the same scores.
- The default case is not degenerate: masked scores are exactly the mask
  bias, the kept ones are real dot products (spread, not the bias, not 0).
"""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.chain import Chain
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


def shape_of(heads, kv_heads, lq, pack_heads=1):
    """(hpr, units, hlast, blocks, tiles) as kernel.toml derives them."""
    group = heads // kv_heads
    hpr = max(1, min(group, LANES // lq)) if pack_heads else 1
    units = -(-group // hpr)
    hlast = group - (units - 1) * hpr
    return hpr, units, hlast, kv_heads * units, -(-hpr * lq // LANES)


def expected_cycles(heads, kv_heads, head_dim, lq, lk, masked=True, pack_heads=1):  # noqa: PLR0913 -- one argument per shape parameter
    """Pass 2: per output row head_dim + masked MULT words (blocks lk tiles
    rows), per (kv head, key, tile) 2, per (kv head, key) 1 masked / 2 plain,
    per kv head 4, 10 to start, branch and stop. Pass 1 unpacked: one word a
    q row (heads head_dim tiles). Packed (hpr > 1, tiles 1): head_dim words a
    head, 3 a unit, 2 more a group whose last unit holds one head, 2 to
    dispatch; masked, the packed mask: hpr words a key row + 2."""
    hpr, _, hlast, blocks, tiles = shape_of(heads, kv_heads, lq, pack_heads)
    m = int(masked)
    cycles = blocks * lk * tiles * (head_dim + m) + 2 * kv_heads * lk * tiles
    cycles += (2 - m) * kv_heads * lk + 4 * kv_heads + 10
    if hpr == 1:
        return cycles + heads * head_dim * tiles
    pass1 = heads * head_dim + 3 * blocks + 2 + 2 * kv_heads * (hlast == 1)
    return cycles + pass1 + m * (hpr * lk + 2)


def floor_cycles(heads, kv_heads, head_dim, lq, lk, masked=True, pack_heads=1):  # noqa: PLR0913 -- one argument per shape parameter
    """The MULT floor: head_dim MACs (+ the mask seed) an output row."""
    _, _, _, blocks, tiles = shape_of(heads, kv_heads, lq, pack_heads)
    return blocks * lk * tiles * (head_dim + int(masked))


def _plan(kernel, case):
    return plan_case(kernel, case.values, FP32, case=case.decl)


def test_cycles_follow_the_header_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = _plan(kernel, case).params
        want = expected_cycles(
            p["heads"], p["kv_heads"], p["head_dim"], p["lq"], p["lk"], p["masked"], p["pack_heads"]
        )
        assert result.cycles == want, (case.name, result.cycles, want)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    words = {assemble(_plan(kernel, c), cache).words for c in cases}
    assert len(words) == 1


def test_smolvla_prefix_is_near_the_mult_floor():
    """The SmolVLA prefix call (15 / 5 heads of 64, 241 x 241, masked):
    98.3% of the MULT floor (pinned formula)."""
    shape = (15, 5, 64, 241, 241)
    cycles, floor = expected_cycles(*shape), floor_cycles(*shape)
    assert cycles == 477_925  # the nightly smolvla_prefix case, run
    assert round(floor / cycles, 3) == 0.983


def unpack(s, heads, kv, lq, pack_heads=1):
    """The packed ``[blocks, lk, hpr * lq]`` -> ``[heads, lk, lq]`` (block
    g * units + k, slot m = head g * group + k * hpr + m)."""
    group = heads // kv
    hpr = max(1, min(group, 128 // lq)) if pack_heads else 1
    units = -(-group // hpr)
    assert s.shape[0] == kv * units and s.shape[2] == hpr * lq
    out = np.empty((heads, s.shape[1], lq), s.dtype)
    for h in range(heads):
        g, j = divmod(h, group)
        k, m = divmod(j, hpr)
        out[h] = s[g * units + k, :, m * lq : (m + 1) * lq]
    return out


@pytest.mark.parametrize("masked", [True, False])
@pytest.mark.parametrize(("heads", "kv", "lq"), [(6, 3, 130), (6, 2, 50), (8, 2, 30), (10, 2, 42)])
def test_each_head_reads_its_kv_group(kernel, masked, heads, kv, lq):
    d, lk = 8, 5
    group = heads // kv
    q = np.repeat(np.arange(1, heads + 1, dtype=np.float32), d)[:, None] * np.ones(lq, np.float32)
    k = np.ones((kv, lk, d), np.float32) * np.arange(1, kv + 1, dtype=np.float32)[:, None, None]
    inputs = {"q": q, "k": k}
    params = {"heads": heads, "kv_heads": kv, "head_dim": d, "lq": lq, "lk": lk, "masked": masked}
    if masked:
        inputs["m"] = np.zeros((lk, lq), np.float32)
    step = Chain(FP32).run(kernel, params, inputs, check=True)
    assert step.result.passed, step.result.describe()
    s = np.asarray(step.result.outputs["s"])
    assert np.isfinite(s).all()
    per_head = unpack(s, heads, kv, lq)
    for h in range(heads):
        want = np.float32(0.125 * d * (h + 1) * (h // group + 1))
        np.testing.assert_array_equal(per_head[h], want)


def test_pack_heads_zero_is_the_unpacked_layout(kernel):
    heads, kv, d, lq, lk = 6, 2, 8, 40, 7
    rng = np.random.default_rng(3)
    inputs = {
        "q": rng.uniform(-1, 1, (heads * d, lq)).astype(np.float32),
        "k": rng.uniform(-1, 1, (kv, lk, d)).astype(np.float32),
        "m": np.where(rng.random((lk, lq)) < 0.3, -1e30, 0.0).astype(np.float32),
    }
    params = {"heads": heads, "kv_heads": kv, "head_dim": d, "lq": lq, "lk": lk}
    runs = {}
    for pack_heads in (0, 1):
        step = Chain(FP32).run(kernel, {**params, "pack_heads": pack_heads}, inputs, check=True)
        assert step.result.passed, step.result.describe()
        runs[pack_heads] = np.asarray(step.result.outputs["s"])
    assert runs[0].shape == (heads, lk, lq)
    assert runs[1].shape == (kv * 1, lk, 3 * lq)  # group 3, hpr 3: one unit a group
    np.testing.assert_array_equal(unpack(runs[1], heads, kv, lq), runs[0])


def test_default_case_is_not_degenerate(kernel, cases, run_case):
    (case,) = [c for c in cases if c.name == "default"]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    m = np.asarray(inputs_for(case, plan).tensors["m"])
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    s = np.asarray(result.outputs["s"], dtype=np.float64)
    masked = np.broadcast_to(m < 0, s.shape)
    assert 0 < masked.mean() < 0.5, "the prefix mask masks nothing, or almost everything"
    np.testing.assert_array_equal(s[masked], np.float32(-1e30))
    kept = s[~masked]
    assert kept.std() > 0.1 and np.abs(kept).max() < 10, (
        "kept scores are (near) constant or blew up"
    )
    assert np.count_nonzero(kept == 0) < kept.size // 100, "kept scores are mostly zero"
