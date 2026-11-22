"""gqa_attn_v outputs a broken kernel could not produce.

- A one-hot P (query i of head h attends only to key (i + 7 h) % lk) gathers
  V exactly: o[h, c, i] = v[h // group, c, (i + 7 h) % lk], across key tiles
  and query tiles (a wrong key index, tile, head or group shows up).
- The default case is a weighted mean of V: inside V's range, spread, not 0.
"""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.chain import Chain
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32


@pytest.mark.parametrize(("lq", "lk"), [(50, 291), (241, 130)])
def test_one_hot_p_gathers_v(kernel, lq, lk):
    heads, kv, d = 4, 2, 6
    keys = (np.arange(lq)[None, :] + 7 * np.arange(heads)[:, None]) % lk  # [heads, lq]
    p = np.zeros((heads, lk, lq), np.float32)
    for h in range(heads):
        p[h, keys[h], np.arange(lq)] = 1.0
    v = np.random.default_rng(5).uniform(-1, 1, size=(kv * d, lk)).astype(np.float32)
    params = {"heads": heads, "kv_heads": kv, "head_dim": d, "lq": lq, "lk": lk}
    step = Chain(FP32).run(kernel, params, {"p": p, "v": v}, check=True)
    assert step.result.passed, step.result.describe()
    o = np.asarray(step.result.outputs["o"]).reshape(heads, d, lq)
    vg = v.reshape(kv, d, lk)
    for h in range(heads):
        np.testing.assert_array_equal(o[h], vg[h // (heads // kv)][:, keys[h]])


def test_default_case_is_not_degenerate(cases, run_case):
    (case,) = [c for c in cases if c.name == "default"]
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    o = np.asarray(result.outputs["o"], dtype=np.float64)
    assert np.abs(o).max() <= 1.0, "a convex combination of V left V's range"
    assert o.std() > 0.05, "output is (near) constant"
    assert np.count_nonzero(o == 0) < o.size // 100, "output is mostly zero"
