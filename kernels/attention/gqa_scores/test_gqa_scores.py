"""gqa_scores outputs a broken kernel could not produce.

- Each query head reads its own KV group: with Q = 1 and K[g] = g + 1, every
  score of head h is scale * head_dim * (h // group + 1) (a wrong group, a
  head read twice or a shifted block shows up).
- The default case is not degenerate: masked scores are exactly the mask
  bias, the kept ones are real dot products (spread, not the bias, not 0).
"""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.cases import inputs_for
from ipu_harness.chain import Chain
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32


@pytest.mark.parametrize("masked", [True, False])
def test_each_head_reads_its_kv_group(kernel, masked):
    heads, kv, d, lq, lk = 6, 3, 8, 130, 5
    q = np.ones((heads * d, lq), np.float32)
    k = np.ones((kv, lk, d), np.float32) * np.arange(1, kv + 1, dtype=np.float32)[:, None, None]
    inputs = {"q": q, "k": k}
    params = {"heads": heads, "kv_heads": kv, "head_dim": d, "lq": lq, "lk": lk, "masked": masked}
    if masked:
        inputs["m"] = np.zeros((lk, lq), np.float32)
    step = Chain(FP32).run(kernel, params, inputs, check=True)
    assert step.result.passed, step.result.describe()
    s = np.asarray(step.result.outputs["s"])
    for h in range(heads):
        np.testing.assert_array_equal(s[h], np.float32(0.125 * d * (h // (heads // kv) + 1)))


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
