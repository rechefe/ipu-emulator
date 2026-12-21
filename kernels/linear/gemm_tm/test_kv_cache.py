"""The expert self-attention's KV cache, written by gemm_tm's cm_out into ONE
channel-major region ["channels", lk = 291]: the prefix's 241 keys once (a
plain window 0 .. 240), then every flow step's 50 action keys at 241 .. 290
(cache_write: lanes 113 .. 127 of key tile 1 and 0 .. 34 of tile 2, the
rest of those rows stored back as they were). Steps run on one Chain, the
cache a Resident the step writes into (``at``).

Checked: after each step every key column against torch float64 (the prefix
from the prefix input, the window from that step's input), the prefix
columns bit-unchanged by the steps, and the second step overwriting the
first step's keys. Small channel counts keep the emulator time low; the
key geometry is SmolVLA's.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ipu_harness.chain import Chain
from ipu_harness.manifest import load_manifest
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
PREFIX, ACTIONS, LK = 241, 50, 291
IN, OUT = 160, 4


def _params(tokens, key_offset, cache_write):
    return {
        "tokens": tokens,
        "in_features": IN,
        "out_features": OUT,
        "cm_out": True,
        "cache_keys": LK,
        "key_offset": key_offset,
        "cache_write": cache_write,
    }


def _keys(x, w):
    return (np.asarray(x, np.float64) @ np.asarray(w, np.float64).T).T  # [OUT, tokens]


def test_prefix_then_steps_fill_one_cache_region():
    kernel = load_manifest(Path(__file__).parent)
    rng = np.random.default_rng(7)
    bound = 1.0 / np.sqrt(IN)
    w_prefix = rng.uniform(-bound, bound, (OUT, IN)).astype(np.float32)
    w_step = rng.uniform(-bound, bound, (OUT, IN)).astype(np.float32)
    x_prefix = rng.uniform(-2, 2, (PREFIX, IN)).astype(np.float32)

    chain = Chain(FP32)
    first = chain.run(kernel, _params(PREFIX, 0, False), {"x": x_prefix, "w": w_prefix})
    cache = chain.hold(first.resident["yc"])
    prefix = np.asarray(chain.read(cache)).reshape(OUT, -1)[:, :LK].copy()
    np.testing.assert_allclose(prefix[:, :PREFIX], _keys(x_prefix, w_prefix), rtol=1e-5, atol=1e-6)
    assert np.all(prefix[:, PREFIX:] == 0)

    last = None
    for _ in range(2):
        x_step = rng.uniform(-2, 2, (ACTIONS, IN)).astype(np.float32)
        run = chain.run(
            kernel, _params(ACTIONS, PREFIX, True), {"x": x_step, "w": w_step}, at={"yc": cache}
        )
        assert run.result.cycles > 0
        yc = np.asarray(chain.read(run.resident["yc"])).reshape(OUT, -1)[:, :LK]
        assert np.array_equal(yc[:, :PREFIX], prefix[:, :PREFIX]), "a prefix key changed"
        want = _keys(x_step, w_step)
        np.testing.assert_allclose(yc[:, PREFIX:], want, rtol=1e-5, atol=1e-6)
        if last is not None:
            assert not np.allclose(yc[:, PREFIX:], last), "the step did not overwrite its keys"
        last = yc[:, PREFIX:].copy()
        cache = run.resident["yc"]
    # The control: the same step without cache_write zeroes the prefix keys
    # that share its key tiles (lanes 0 .. 112 of tile 1): the test can see it.
    run = chain.run(
        kernel, _params(ACTIONS, PREFIX, False), {"x": x_step, "w": w_step}, at={"yc": cache}
    )
    yc = np.asarray(chain.read(run.resident["yc"])).reshape(OUT, -1)[:, :LK]
    assert np.all(yc[:, 128:PREFIX] == 0) and np.array_equal(yc[:, :128], prefix[:, :128])
