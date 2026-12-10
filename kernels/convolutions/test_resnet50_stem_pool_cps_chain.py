"""The ResNet-50 stem, its pool and layer1's first 3x3 on one Chain, all
channel-major, against torch in float64: the 7x7 s2 3 -> 64 stem (+ ReLU)
is pwconv2d_cm over host patches laid out as maxpool2d_cm_cps's x (pad 0,
8 nbx rows of 128 a channel: the host orders the patches by pack.py's
source_index), maxpool2d_cm_cps pools it straight into conv2d_cm_cps's
column-phase-split planes, and conv2d_cm_cps reads them. No conversion.
Then BEVFormer-tiny's real shapes (6 cameras at 480 x 800) old vs new,
every count from its kernel's pinned formula.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ipu_harness.chain import Chain
from ipu_harness.manifest import load_manifest
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
HERE = Path(__file__).parent
CONV = HERE
POOLING = HERE.parent / "pooling"


def _load(path):
    spec = importlib.util.spec_from_file_location(f"r50_pool_{path.parent.name}_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


POOL = _load(POOLING / "maxpool2d_cm_cps" / "pack.py")
POOL_T = _load(POOLING / "maxpool2d_cm_cps" / "test_maxpool2d_cm_cps.py")
MP_TM = _load(POOLING / "maxpool2d_tm" / "test_maxpool2d_tm.py")
PW = _load(CONV / "pwconv2d_cm" / "test_pwconv2d_cm.py")
BF = _load(CONV / "cm_tm_convert_bf" / "walk.py")
CPS = _load(CONV / "conv2d_cm_cps" / "test_conv2d_cm_cps.py")
CPS_PACK = _load(CONV / "conv2d_cm_cps" / "pack.py")
CONV_PACK = _load(CONV / "conv2d_tm" / "pack.py")


def layer(rng, cin, cout, k):
    bound = 1.0 / np.sqrt(cin * k * k)
    w = rng.uniform(-bound, bound, (cout, cin, k, k)).astype(np.float32).astype(np.float64)
    b = rng.uniform(-bound, bound, cout).astype(np.float32).astype(np.float64)
    return w, b


def wb_of(w, b):
    return np.concatenate([w.reshape(w.shape[0], -1), b[:, None]], axis=1).astype(np.float32)


def stem_dims(h, w):
    """pwconv2d_cm's dims for the stem writing maxpool2d_cm_cps's x: the pool
    output h x 2 w (stem output 2 h x 4 w), 8 nbx rows of 128 a channel."""
    nbx = POOL.nbx({"h": h, "w": w})
    return {"cin": 147, "cout": 64, "h": 8 * nbx, "w": 128, "pad": 0, "act": 2, "res": False}


def test_stem_pool_and_the_cps_3x3_stay_cm():
    rng = np.random.default_rng(50)
    h, w = 5, 9  # pool output 5 x 18 (9 columns a phase); stem output 10 x 36
    img = rng.uniform(-1, 1, (20, 72, 3)).astype(np.float32).astype(np.float64)
    stem_w, conv3 = layer(rng, 3, 64, 7), layer(rng, 64, 8, 3)
    patches = CONV_PACK.im2col(img, 7, 7, (2, 2), (3, 3))  # [10 * 36, 147]
    src = POOL.source_index({"h": h, "w": w})  # [8 nbx, 128] stem pixels
    x = patches[src].transpose(2, 0, 1).astype(np.float32)  # [147, 8 nbx, 128]

    chain = Chain(FP32)
    dims = stem_dims(h, w)
    stem = chain.run(load_manifest(CONV / "pwconv2d_cm"), dims, {"x": x, "wb": wb_of(*stem_w)})
    assert stem.result.cycles == PW.expected_cycles(dims)
    pdims = {"c": 64, "h": h, "w": w}
    pool = chain.run(
        load_manifest(POOLING / "maxpool2d_cm_cps"), pdims, {"x": stem.resident["y"]}, check=True
    )
    assert pool.result.passed, pool.result.describe()
    assert pool.result.cycles == POOL_T.expected_cycles(pdims)
    cdims = {"cin": 64, "cout": 8, "h": h, "w": w, "act": 1}
    mid = chain.run(
        load_manifest(CONV / "conv2d_cm_cps"),
        cdims,
        {"x": pool.resident["y"], "wb": wb_of(*conv3)},
        check=True,
    )
    assert mid.result.passed, mid.result.describe()
    assert mid.result.cycles == CPS.expected_cycles(cdims)

    t = torch.from_numpy(img.transpose(2, 0, 1))[None]
    s = F.relu(F.conv2d(t, torch.from_numpy(stem_w[0]), torch.from_numpy(stem_w[1]), 2, 3))
    pooled = F.max_pool2d(s, 3, stride=2, padding=1)
    want = F.relu(F.conv2d(pooled, torch.from_numpy(conv3[0]), torch.from_numpy(conv3[1]), 1, 1))
    want = want[0].numpy()  # [8, 5, 18]
    got = CPS_PACK.merge(np.asarray(mid.result.outputs["y"], dtype=np.float64))
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
    assert (want > 0).mean() > 0.2 and (s > 0).float().mean() > 0.2


#: BEVFormer-tiny a camera: the stem's output (240 x 400, 64 channels) to
#: layer1's cps planes (120 x 200 pooled, w = 100 a phase).
H, W = 120, 100
OLD = {
    "cm -> tm (stem out)": 679_599,
    "maxpool2d_tm (P64)": 216_604,
    "tm -> cm (cps entry)": 199_577,
}
STEM_OLD, STEM_NEW, POOL_NEW = 7_104_135, 7_274_631, 110_791


def test_the_stem_to_layer1_route_old_vs_new_at_480_x_800():
    """Old: the stem (pad 0, 240 x 400) + three steps; new: the stem over
    the pool's 8 nbx = 768 rows a channel (+18 rows: column -1, row -1 and
    the frame's tails) + maxpool2d_cm_cps. Per camera and over 6."""
    old = {
        "cm -> tm (stem out)": BF.walk(
            {"channels": 64, "h": 240, "w": 400, "pad": 0, "stride": 1, "to_cm": False}
        )["cycles"],
        "maxpool2d_tm (P64)": MP_TM.expected_cycles({"channels": 64, "h_in": 240, "w_in": 400}),
        "tm -> cm (cps entry)": BF.walk(
            {"channels": 128, "h": H, "w": W, "pad": 1, "stride": 1, "to_cm": True}
        )["cycles"],
    }
    assert old == OLD and sum(OLD.values()) == 1_095_780
    stem_old = PW.expected_cycles(
        {"cin": 147, "cout": 64, "h": 240, "w": 400, "pad": 0, "act": 2, "res": False}
    )
    stem_new = PW.expected_cycles(stem_dims(H, W))
    pool = POOL_T.expected_cycles({"c": 64, "h": H, "w": W})
    assert (stem_old, stem_new, pool) == (STEM_OLD, STEM_NEW, POOL_NEW)
    new = stem_new - stem_old + pool
    assert new == 281_287
    assert sum(OLD.values()) - new == 814_493  # a camera
    assert 6 * (sum(OLD.values()) - new) == 4_886_958
