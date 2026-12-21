"""ResNet-50 layer1's first bottleneck on one Chain in the column-phase-split
cm layout (conv2d_cm_cps), against torch in float64: the stem pool's P64 tm
image enters cm through cm_tm_convert_bf (to_cm, read as 2 x 64 channels),
the 1x1 convs are pwconv2d_cm calls per phase (each a slice of the planes),
the 3x3 is conv2d_cm_cps, and the block's 256-channel output leaves through
cm_tm_convert_bf (cm -> tm, 2 x 256 channels) as conv2d_tm's one pixel a row,
the layout layer2's conv2d_tm_agg reads. No other repack. Then the real
shapes (BEVFormer-tiny, 6 cameras at 480 x 800: layer1 at 120 x 200) old vs
new, every count from its kernel's pinned formula.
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
LANES = 128
HERE = Path(__file__).parent


def _load(path):
    spec = importlib.util.spec_from_file_location(f"r50_cps_{path.parent.name}_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CPS = _load(HERE / "conv2d_cm_cps" / "test_conv2d_cm_cps.py")
CPS_PACK = _load(HERE / "conv2d_cm_cps" / "pack.py")
PW = _load(HERE / "pwconv2d_cm" / "test_pwconv2d_cm.py")
BF = _load(HERE / "cm_tm_convert_bf" / "walk.py")
C64 = _load(HERE / "conv2d_tm_c64" / "test_conv2d_tm_c64.py")
C64B = _load(HERE / "conv2d_tm_c64b" / "test_conv2d_tm_c64b.py")
C1X1 = _load(HERE / "conv1x1_tm_c64" / "test_conv1x1_tm_c64.py")
C2 = _load(HERE / "conv2d_tm" / "test_conv2d_tm.py")


def layer(rng, cin, cout, k):
    bound = 1.0 / np.sqrt(cin * k * k)
    w = rng.uniform(-bound, bound, (cout, cin, k, k)).astype(np.float32).astype(np.float64)
    b = rng.uniform(-bound, bound, cout).astype(np.float32).astype(np.float64)
    return w, b


def wb_of(w, b):
    return np.concatenate([w.reshape(w.shape[0], -1), b[:, None]], axis=1).astype(np.float32)


def tconv(x, w, b, pad):
    return F.conv2d(
        torch.from_numpy(x)[None], torch.from_numpy(w), torch.from_numpy(b), padding=pad
    )[0].numpy()


def bf(channels, h, w, to_cm):
    return BF.walk({"channels": channels, "h": h, "w": w, "pad": 1, "stride": 1, "to_cm": to_cm})[
        "cycles"
    ]


def pw(cin, cout, h, w, act, res):
    return PW.expected_cycles(
        {"cin": cin, "cout": cout, "h": h, "w": w, "pad": 1, "act": act, "res": res}
    )


def cps(cin, cout, h, w):
    return CPS.expected_cycles({"cin": cin, "cout": cout, "h": h, "w": w, "act": 1})


def test_the_first_bottleneck_stays_cm_between_the_pool_and_layer2():
    rng = np.random.default_rng(50)
    h, w2 = 5, 9  # a 5 x 18 image: 9 columns a phase
    img = rng.uniform(0, 1, (64, h, 2 * w2)).astype(np.float32).astype(np.float64)  # post-ReLU pool
    reduce_, conv3, expand, down = (
        layer(rng, 64, 64, 1),
        layer(rng, 64, 64, 3),
        layer(rng, 64, 256, 1),
        layer(rng, 64, 256, 1),
    )
    chain = Chain(FP32)
    pwk = load_manifest(HERE / "pwconv2d_cm")
    bfk = load_manifest(HERE / "cm_tm_convert_bf")
    cpk = load_manifest(HERE / "conv2d_cm_cps")
    nb = CPS_PACK.geometry({"h": h, "w": w2, "pad": 1})["nb"]

    p64 = img.transpose(1, 2, 0).reshape(h, w2, 128).astype(np.float32)  # the pool's P64 rows
    geo = {"h": h, "w": w2, "pad": 1}
    enter = chain.run(bfk, {"channels": 128, **geo, "to_cm": True}, {"x_tm": p64})
    x = chain.hold(enter.resident["y_cm"])
    assert enter.result.cycles == bf(128, h, w2, True)

    def per_phase(src, cin, cout, wb, act, r=None):
        out = chain.hold(chain.reserve(2 * cout * nb, pack="cm_plane"))
        for p in range(2):
            ins = {"x": src.slice(p * cin * nb, cin * nb), "wb": wb}
            if r is not None:
                ins["r"] = r.slice(p * cout * nb, cout * nb)
            dims = {"cin": cin, "cout": cout, **geo, "act": act, "res": r is not None}
            step = chain.run(pwk, dims, ins, at={"y": out.slice(p * cout * nb, cout * nb)})
            assert step.result.cycles == pw(cin, cout, h, w2, act, r is not None)
        return out

    a = per_phase(x, 64, 64, wb_of(*reduce_), act=2)
    mid = chain.run(
        cpk, {"cin": 64, "cout": 64, **geo, "act": 1}, {"x": a, "wb": wb_of(*conv3)}, check=True
    )
    assert mid.result.passed, mid.result.describe()
    assert mid.result.cycles == cps(64, 64, h, w2)
    y3 = chain.hold(mid.resident["y"])
    sc = per_phase(x, 64, 256, wb_of(*down), act=0)
    out = per_phase(y3, 64, 256, wb_of(*expand), act=2, r=sc)
    leave = chain.run(bfk, {"channels": 512, **geo, "to_cm": False}, {"x_cm": out})
    assert leave.result.cycles == bf(512, h, w2, False)

    t1 = np.maximum(tconv(img, *reduce_, 0), 0)
    t2 = np.maximum(tconv(t1, *conv3, 1), 0)
    want = np.maximum(tconv(t2, *expand, 0) + tconv(img, *down, 0), 0)  # [256, h, 2 w2]
    y = np.asarray(leave.result.outputs["y_tm"], dtype=np.float64).reshape(
        h, 2 * w2, 256
    )  # one pixel a row
    np.testing.assert_allclose(y.transpose(2, 0, 1), want, rtol=1e-4, atol=1e-4)
    assert want.std() > 0.05 and (t2 > 0).mean() > 0.2


#: BEVFormer-tiny's ResNet-50 layer1 at 120 x 200, per camera: today's route
#: (conv2d_tm_c64 / conv2d_tm_c64b / conv2d_tm / conv1x1_tm_c64, P64 and one
#: pixel a row) against the cps route; cycles a camera.
H, W = 120, 200
OLD = {
    "1x1 64->64": 1_608_367,
    "3x3 64": 7_706_121,
    "1x1 64->256 +res": 3_456_734,
    "downsample 1x1 64->256": 3_456_730,
    "1x1 256->64": 3_084_129,
}
NEW = {
    "1x1 64->64": 807_310,
    "3x3 64": 7_276_169,
    "1x1 64->256 +res": 3_278_870,
    "downsample 1x1 64->256": 3_229_194,
    "1x1 256->64": 3_228_192,
}
COUNT = {
    "1x1 64->64": 1,
    "3x3 64": 3,
    "1x1 64->256 +res": 3,
    "downsample 1x1 64->256": 1,
    "1x1 256->64": 2,
}
ENTER, LEAVE = 199_577, 748_418


def test_layer1_old_vs_new_at_120_x_200():
    def geo(cin, cout, k, act=1, res=0):
        return dict(
            cin=cin,
            cout=cout,
            h_in=H,
            w_in=W,
            kh=k,
            kw=k,
            sh=1,
            sw=1,
            ph=k // 2,
            pw=k // 2,
            act=act,
            residual=res,
        )

    assert {
        "1x1 64->64": C64.expected_cycles(geo(64, 64, 1)),
        "3x3 64": C64B.expected_cycles(geo(64, 64, 3)),
        "1x1 64->256 +res": C2.expected_cycles(geo(64, 256, 1, res=1)),
        "downsample 1x1 64->256": C2.expected_cycles(geo(64, 256, 1, act=0)),
        "1x1 256->64": C1X1.expected_cycles(
            dict(cin=256, cout=64, h_in=H, w_in=W, sh=1, sw=1, act=1)
        ),
    } == OLD
    w2 = W // 2
    assert {
        "1x1 64->64": 2 * pw(64, 64, H, w2, 2, False),
        "3x3 64": cps(64, 64, H, w2),
        "1x1 64->256 +res": 2 * pw(64, 256, H, w2, 2, True),
        "downsample 1x1 64->256": 2 * pw(64, 256, H, w2, 0, False),
        "1x1 256->64": 2 * pw(256, 64, H, w2, 2, False),
    } == NEW
    assert (bf(128, H, w2, True), bf(512, H, w2, False)) == (ENTER, LEAVE)
    old = sum(COUNT[k] * v for k, v in OLD.items())
    new = sum(COUNT[k] * v for k, v in NEW.items()) + ENTER + LEAVE
    assert NEW["3x3 64"] < OLD["3x3 64"] and new < old - 1_500_000


CONV_PACK = _load(HERE / "conv2d_tm" / "pack.py")
C3 = _load(HERE / "conv2d_tm_c3" / "test_conv2d_tm_c3.py")


def test_the_stem_as_a_cm_pointwise_conv_over_host_patches():
    """The 7x7 s2 3 -> 64 stem (+ ReLU) as pwconv2d_cm over the host's im2col
    (147 patch features as channels, the output pixels in the lanes, pad 0:
    no ring), then cm_tm_convert_bf to one pixel a row, the x maxpool2d_tm
    (x_p64 = 0, the same cycles as x_p64 = 1) pools into P64 for the cps
    entry. The host gathers patches as it does for conv2d_tm_c3 (pairs)."""
    rng = np.random.default_rng(7)
    img = rng.uniform(-1, 1, (11, 10, 3)).astype(np.float32).astype(np.float64)
    w, b = layer(rng, 3, 64, 7)
    patches = CONV_PACK.im2col(img, 7, 7, (2, 2), (3, 3))  # [ho wo, 147], wb's column order
    ho, wo = (11 + 6 - 7) // 2 + 1, (10 + 6 - 7) // 2 + 1
    x = patches.T.reshape(147, ho, wo).astype(np.float32)
    chain = Chain(FP32)
    geo = {"h": ho, "w": wo, "pad": 0}
    dims = {"cin": 147, "cout": 64, **geo, "act": 2, "res": False}
    stem = chain.run(load_manifest(HERE / "pwconv2d_cm"), dims, {"x": x, "wb": wb_of(w, b)})
    leave = chain.run(
        load_manifest(HERE / "cm_tm_convert_bf"),
        {"channels": 64, **geo, "to_cm": False},
        {"x_cm": stem.resident["y"]},
    )
    want = np.maximum(tconv(img.transpose(2, 0, 1), w, b, 3)[:, ::2, ::2], 0)
    y = np.asarray(leave.result.outputs["y_tm"], dtype=np.float64).reshape(ho, wo, 64)
    np.testing.assert_allclose(y.transpose(2, 0, 1), want, rtol=1e-4, atol=1e-5)
    assert (want > 0).mean() > 0.2
    assert stem.result.cycles == PW.expected_cycles(dims)


def test_the_stem_old_vs_new_at_480_x_800():
    """BEVFormer-tiny's stem a camera: conv2d_tm_c3 (77%) against
    pwconv2d_cm over patches (99% of its 147-deep MACs) + the cm -> tm
    conversion; maxpool2d_tm reads either layout at the same cycles."""
    old = C3.expected_cycles(
        dict(cin=3, cout=64, kh=7, kw=7, sh=2, sw=2, ph=3, pw=3, act=1, h_in=480, w_in=800)
    )
    stem = PW.expected_cycles(
        {"cin": 147, "cout": 64, "h": 240, "w": 400, "pad": 0, "act": 2, "res": False}
    )
    conv = BF.walk({"channels": 64, "h": 240, "w": 400, "pad": 0, "stride": 1, "to_cm": False})[
        "cycles"
    ]
    assert (old, stem, conv) == (9_120_004, 7_104_135, 679_599)
    assert stem + conv < old - 1_300_000
