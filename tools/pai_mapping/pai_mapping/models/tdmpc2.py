"""TD-MPC2 (nicklashansen/tdmpc2), one MPPI control step, FP32, 1 GHz.

Verified config: horizon 3, 6 iterations, 512 samples (the 24 policy-prior trajectories are inside
the 512), 64 elites, 5 Q heads, 101 bins, SimNorm groups of 8, MLPs of two NormedLinear
(Linear -> LayerNorm -> Mish) plus a plain Linear (Q / reward / pi) or a NormedLinear with SimNorm
(dynamics, state encoder). Single task, dog-run: observation 223, action 38. Per plan: encode once;
policy prior (pi x3, dynamics x2 at batch 24); 6 x [3 x (reward + dynamics) + pi + 5 Q] at batch 512.
Sizes 5M (default), 19M, 48M; ``pixel5`` swaps the state encoder for the 4-conv pixel encoder.

Route: ``gemm_tm`` with bias, ``layernorm_rows``, SimNorm on ``softmax_groups_tm`` (group 8); the
docs total leaves the two-hot decode out (``decode5``: softmax over 101 bins padded to 128, one dot). [E] Mish has no kernel
(``gemm_tm`` act_out runs before the LayerNorm): 2 cycles a 128-lane row tile.
"""

from __future__ import annotations

from pai_mapping.core import Conv, Model, cdiv

ID = "tdmpc2"
TITLE = "TD-MPC2 5M (one MPPI step, 512 samples)"
DOCS_M = 192.7
PORTED_M = 192.7
DOCS_NOTE = ""
VARIANTS = {
    "size19": "19M model",
    "size48": "48M model",
    "pixel5": "5M model, pixel encoder",
    "decode5": "5M model with the on-chip two-hot decode",
}

MISH_CPT = 2  # [E] cycles a 128-lane row tile for a standalone Mish pass
NS, ITERS, NPI, H, NQ, NBINS, SIMG = 512, 6, 24, 3, 5, 101, 8
SIZES = {
    5: dict(enc=256, mlp=512, lat=512, nel=2),
    19: dict(enc=1024, mlp=1024, lat=768, nel=3),
    48: dict(enc=1792, mlp=1792, lat=768, nel=4),
}
OBS, ACT = 223, 38


def _mlp(
    m: Model, name: str, shape: tuple[int, int, list[int], int], act: str | None, calls: int
) -> None:
    """Linear(+b) -> LN -> Mish per hidden layer, then Linear (act None) or Linear -> LN -> SimNorm."""
    tok, i, dims, o = shape
    d = [i, *dims, o]
    for k in range(len(d) - 1):
        last = k == len(d) - 2
        m.gemm(f"{name} fc{k} {d[k]}->{d[k + 1]} +b", (tok, d[k], d[k + 1]), calls, has_bias=True)
        if last and act is None:
            continue
        m.ln(f"{name} LN{k} {d[k + 1]}", calls, tok, d[k + 1])
        if last:
            m.softmax_groups(f"{name} SimNorm g8 {d[k + 1]}", calls, tok, d[k + 1], SIMG)
        else:
            cyc = tok * cdiv(d[k + 1], 128) * MISH_CPT
            m.add(
                f"{name} Mish {d[k + 1]} [E {MISH_CPT} cyc/tile]", "[E] mish", calls, cyc, 0, " [E]"
            )


def _pixel_encoder(m: Model) -> None:
    spec = (("conv1 7x7 s2 9->32", 9, 64, 7, 2), ("conv2 5x5 s2 32->32", 32, 29, 5, 2))
    spec += (("conv3 3x3 s2 32->32", 32, 13, 3, 2), ("conv4 3x3 s1 32->32", 32, 6, 3, 1))
    for name, cin, h, k, s in spec:
        m.conv(f"pixel {name} +relu ({h}x{h})", Conv(cin, 32, h, h, k, s, 0, act=1))
    m.softmax_groups("pixel flatten + SimNorm g8 512", 1, 1, 512, SIMG)


def _build(size: int, pixel: bool = False, decode: bool = False) -> Model:
    tokens = NS
    c = SIZES[size]
    lat, mlp, enc = c["lat"], c["mlp"], c["enc"]
    m = Model(f"TD-MPC2 {size}M" + (" pixel" if pixel else ""))
    m.at("encoder")
    if pixel:
        lat = 512
        _pixel_encoder(m)
    else:
        _mlp(m, "state enc", (1, OBS, max(c["nel"] - 1, 1) * [enc], lat), "sim", 1)
    mid = [mlp, mlp]
    m.at("prior")
    _mlp(m, "pi(24)", (NPI, lat, mid, 2 * ACT), None, H)
    _mlp(m, "dynamics(24)", (NPI, lat + ACT, mid, lat), "sim", H - 1)
    m.at("mppi")
    _mlp(m, f"reward({tokens})", (tokens, lat + ACT, mid, NBINS), None, ITERS * H)
    _mlp(m, f"dynamics({tokens})", (tokens, lat + ACT, mid, lat), "sim", ITERS * H)
    _mlp(m, f"pi({tokens}) at z_H", (tokens, lat, mid, 2 * ACT), None, ITERS)
    _mlp(m, f"Q x5 ({tokens})", (tokens, lat + ACT, mid, NBINS), None, ITERS * NQ)
    if not decode:
        return m
    m.at("decode")
    calls = ITERS * (H + 2)
    m.softmax_groups(f"two-hot softmax 101->128 ({tokens})", calls, tokens, 128, 128)
    m.gemm(f"two-hot bin dot 128->1 ({tokens})", (tokens, 128, 1), calls)
    return m


def build() -> Model:
    return _build(5)


def size19() -> Model:
    return _build(19)


def size48() -> Model:
    return _build(48)


def pixel5() -> Model:
    return _build(5, pixel=True)


def decode5() -> Model:
    return _build(5, decode=True)
