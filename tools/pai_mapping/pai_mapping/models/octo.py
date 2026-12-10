"""Octo-Base (93M), one inference = one 4 x 7 action chunk, FP32, 1 GHz. [M] for the schedule, config verified.

Config (octo-base-1.5): d 768, 12 layers, 12 heads of 64, MLP 3072, pre-LN, gelu(tanh); a
SmallStem16 per camera (4 x conv3x3 s2 32 / 96 / 192 / 384 + GroupNorm(32) + relu, 1x1 to 512,
Dense to 768; the task-image channels are 0 for language goals, so cin = 3); primary 256 px ->
256 tokens, wrist 128 px -> 64 tokens; T5-base on the host, 16 language tokens; window 2; one
readout; a diffusion MLP head of 20 steps, chunk 4 x 7. Sequence (repeat_task_tokens): 16 prefix
tokens + 2 x (256 + 64 + 16 + 1 = 337) = 690, block-causal.

Default ``build()`` = **B**, the exact optimisations: the language prefix's K / V cached per
episode, the past frame's stem tokens cached, attention split (frame 0's queries over 353 keys,
frame 1's over all 690). Variants: ``naive`` (A, everything recomputed, one masked 690 x 690
call) and ``cached_kv`` (C, the past frame's K / V cached too: approximate, only the new frame's
337 tokens run, the two ring slots averaged).

Route: attention on the cheaper of the head-pair ``_tm`` and the general ``_hd`` kernels,
K / V channel-major (the K bias dropped, the V bias folded into out_proj), the head's one-token
GEMMs on gemm_tm. GroupNorm: the one-tile header formula, multi-tile points are emulator runs.
The T5 encoder and the language-prefix pass run once an episode and are not in the totals.
"""

from __future__ import annotations

from pai_mapping.core import Att, Conv, Model, groupnorm_one_tile_cycles

ID = "octo"
TITLE = "Octo-Base (B: exact, prefix K / V cached)"
DOCS_M = 518.6
PORTED_M = 518.1
DOCS_NOTE = "router improvement in the stems: conv1 (cin 3) on conv2d_tm_c3 instead of conv2d_tm (-0.49 M a frame pair of cameras), conv2 / conv3 on the channel-major route (-0.12 M), conv4 on conv2d_tm_agg; cached variant C 272.5 M (docs 273.1)"
VARIANTS = {"naive": "A: nothing cached", "cached_kv": "C: past frame's K / V cached"}

D, NL, NH, FF = 768, 12, 12, 3072
WIN, NLANG, NRO = 2, 16, 1
PRIM, WRIST = 256, 128
NPRIM, NWRIST = 16 * 16, 8 * 8
FT = NPRIM + NWRIST + NLANG + NRO
NP = NLANG
NTOK = NP + WIN * FT
ADIM, HOR, STEPS, HID, NBLK = 7, 4, 20, 256, 3
_BR = dict(has_bias=True, has_residual=True)

#: multi-tile GroupNorm(32) + relu points (channels, rows) -> cycles: emulator runs of
#: groupnorm_mish_tm (no pinned formula past one tile).
GN_RUNS = {(192, 1024): 8475, (384, 256): 3364, (192, 256): 2331, (384, 64): 1060}


def _gn(m: Model, name: str, channels: int, rows: int, calls: int) -> None:
    if channels <= 128:
        cyc, kernel = groupnorm_one_tile_cycles(rows, 32), "groupnorm_mish_tm relu"
    else:
        cyc, kernel = GN_RUNS[channels, rows], "groupnorm_mish_tm relu (emulator run)"
    m.add(name, kernel, calls, cyc)


def _stem(m: Model, cam: str, size: int, ntok: int, calls: int) -> None:
    h, cin = size, 3
    for li, cout in enumerate((32, 96, 192, 384), 1):
        conv = Conv(cin, cout, h, h, 3, 2, 1)
        ho = conv.out[0]
        note = " cin 3 (task-image channels are 0: dropped)" if li == 1 else ""
        m.conv(f"{cam} conv{li} 3x3 s2 {cin}->{cout} ({h}x{h}->{ho}x{ho}){note}", conv, calls)
        _gn(m, f"{cam} GroupNorm(32)+relu, T={ho * ho}", cout, ho * ho, calls)
        h, cin = ho, cout
    m.gemm(f"{cam} 1x1 conv 384->512 o Dense 512->768 (fused) +b +pos(res)", (ntok, 384, D),
           calls, **_BR)  # fmt: skip


def _stems(m: Model, frames: int) -> None:
    m.at("Stem primary 256x256 (SmallStem16 -> 16x16 tokens)")
    _stem(m, "primary", PRIM, NPRIM, frames)
    m.at("Stem wrist 128x128 (-> 8x8 tokens)")
    _stem(m, "wrist", WRIST, NWRIST, frames)


def _layer(m: Model, qtok: int, kvtok: int, attn_calls: list, cache=None, n: int = NL) -> None:
    """One Octo block, ``n`` instances."""
    kw = dict(cm_out=True)
    if cache:
        kw |= dict(cache_write=True, key_offset=cache[0], cache_keys=cache[1])
    m.ln("LayerNorm 1", n, qtok if qtok == kvtok else kvtok, D)
    m.gemm("q_proj +b", (qtok, D, D), n, has_bias=True)
    m.gemm("k_proj K^T", (kvtok, D, D), n, **kw)
    m.gemm("v_proj V^T", (kvtok, D, D), n, **kw)
    for tag, lq, lk in attn_calls:
        m.attn(f"12x64 {tag}", Att(NH, 64, lq, lk, masked=True), n)
    m.gemm("out_proj +b(+V bias) +res", (qtok, D, D), n, **_BR)
    m.ln("LayerNorm 2", n, qtok, D)
    m.gemm("fc1 768->3072 +b gelu(tanh)", (qtok, D, FF), n, has_bias=True, act_out=2)
    m.gemm("fc2 3072->768 +b +res", (qtok, FF, D), n, **_BR)


def _head(m: Model) -> None:
    """DiffusionActionHead: one readout token; the obs term of Dense(828 -> 256) is hoisted."""
    a = ADIM * HOR
    m.at("encoder_norm + diffusion head (20 steps)")
    m.ln("encoder_norm on the last readout row only", 1, 1, D)
    m.gemm("obs term 768->256 (once, hoisted)", (1, D, HID))
    m.gemm(
        "step in: 28->256, bias row = time table[t] + b, seed = obs term", (1, a, HID), STEPS, **_BR
    )
    m.ln("block LN 256", STEPS * NBLK, 1, HID)
    m.gemm("block fc 256->1024 +b swish", (1, HID, 4 * HID), STEPS * NBLK, has_bias=True, act_out=1)
    m.gemm("block fc 1024->256 +b +res (last block: swish fused)", (1, 4 * HID, HID),
           STEPS * NBLK, has_bias=True, has_residual=True, act_out=1)  # fmt: skip
    m.gemm("step out 256->28 +b", (1, HID, a), STEPS, has_bias=True)


def _prefix_proj(m: Model) -> None:
    m.at("Prefix projection")
    m.gemm("language projection 768->768 +b +pos(res), 16 tokens", (NP, D, D), **_BR)


def naive() -> Model:
    m = Model("Octo-Base A: nothing cached")
    _stems(m, WIN)
    _prefix_proj(m)
    m.at("Transformer x12 (690 tokens, one masked 690x690 call)")
    _layer(m, NTOK, NTOK, [("690x690 block-causal", NTOK, NTOK)])
    _head(m)
    return m


def build() -> Model:
    m = Model(TITLE)
    _stems(m, 1)
    _prefix_proj(m)
    m.at("Transformer x12 (674 tokens, 2 split attention calls; prefix K/V in cache)")
    calls = [
        ("f0 queries x [prefix+f0] block-causal", FT, NP + FT),
        ("f1 queries x all keys", FT, NTOK),
    ]
    _layer(m, WIN * FT, WIN * FT, calls, cache=(NP, NTOK))
    _head(m)
    return m


def cached_kv() -> Model:
    """The two ring slots alternate, so each row is the average of slot 0 and slot 1."""
    slots = []
    for slot in range(2):
        s = Model()
        _layer(s, FT, FT, [("f1 queries x all keys", FT, NTOK)], cache=(NP + FT * slot, NTOK))
        slots.append(s)
    m = Model("Octo-Base C: past frame's K / V cached")
    _stems(m, 1)
    _prefix_proj(m)
    m.at("Transformer x12 (337 new tokens, K/V of the past frame cached)")
    for a, b in zip(*(s.rows for s in slots), strict=True):
        m.add(a.name, a.kernel, a.calls, (a.cycles + b.cycles) // 2, a.macs)
    _head(m)
    return m
