"""MBConv blocks on the pixels-in-lanes (cm) kernels, shared by RT-1 and NoMaD.

A block's ops (expand, depthwise, squeeze-excite + project, ...) each run on the token-major (tm)
kernels or on the channel-major (cm) ones; a layout search over the blocks picks one per op and
charges every tm <-> cm conversion (``cm_tm_convert`` and ``cm_tm_convert_bf``, a stride-2 depthwise
as ``dwconv2d_cm`` + ``cm_decimate`` or a strided convert). Cycles are the kernels' own formulas
(``expected_cycles`` or ``walk.py``); the search is the mapping's, not a kernel.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from pai_mapping.core import cdiv, cycles_of, kernel_test, load

PAD = 2  # one plane pad for every cm tensor (k5 needs 2)
LAYOUTS = ("cm", "tm")


def _ct(c: int) -> int:
    return cdiv(c, 128)


def parts(c: int) -> list[int]:
    """conv2d_tm / dwconv2d_tm refuse a split last tile: main + remainder tensors."""
    return [c] if c <= 128 or c % 128 == 0 else [128 * (c // 128), c % 128]


def gemm_cycles(tokens: int, i: int, o: int, **kw) -> int:
    gemm = kernel_test("linear", "gemm_tm")
    return gemm.expected_cycles(gemm._params(tokens=tokens, in_features=i, out_features=o, **kw))


# --- token-major op costs ----------------------------------------------------------


def tm_pointwise(cin: int, cout: int, hw: int, act: int = 0, resid: bool = False) -> int:
    """1x1 conv on conv2d_tm, cin split in main + remainder tensors when needed (chained)."""
    conv = cycles_of("convolutions", "conv2d_tm")
    ps = parts(cin)
    total = 0
    for i, cp in enumerate(ps):
        p = dict(
            cin=cp, cout=cout, h_in=hw, w_in=hw, kh=1, kw=1, sh=1, sw=1, ph=0, pw=0,
            act=act if i == len(ps) - 1 else 0, residual=resid or i > 0,
        )  # fmt: skip
        total += conv(p)
    return total


def tm_depthwise(c: int, hw: int, k: int, stride: int, act: int) -> int:
    dw = cycles_of("convolutions", "dwconv2d_tm")
    p = dict(
        channels=c, h_in=hw, w_in=hw, kh=k, kw=k, sh=stride, sw=stride, ph=k // 2, pw=k // 2, act=act
    )  # fmt: skip
    return sum(dw(dict(p, channels=cp)) for cp in parts(c))


def tm_se(c: int, red: int, pixels: int) -> int:
    """pool -> FC reduce silu -> FC expand -> channel_scale_rows (sigmoid)."""
    pool = cycles_of("pooling", "global_avgpool_tm")(pixels, c)
    scale = cycles_of("elementwise", "channel_scale_rows")(pixels, c)
    fc = gemm_cycles(1, c, red, has_bias=True, act_out=1) + gemm_cycles(1, red, c, has_bias=True)
    return pool + fc + scale


# --- channel-major op costs (None when a kernel refuses the shape) -----------------


def _walk(rel: str):
    return load(rel).walk


def _convert_old(c: int, hw: int, frm: str, to: str, stride: int) -> int | None:
    if frm == to:
        return 0
    if c - 128 * (_ct(c) - 1) < 3:
        return None
    geo = dict(channels=c, h=hw, w=hw, pad=PAD, stride=stride, to_cm=to == "cm")
    return _walk("convolutions/cm_tm_convert/walk.py")(geo)["cycles"]


def convert(c: int, hw: int, frm: str, to: str, stride: int = 1) -> int | None:
    """Layout conversion cycles: the cheaper of cm_tm_convert and cm_tm_convert_bf, None if refused."""
    a = _convert_old(c, hw, frm, to, stride)
    if frm == to or stride != 1 or c - 128 * (_ct(c) - 1) < 5:
        return a
    geo = dict(channels=c, h=hw, w=hw, pad=PAD, stride=1, to_cm=to == "cm")
    b = _walk("convolutions/cm_tm_convert_bf/walk.py")(geo)["cycles"]
    return b if a is None else min(a, b)


def decimate(c: int, hw: int) -> int | None:
    """cm_decimate (cm plane hw -> ceil(hw / 2)); None above w 256."""
    if hw > 256:
        return None
    geo = dict(channels=c, h=hw, w=hw, pad=PAD, pad_out=PAD)
    return _walk("convolutions/cm_decimate/walk.py")(geo)["cycles"]


def _dw_ok(k: int, w: int) -> bool:
    kp = (k - 1) // 2
    dd = kp * (w + PAD) + kp
    a = (127 + dd) // 128 + -(-dd // 128)
    extra = max(0, a - 3) * max(0, (kp - 1) * (w + PAD) + kp - 128 * (-(-dd // 128) - 1))
    return max(0, kp - PAD) + max(0, a - 4) + extra == 0


def cm_pointwise(cin: int, cout: int, hw: int, act: int = 0, res: bool = False) -> int | None:
    if cin > 255:
        return None
    pw = cycles_of("convolutions", "pwconv2d_cm")
    return pw(dict(cin=cin, cout=cout, h=hw, w=hw, pad=PAD, act=act, res=res))


def cm_depthwise(c: int, hw: int, k: int, act: int) -> int | None:
    if not _dw_ok(k, hw):
        return None
    return cycles_of("convolutions", "dwconv2d_cm")(
        dict(channels=c, h=hw, w=hw, k=k, pad=PAD, act=act)
    )


def cm_se(c: int, hw: int, fold: bool = False, cout: int = 1) -> int | None:
    if c > 255:
        return None
    se = cycles_of("convolutions", "se_cm")
    return se(dict(channels=c, h=hw, w=hw, pad=PAD, fold=fold, cout=cout))


def cm_groupnorm(c: int, hw: int, act: int) -> int | None:
    g = max(1, c // 16)
    nb = cdiv((hw + 2 * PAD) * (hw + PAD) + PAD, 128)
    cpg = c // g
    if g > 64 or nb > 255 or cpg * nb > 32767 or (c > 128 and 128 % cpg):
        return None
    gn = cycles_of("normalize", "groupnorm_cm")
    return gn(dict(channels=c, groups=g, h=hw, w=hw, pad=PAD, act=act))


def cm_plane_blocks(hw: int) -> int:
    """128-lane rows of one padded cm plane."""
    return cdiv((hw + 2 * PAD) * (hw + PAD) + PAD, 128)


# --- the layout search -----------------------------------------------------------------


@dataclass
class Op:
    """One op of a block: input channels / map side, and ``f(layout)`` -> [(out layout, cycles, convert part)]."""

    name: str
    c_in: int
    hw_in: int
    f: Callable[[str], list[tuple[str, int | None, int]]]


@dataclass
class Step:
    """One op of the chosen plan: layouts in / used / out, convert cycles, total cycles (convert included)."""

    name: str
    frm: str
    used: str
    out: str
    conv: int
    cycles: int


@dataclass
class Plan:
    cost: int
    blocks: list[tuple[str, list[Step]]] = field(default_factory=list)


def _chain(ops: list[Op], start: str) -> dict[str, tuple[int, list[Step]]]:
    state: dict[str, tuple[int, list[Step]]] = {start: (0, [])}
    for op in ops:
        new: dict[str, tuple[int, list[Step]]] = {}
        for layout, (c0, p0) in state.items():
            for used in LAYOUTS:
                cv = convert(op.c_in, op.hw_in, layout, used)
                if cv is None:
                    continue
                for out, cyc, part in op.f(used):
                    if cyc is None:
                        continue
                    total = c0 + cv + cyc
                    step = Step(op.name, layout, used, out, cv + part, cyc + cv)
                    if out not in new or total < new[out][0]:
                        new[out] = (total, [*p0, step])
        state = new
    return state


def _finish(state: dict, c_out: int, hw_out: int) -> dict[str, tuple[int, list[Step]]]:
    out: dict[str, tuple[int, list[Step]]] = {}
    for target in LAYOUTS:
        for layout, (c0, p0) in state.items():
            cv = convert(c_out, hw_out, layout, target)
            if cv is None:
                continue
            total = c0 + cv
            if target not in out or total < out[target][0]:
                tail = [Step("out convert", layout, layout, target, cv, cv)] if cv else []
                out[target] = (total, [*p0, *tail])
    return out


def network(blocks: list, start: str = "tm") -> Plan:
    """Best plan ending token-major. ``blocks``: (tag, c_out, hw_out, ops_fn(layout_in) -> [Op])."""
    state: dict[str, tuple[int, list]] = {start: (0, [])}
    for tag, c_out, hw_out, ops_fn in blocks:
        new: dict[str, tuple[int, list]] = {}
        for layout, (c0, p0) in state.items():
            for lo, (c, path) in _finish(_chain(ops_fn(layout), layout), c_out, hw_out).items():
                if lo not in new or c0 + c < new[lo][0]:
                    new[lo] = (c0 + c, [*p0, (tag, path)])
        state = new
    cost, paths = state["tm"]
    return Plan(cost, paths)
