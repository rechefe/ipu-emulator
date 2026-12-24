"""Shared core of the physical-AI whole-model mappings.

A mapping is a list of layers; each layer is priced by a kernel's own cycle
formula, read from ``kernels/<family>/<name>/test_*.py`` (or ``cycles.py`` /
``walk.py`` / ``tables.py``) and never re-derived here, with one explicit exception: the
"mirrored header formulas" below, for kernels whose test file does not expose a
formula function yet. ``test_mirrored_formulas.py`` runs each of those kernels
on the emulator and holds the mirror to the measured cycles. ``Model`` collects the rows, ``Conv`` and
``Model.conv`` route a convolution to its cheapest kernel, and ``Model.gemm`` /
``Model.attn`` / ``Model.attn_win`` price the matmul and attention layers.

Tags: ``[E]`` marks a layer costed by an estimate (no kernel formula behind
it), ``[M]`` a model value no source confirmed (from memory or assumed; in a model's
docstring, next to the value). Totals are kernel formulas at the model's shapes, not emulator runs.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from ipu_harness.cycles import cycle_formula
from ipu_harness.manifest import load_manifest
from ipu_harness.params import PlanError, check_params

REPO = Path(__file__).resolve().parents[3]
KERNELS = REPO / "kernels"
LANES = 128
CLOCK_HZ = 1e9
MIB = 2**20


def cdiv(a: int, b: int) -> int:
    """Ceiling division."""
    return -(-a // b)


def tiles_of(n: int) -> int:
    """128-lane rows that hold ``n`` elements."""
    return cdiv(n, LANES)


@cache
def load(rel: str):
    """Import ``kernels/<rel>`` (a path under ``kernels/``) by file location."""
    path = KERNELS / rel
    name = "pai_" + rel.replace("/", "_").removesuffix(".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def kernel_test(family: str, name: str, file: str | None = None):
    """The module ``kernels/<family>/<name>/test_<name>.py`` (or ``file``)."""
    return load(f"{family}/{name}/{file or 'test_' + name + '.py'}")


#: Kernels that state their formula in cycles.py (``[kernel] cycles``), which takes the
#: parameters by name: the order the mappings pass them in.
STATED = {
    ("elementwise", "channel_scale_rows"): ("rows", "features"),
    ("elementwise", "gated_residual_rows"): ("tokens", "features"),
    ("elementwise", "rope"): ("heads", "head_dim", "tokens"),
    ("pooling", "global_avgpool_tm"): ("pixels", "channels"),
}


def cycles_of(family: str, name: str):
    """A kernel's cycle formula: its test's ``expected_cycles``, or for a ``STATED``
    kernel the one its manifest names."""
    names = STATED.get((family, name))
    if names is None:
        return kernel_test(family, name).expected_cycles
    formula = cycle_formula(load_manifest(KERNELS / family / name))
    return lambda *values: formula(dict(zip(names, values, strict=True)))


@cache
def check_head_dim(family: str, name: str, head_dim: int) -> None:
    """Raise ValueError when the kernel does not take ``head_dim`` (its smallest call with
    it, every other parameter at its default or least): its formula would still answer."""
    manifest = load_manifest(KERNELS / family / name)
    least = {n: int(p.min or 1) for n, p in manifest.params.items() if p.default is None}
    try:
        check_params(manifest, {**least, "head_dim": head_dim})
    except PlanError as error:
        raise ValueError(f"{name} does not take head_dim {head_dim}: {error.reason}") from error


def gated_residual_cycles(tokens: int, features: int) -> int:
    """gated_residual_rows (one add / blend over ``tokens`` rows)."""
    return cycles_of("elementwise", "gated_residual_rows")(tokens, features)


# --- mirrored header formula --------------------------------------------------
# TODO: rope_tm's test checks its cycles inline and exposes no ``expected_cycles``.
# Load it like the others once the kernel pins one; until then
# ``test_mirrored_formulas.py`` runs the kernel and compares.


def rope_tm_cycles(tokens: int, features: int, head_dim: int) -> int:
    """rope_tm: 3 words a row + 4 on the shift path, 2 a row + 5 at head_dim 256."""
    check_head_dim("elementwise", "rope_tm", head_dim)
    if head_dim == 256:
        return 2 * cdiv(features, LANES) * tokens + 5
    return 3 * cdiv(features, LANES) * tokens + 4


def rmsnorm_cm_cycles(channels: int, tokens: int) -> int:
    """rmsnorm (channel-major, tokens in the lanes): the kernel's pinned formula."""
    return cycles_of("normalize", "rmsnorm")(channels, tokens)


def rope_cm_cycles(heads: int, head_dim: int, tiles: int) -> int:
    """rope (channel-major, tokens in the lanes), ``tiles`` 128-token tiles: the kernel's pinned formula."""
    return cycles_of("elementwise", "rope")(heads, head_dim, tiles * LANES)


# --- cost formulas read from the kernels' own tests -------------------------------


def embedding_cycles(tokens: int, dim: int) -> int:
    """gather_rows over ``tokens`` host-known rows, 15 a call, the last call as long as its rows."""
    return kernel_test("linear", "gather_rows").embedding_cost(tokens, dim)[1]


def maxpool_ct_cycles(channels: int, h_out: int, w_out: int) -> int:
    """maxpool2d_tm_ct, 2x2 stride 2."""
    shape = {"channels": channels, "h_in": 2 * h_out, "w_in": 2 * w_out, "k": 2}
    return cycles_of("pooling", "maxpool2d_tm_ct")(shape)


def selective_scan_cycles(tokens: int, channels: int, d_state: int = 16, **carry: bool) -> int:
    """selective_scan_tm; ``carry``: carry_in / carry_out."""
    return cycles_of("elementwise", "selective_scan_tm")(tokens, channels, d_state, **carry)


def pool_cycles(channels: int, h: int, w: int) -> int:
    """maxpool2d_tm (3x3 stride 2)."""
    return cycles_of("pooling", "maxpool2d_tm")({"channels": channels, "h_in": h, "w_in": w})


def resize_cycles(channels: int, n_in: int, n_out: int, align: int = 0) -> int:
    """resize_bilinear_tm on a square map."""
    mod = kernel_test("sampling", "resize_bilinear_tm")
    return mod.expected_cycles(mod.shape(channels, n_in, n_out, align))


def convert_cycles(channels: int, h: int, w: int, to_cm: bool, pad: int = 1) -> int:
    """cm_tm_convert_bf: one pixel a row <-> pixels in lanes (the fixed walk)."""
    walk = load("convolutions/cm_tm_convert_bf/walk.py").walk
    geo = {"channels": channels, "h": h, "w": w, "pad": pad, "stride": 1, "to_cm": to_cm}
    return walk(geo)["cycles"]


def gn_cycles(channels: int, rows: int, groups: int) -> int:
    """groupnorm_mish_tm, no FiLM, 1, 2 or 4 channel tiles: ``48 + 4 rows tiles + 7 groups + tile extra``."""
    return load("normalize/groupnorm_mish_tm/test_cosmos.py").formula(channels, rows, groups)


#: groupnorm_mish_tm, 8 groups, at the UNet shapes the kernel does not pin: (channels, T, film) ->
#: emulator cycles. TODO: pin them in ``test_act_and_cycles.DP3_CYCLES`` and delete this table.
UNPINNED_UNET_GN = {
    (1024, 4, 0): 269, (1024, 4, 1): 344, (512, 8, 0): 249, (512, 8, 1): 320,
}  # fmt: skip


def unet_gn_cycles(channels: int, t: int, film: bool) -> tuple[int, str]:
    """(cycles, tag) of a UNet GroupNorm(8) + Mish: the kernel's pinned cycles where it pins them.

    The pins are ``DP3_CYCLES`` of groupnorm_mish_tm's tests (512 x 16 with FiLM, 1024 x 8 and
    2048 x 4 both ways) and the plain 512 x 16 from the one-to-four tile formula; the rest is
    ``UNPINNED_UNET_GN``, tagged ``[E]`` (an emulator run no kernel test pins).
    """
    pins = load("normalize/groupnorm_mish_tm/test_act_and_cycles.py").DP3_CYCLES
    flag = str(film).lower()
    named = {
        (512, 16): "default",
        (1024, 8): f"dp3_t8[film={flag}]",
        (2048, 4): f"dp3[channels=2048,film={flag}]",
    }
    if (channels, t) == (512, 16) and not film:
        return gn_cycles(512, 16, 8), ""
    if (channels, t) in named:
        return pins[named[channels, t]], ""
    return UNPINNED_UNET_GN[channels, t, int(film)], " [E]"


# --- rows and the model accumulator ------------------------------------------


@dataclass
class Row:
    """One layer: ``calls`` calls of ``cycles`` each, ``macs`` MACs a call."""

    stage: str
    name: str
    kernel: str
    calls: int
    cycles: int
    macs: int
    tag: str = ""

    @property
    def total(self) -> int:
        return self.calls * self.cycles


@dataclass
class Model:
    """The rows of one mapped model, grouped in named stages."""

    title: str = ""
    rows: list[Row] = field(default_factory=list)
    stages: list[str] = field(default_factory=list)
    current: str = ""

    def at(self, stage: str) -> Model:
        """Make ``stage`` the stage later rows go to."""
        self.current = stage
        if stage not in self.stages:
            self.stages.append(stage)
        return self

    def add(  # noqa: PLR0913 -- one argument per column of a row
        self, name: str, kernel: str, calls: int, cycles: int, macs: int = 0, tag: str = ""
    ) -> int:
        """Append a row; returns the cycles of one call."""
        self.rows.append(Row(self.current, name, kernel, calls, int(cycles), int(macs), tag))
        return int(cycles)

    def extend(self, other: Model) -> None:
        """Append another model's rows (a scratch model built to compare routes)."""
        for row in other.rows:
            self.at(row.stage)
            self.rows.append(row)

    def stage_totals(self, stage: str) -> tuple[int, int]:
        """(cycles, MACs) of a stage."""
        rows = [r for r in self.rows if r.stage == stage]
        return sum(r.total for r in rows), sum(r.calls * r.macs for r in rows)

    def totals(self) -> tuple[int, int]:
        """(cycles, MACs) of the model."""
        return sum(r.total for r in self.rows), sum(r.calls * r.macs for r in self.rows)

    def cycles(self) -> int:
        return self.totals()[0]

    def utilization(self) -> float:
        """MACs / (128 x cycles): the share of the 128-lane MAC floor reached."""
        cyc, macs = self.totals()
        return macs / LANES / cyc

    # --- generic layers ------------------------------------------------------

    def gated_residual(self, name: str, calls: int, tokens: int, features: int) -> int:
        return self.add(name, "gated_residual_rows", calls, gated_residual_cycles(tokens, features))

    def ln(self, name: str, calls: int, tokens: int, features: int) -> int:
        cyc = cycles_of("normalize", "layernorm_rows")(tokens, features)
        return self.add(name, "layernorm_rows", calls, cyc)

    def rms(
        self, name: str, calls: int, tokens: int, features: int, weight: bool = True, **kw
    ) -> int:
        """rmsnorm_rows; ``weight`` False when the weight is folded into the next GEMM,
        ``kw`` = modulate (adaRMS)."""
        cyc = cycles_of("normalize", "rmsnorm_rows")(tokens, features, weight, **kw)
        return self.add(name, "rmsnorm_rows", calls, cyc)

    def softmax_groups(self, name: str, calls: int, rows: int, lanes: int, group: int) -> int:
        cyc = cycles_of("softmax", "softmax_groups_tm")(rows, lanes, group)
        return self.add(name, "softmax_groups_tm", calls, cyc)

    def gemm(
        self,
        name: str,
        shape: tuple[int, int, int],
        calls: int = 1,
        macs: int | None = None,
        **kw,
    ) -> int:
        """gemm_tm over (tokens, in, out); more than 4096 tokens split into calls.

        ``macs``: the MACs a call when ``shape`` is padded (default: the whole shape).
        ``kw``: has_bias, has_residual, act_out, cm_out, ... (gemm_tm's params).
        """
        tokens, inp, out = shape
        parts = [4096] * (tokens // 4096) + ([tokens % 4096] if tokens % 4096 else [])
        gemm = kernel_test("linear", "gemm_tm")
        cyc = sum(
            gemm.expected_cycles(gemm._params(tokens=t, in_features=inp, out_features=out, **kw))
            for t in parts
        )
        kernel = "gemm_tm cm_out" if kw.get("cm_out") else "gemm_tm"
        return self.add(name, kernel, calls, cyc, tokens * inp * out if macs is None else macs)

    def groupnorm(
        self, name: str, channels: int, rows: int, calls: int = 1, groups: int = 32
    ) -> int:
        """groupnorm_mish_tm over the whole tensor, ``groups`` groups (+ swish)."""
        return self.add(name, "groupnorm_mish_tm", calls, gn_cycles(channels, rows, groups))

    def deform(self, name: str, calls: int, queries: int, **shape) -> int:
        """deform_attn_tm: ``shape`` = levels, points, ref_groups, h0, w0, ... (tables.cycles)."""
        tables = load("sampling/deform_attn_tm/tables.py")
        unused = {f"{ax}{i}": v for i in range(3) for ax, v in (("h", 1), ("w", 16))}
        params = unused | shape | {"queries": queries}
        return self.add(name, "deform_attn_tm", calls, tables.cycles(params))

    def convt(self, name: str, cin: int, cout: int, size: tuple[int, int, int]) -> int:
        """conv_transpose2d_tm, k = stride; ``size`` = (h_in, w_in, k); act none."""
        h, w, k = size
        mod = kernel_test("convolutions", "conv_transpose2d_tm")
        return self.add(
            name,
            "conv_transpose2d_tm",
            1,
            mod.expected_cycles(cin, cout, h, w, k),
            cin * cout * h * w * k * k,
        )

    def repack(self, name: str, px: int, channels: int, calls: int = 1) -> int:
        """[E] concat / chunk lane repack at 0.2 cycles an element (cm_tm_convert_bf rate)."""
        cyc = int(0.2 * px * channels) + 8
        return self.add(name, "[E] lane repack (cm_tm_convert_bf rate)", calls, cyc, 0, " [E]")

    def upsample2(self, name: str, h_out: int, channels: int) -> int:
        """[E] nearest x2 upsample, a row copy: 2 cycles an output pixel tile."""
        cyc = 2 * h_out * h_out * cdiv(channels, LANES)
        return self.add(name, "[E] nearest x2 (row copy)", 1, cyc, 0, " [E]")

    # --- attention -----------------------------------------------------------

    def attn(self, name: str, att: Att, calls: int = 1) -> None:
        """Scores, softmax, P.V (+ the key-chunk merge) as three or four rows."""
        parts = attention_parts(att)
        macs = att.heads * att.lq * att.lk
        d, dv = att.d_real or att.d, att.d_real or att.dv or att.d
        self.add(f"scores {name}", parts["scores_kernel"], calls, parts["scores"], macs * d)
        self.add(f"softmax {name}", "attn_softmax_tm", calls, parts["softmax"])
        if parts["merge"]:
            self.add(f"merge {name}", "attn_merge_tm", calls, parts["merge"])
        self.add(f"P.V {name}", parts["v_kernel"], calls, parts["v"], macs * dv)

    def attn_win(self, name: str, win: Win, calls: int = 1) -> None:
        """Windowed attention (windows as pseudo-heads): K and V token-major, scores, softmax, P.V."""
        parts = window_parts(win)
        macs = win.heads * win.d * win.windows * win.n * (win.n // win.q_stride**2)
        self.add(f"K,V gemm {name}", "gemm_tm", calls, parts["kv"])
        self.add(f"scores {name}", "attn_scores_win", calls, parts["scores"], macs)
        self.add(f"softmax {name}", "attn_softmax_tm", calls, parts["softmax"])
        self.add(f"P.V {name}", "attn_v_win", calls, parts["v"], macs)

    # --- convolution -----------------------------------------------------------

    def conv(self, name: str, conv: Conv, calls: int = 1) -> int:
        """A convolution on the cheapest kernel route (see ``route``)."""
        cycles, kernel = route(conv)
        return self.add(name, kernel, calls, cycles, conv.macs)


# --- attention pricing --------------------------------------------------------


@dataclass(frozen=True)
class Att:
    """One attention: ``heads`` x head dim ``d``, ``lq`` queries over ``lk`` keys.

    ``dv`` is the value head dim when it differs from ``d`` (the V fold),
    ``kv_heads`` the key / value head count of a grouped-query attention (default ``heads``),
    ``d_real`` the model's head dim when ``d`` pads it to one the kernels take (MACs only).
    """

    heads: int
    d: int
    lq: int
    lk: int
    masked: bool = False
    dv: int | None = None
    kv_heads: int | None = None
    d_real: int | None = None


def _blocks(n: int, size: int) -> list[int]:
    return [size] * (n // size) + ([n % size] if n % size else [])


def attention_parts(att: Att) -> dict:
    """Cycles of scores / softmax / P.V / merge; lq <= 2048 and lk <= 8192 a call."""
    sc = cycles_of("attention", "attn_scores_hd")
    sm = cycles_of("attention", "attn_softmax_tm")
    pv = cycles_of("attention", "attn_v_hd")
    h, d, dv, kv = att.heads, att.d, att.dv or att.d, att.kv_heads or att.heads
    check_head_dim("attention", "attn_scores_hd", d)
    check_head_dim("attention", "attn_v_hd", dv)
    qb, kb = _blocks(att.lq, 2048), _blocks(att.lk, 8192)
    scores = sum(sc(h, kv, d, q, k, att.masked) for q in qb for k in kb)
    soft = sum(sm(h, q, att.lk) if att.lk <= 8192 else sum(sm(h, q, k) for k in kb) for q in qb)
    v = sum(pv(h, kv, dv, q, k) for q in qb for k in kb)
    merge = 0
    if len(kb) > 1:
        merge_cycles = cycles_of("attention", "attn_merge_tm")
        merge = merge_cycles(
            {"chunks": len(kb), "heads": h, "head_dim": dv, "lq": att.lq, "exp2_scale": 0.09}
        )
    parts = {"scores": scores, "softmax": soft, "v": v, "merge": merge}
    parts |= {"scores_kernel": "attn_scores_hd", "v_kernel": "attn_v_hd"}
    if d == 64 and dv == 64 and att.lq <= 2048 and att.lk <= 8192:
        tm_scores = cycles_of("attention", "attn_scores_tm")(h, kv, att.lq, att.lk, att.masked)
        tm_v = cycles_of("attention", "attn_v_tm")(h, kv, att.lq, att.lk)
        if tm_scores + soft + tm_v < scores + soft + v:
            parts |= {"scores": tm_scores, "v": tm_v}
            parts |= {"scores_kernel": "attn_scores_tm", "v_kernel": "attn_v_tm"}
    return parts


@dataclass(frozen=True)
class Win:
    """Windowed attention: ``windows`` windows of ``n`` tokens, ``q_stride`` pooled queries."""

    heads: int
    d: int
    n: int
    windows: int
    q_stride: int = 1
    dim_in: int | None = None


def window_parts(win: Win) -> dict:
    """K and V token-major (gemm_tm), then calls of up to 4096 // n windows."""
    gemm = kernel_test("linear", "gemm_tm")
    scores = cycles_of("attention", "attn_scores_win")
    v = cycles_of("attention", "attn_v_win")
    soft = cycles_of("attention", "attn_softmax_tm")
    dim, nq = win.heads * win.d, win.n // win.q_stride**2
    parts = {"kv": 0, "scores": 0, "softmax": 0, "v": 0}
    left = win.windows
    while left > 0:
        c = min(4096 // win.n, left)
        shape = dict(
            tokens=c * win.n, in_features=win.dim_in or dim, out_features=dim, has_bias=True
        )
        parts["kv"] += 2 * gemm.expected_cycles(gemm._params(**shape))
        parts["scores"] += scores(win.heads, win.d, win.n, c, win.q_stride)
        parts["softmax"] += soft(win.heads, c * nq, win.n)
        parts["v"] += v(win.heads, win.d, win.n, c, win.q_stride)
        left -= c
    return parts


# --- convolution router --------------------------------------------------------


def taps(n: int, k: int, stride: int, pad: int) -> int:
    """Real (unclipped by padding) taps along one axis."""
    out = (n + 2 * pad - k) // stride + 1
    return sum(min(k, n - (i * stride - pad)) - max(0, -(i * stride - pad)) for i in range(out))


@dataclass(frozen=True)
class Conv:
    """A square-kernel convolution; ``pad`` defaults to k // 2.

    ``res`` chains the residual accumulate; ``act``: 0 none, 1 relu, 2 silu.
    ``cm`` allows the channel-major routes (a layout convert in and out).
    """

    cin: int
    cout: int
    h: int
    w: int
    k: int = 3
    stride: int = 1
    pad: int | None = None
    act: int = 0
    res: int = 0
    cm: bool = True

    @property
    def p(self) -> int:
        return self.k // 2 if self.pad is None else self.pad

    @property
    def out(self) -> tuple[int, int]:
        p, k, s = self.p, self.k, self.stride
        return (self.h + 2 * p - k) // s + 1, (self.w + 2 * p - k) // s + 1

    @property
    def macs(self) -> int:
        taps_h, taps_w = (taps(n, self.k, self.stride, self.p) for n in (self.h, self.w))
        return self.cin * self.cout * taps_h * taps_w

    def tm(self) -> dict:
        """The token-major kernels' parameter dict."""
        return dict(
            cin=self.cin, cout=self.cout, h_in=self.h, w_in=self.w, kh=self.k, kw=self.k,
            sh=self.stride, sw=self.stride, ph=self.p, pw=self.p, act=self.act,
            residual=self.res,
        )  # fmt: skip


def _try(func, arg) -> int | None:
    """``func(arg)`` or None when the kernel refuses the shape."""
    try:
        return func(arg)
    except AssertionError:
        # The kernels' cost formulas refuse a shape they do not take with an assert (the only
        # exception the router meets over every model); any other error is a bug and propagates.
        return None


def _tm_candidates(c: Conv) -> list[tuple[int, str]]:
    """The token-major kernels that take ``c``."""
    p, acts = c.tm(), (0, 1, 2)
    out: list[tuple[int | None, str]] = []
    conv = cycles_of
    if c.cin <= 16 and c.cout <= 64 and c.act in acts:
        keys = ("cin", "cout", "kh", "kw", "sh", "sw", "ph", "pw", "act", "h_in", "w_in")
        q = {x: p[x] for x in keys}
        out.append((_try(conv("convolutions", "conv2d_tm_c3"), q), "conv2d_tm_c3"))
    if c.cin <= 64 and c.cout <= 64 and (c.k, c.stride, c.p) == (3, 1, 1) and min(c.h, c.w) >= 2:
        out.append((_try(conv("convolutions", "conv2d_tm_c64b"), p), "conv2d_tm_c64b"))
    if c.cin <= 64 and c.cout <= 128 and c.p < c.k:
        out.append((_try(conv("convolutions", "conv2d_tm_c64"), p), "conv2d_tm_c64"))
    if c.k == 1 and c.p == 0 and 64 < c.cin and c.cout <= 64 and not c.res:
        q = dict(cin=c.cin, cout=c.cout, h_in=c.h, w_in=c.w, sh=c.stride, sw=c.stride, act=c.act)
        out.append((_try(conv("convolutions", "conv1x1_tm_c64"), q), "conv1x1_tm_c64"))
    out.append(_conv2d_tm_candidate(c, p))
    if c.cin >= 128:
        agg = kernel_test("convolutions", "conv2d_tm_agg")
        q = agg.shape(c.cin, c.cout, c.h, c.w, k=c.k, sh=c.stride, sw=c.stride, ph=c.p, pw=c.p)
        q |= {"act": c.act, "residual": bool(c.res)}
        out.append((_try(agg.expected_cycles, q), "conv2d_tm_agg"))
    return [(cyc, name) for cyc, name in out if cyc is not None]


def _conv2d_tm_candidate(c: Conv, p: dict) -> tuple[int | None, str]:
    cyc = cycles_of("convolutions", "conv2d_tm")
    if c.cin <= 128 or c.cin % 128 == 0 or c.k == 1:
        return _try(cyc, p), "conv2d_tm"
    return _try(cyc, dict(p, cin=cdiv(c.cin, 128) * 128)), "conv2d_tm (cin padded)"


def _cm_s1(c: Conv) -> int:
    ho, wo = c.out
    kernel = cycles_of("convolutions", "conv2d_cm_s1")
    body = kernel(dict(cin=c.cin, cout=c.cout, h=c.h, w=c.w, act=1 if c.act == 2 else 0))
    return convert_cycles(c.cin, c.h, c.w, True) + body + convert_cycles(c.cout, ho, wo, False)


def _cm_s2(c: Conv) -> int:
    ho, wo = c.out
    kernel = cycles_of("convolutions", "conv2d_cm_s2")
    body = kernel(dict(cin=c.cin, cout=c.cout, ho=ho, wo=wo, act=1 if c.act == 2 else 0))
    split = load("convolutions/cm_phase_split/walk.py").walk(
        {"channels": c.cin, "h": c.h, "w": c.w}
    )
    return (
        convert_cycles(c.cin, c.h, c.w, True) + split + body + convert_cycles(c.cout, ho, wo, False)
    )


def _cm_pointwise(c: Conv) -> int:
    kernel = cycles_of("convolutions", "pwconv2d_cm")
    act = {0: 0, 1: 2, 2: 1}[c.act]
    body = kernel(dict(cin=c.cin, cout=c.cout, h=c.h, w=c.w, pad=1, act=act, res=False))
    return convert_cycles(c.cin, c.h, c.w, True) + body + convert_cycles(c.cout, c.h, c.w, False)


def _cm_candidates(c: Conv) -> list[tuple[int, str]]:
    """The channel-major routes (convert in, kernel, convert out) that take ``c``."""
    if not c.cm or c.res or c.p != c.k // 2 or c.cin * c.cout > 300000:
        return []
    wo = c.out[1]
    routes = []
    if c.k == 3 and c.stride == 1 and c.w <= 126 and c.act != 1:
        routes.append((_cm_s1, "cm: convert + conv2d_cm_s1 + convert"))
    if c.k == 3 and c.stride == 2 and wo <= 382 and c.act != 1:
        routes.append((_cm_s2, "cm: convert + phase_split + conv2d_cm_s2 + convert"))
    if c.k == 1 and c.stride == 1 and c.w <= 126:
        routes.append((_cm_pointwise, "cm: convert + pwconv2d_cm + convert"))
    found = [(_try(func, c), name) for func, name in routes]
    return [(cyc, name) for cyc, name in found if cyc is not None]


@cache
def route(c: Conv) -> tuple[int, str]:
    """(cycles, kernel) of the cheapest route for ``c``: the tm family, conv2d_tm_agg, cm routes."""
    candidates = _tm_candidates(c) + _cm_candidates(c)
    return min(candidates)


# --- report ----------------------------------------------------------------------


def stage_lines(model: Model) -> list[str]:
    """One line a stage: cycles, share of the model, utilization."""
    cyc, _ = model.totals()
    lines = []
    for stage in model.stages:
        s_cyc, s_macs = model.stage_totals(stage)
        util = f", {100 * s_macs / LANES / s_cyc:.0f}% SOL" if s_macs else ""
        lines.append(f"{stage} {s_cyc / 1e6:.1f} M ({100 * s_cyc / cyc:.0f}%{util})")
    return lines


def summary(model: Model) -> str:
    """The totals line: cycles, SOL cycles, utilization, per-stage shares."""
    cyc, macs = model.totals()
    sol = macs / LANES
    head = (
        f"{cyc:,} cycles = {cyc / 1e6:,.1f} M, {CLOCK_HZ / cyc:.2f} runs/s at 1 GHz, "
        f"SOL {sol:,.0f} cycles, utilization {100 * sol / cyc:.1f}% ({macs / 1e9:.2f} GMAC)"
    )
    return head + "\n" + "; ".join(stage_lines(model))


def markdown(model: Model) -> str:
    """The per-layer table (calls x cycles a call, utilization = MACs / 128 / cycles)."""
    lines = [
        "| Stage | Layer | Kernel | Calls | Cyc/call | Total | Util |",
        "|---|---|---|--:|--:|--:|--:|",
    ]
    for r in model.rows:
        util = f"{100 * r.macs / LANES / r.cycles:.0f}%" if r.macs and r.cycles else "-"
        lines.append(
            f"| {r.stage[:24]} | {r.name}{r.tag} | {r.kernel} | {r.calls} | {r.cycles:,} "
            f"| {r.total:,} | {util} |"
        )
    return "\n".join(lines)
