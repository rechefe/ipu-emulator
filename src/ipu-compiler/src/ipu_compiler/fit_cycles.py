"""Fit each routed kernel's cycles on emulator runs: ``python -m ipu_compiler.fit_cycles``.

For every op the compiler queries (:func:`routed_ops`: what each pattern
declares it emits), a *sweep* of queries in the patterns' vocabulary
(:data:`SWEEPS`). Each kernel of the op runs the points it accepts (the
registry decides, as it does for the planner), and its cycles, as the runner
counts them, are fitted as a sum of a few *terms*: products of up to
:data:`MAX_DEGREE` parameters (each as itself or its tile count over 128
lanes, a flag as 0 or 1, a categorical as 1 for one of its choices), their
coefficients keeping the largest relative error small (minimax, Lawson's
iteration). The terms are chosen per kernel, greedily; the data file records
the error, in the fitted points and leaving each one out, and what
:mod:`ipu_compiler.cost` needs of the points (:func:`summary`): their count,
the ranges and the flag values. It keeps the points themselves, each query with
the parameters the kernel resolved it to and its cycles, only for a fitted
kernel; ``--measurements PATH`` writes every run kernel's to a file of its own.

``--kernels``/``--ops`` refit part of the file, the other records as they are;
``--dry`` lists which kernel accepts how many points of its op's sweep, and
runs nothing; ``--stored [PATH]`` refits the models from the points the data
file (or a ``--measurements`` file) records into ``--out``, and runs nothing
(after a change to the fitting, not to the sweeps).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing
import os
import random
import sys
import time
from collections.abc import Callable, Container, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ipu_compiler import relayout
from ipu_compiler.cost import (
    DATA_FILE,
    FORMAT,
    POINTS_PER_TERM,
    evaluate,
    quantity,
    stated_count,
)
from ipu_compiler.patterns import emitted

__all__ = [
    "SWEEPS",
    "Fit",
    "Sweep",
    "fit",
    "main",
    "dumps",
    "point_work",
    "routed_ops",
    "summary",
    "sweep_jobs",
    "sweep_points",
]

#: Terms a model has at most, and the factors in a term.
MAX_TERMS = 10
MAX_DEGREE = 4  # a convolution's work is cin * cout * pixels * taps
#: The greedy search stops adding terms below this maximum relative error.
GOOD_ENOUGH = 0.01
#: Rounds of the minimax iteration.
LAWSON_ROUNDS = 25

Term = tuple[tuple[str, str], ...]

#: A model's fields in the data file.
_MODEL = ("op", "format", "terms", "coefficients", "max_rel_error", "loo_max_rel_error")


@dataclass(frozen=True)
class Sweep:
    """The queries one op is fitted on.

    Attributes:
        sizes: Numeric parameters that scale a kernel's cycles, with the
            values swept (each enters a model as itself or its tile count).
        flags: Parameters that switch work on (a bias, a residual), with the
            values swept (each enters a model as 0 or 1).
        fixed: Parameters held at one value.
        derive: Parameters that follow from the swept ones (``pad`` from
            ``k``), queried but not fitted; or a swept one held where another
            leaves it no choice (points it makes equal are one).
        model: The names a model's terms may read, besides the flags: sizes
            or :data:`ipu_compiler.cost.QUANTITIES` (the swept sizes by default).
        count: Points kept of the cartesian product, chosen by a fixed seed;
            then a point for each swept value no kept point has, so a
            model's fitted range (:func:`ipu_compiler.cost.fitted_range`)
            is the swept one.
        choices: Categorical parameters (an activation's kind), with the
            values swept (each but the first enters a model as its own 0/1).
        work: A point's work, near its cycles times 128 (the product of
            its sizes by default; a convolution's multiply-adds).
        cap: The most work a point is run at (the emulator takes about a
            second per 3500 cycles): a value only bigger points reach is run
            at its cheapest point.
        storage: Storage choices some kernels take (a 64-channel kernel's
            pixel packing): each kernel that declares one runs every point at
            each of its values, and the model reads it as a choice.
    """

    sizes: Mapping[str, Sequence[int]]
    flags: Mapping[str, Sequence[object]] = field(default_factory=dict)
    fixed: Mapping[str, object] = field(default_factory=dict)
    derive: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    model: Sequence[str] = ()
    count: int = 40
    choices: Mapping[str, Sequence[int]] = field(default_factory=dict)
    cap: float = math.inf
    work: Callable[[Mapping[str, Any]], float] | None = None
    storage: Sequence[str] = ()


def _pad(point: dict[str, Any]) -> dict[str, Any]:
    return {"pad": point["k"] // 2}


def _conv_pad(point: dict[str, Any]) -> dict[str, Any]:
    return {"ph": point["kh"] // 2, "pw": point["kh"] // 2, "kw": point["kh"],
            "w_in": point["h_in"], "sw": point["sh"]}  # fmt: skip


def _kv_heads(point: dict[str, Any]) -> dict[str, Any]:
    return {"kv_heads": point["heads"]}


def _bare_columns(point: dict[str, Any]) -> dict[str, Any]:
    """``cm_out`` is the bare Linear's: no residual, no activation."""
    return {"has_residual": False, "act_out": 0} if point["cm_out"] else {}


def _rope_width(point: dict[str, Any]) -> dict[str, Any]:
    return {"features": point["width"]}


def _nest(point: dict[str, Any]) -> dict[str, Any]:
    """The steps of a patch unfold (blocks ``[n2, n0, n3, n1]`` read as ``[n0,
    n1, n2, n3]``), and at ``n1`` = 2 of a fold (``[n1, n3, n0, n2]``)."""
    rows, n0, n1, n2, n3 = (point[k] for k in ("rows", "n0", "n1", "n2", "n3"))
    total = {"source": point["start"] + rows * n0 * n1 * n2 * n3}
    if n1 == 2:
        return total | {
            "s2": rows,
            "s0": n2 * rows,
            "s3": n0 * n2 * rows,
            "s1": n3 * n0 * n2 * rows,
        }
    return total | {"s1": rows, "s3": n1 * rows, "s0": n3 * n1 * rows, "s2": n0 * n3 * n1 * rows}


def _slots(point: dict[str, Any]) -> dict[str, Any]:
    return {"slots": 128 // point["width"]}


def _joined(point: dict[str, Any]) -> dict[str, Any]:
    """A slice from ``start`` to the end, joined to ``c_b`` features if any."""
    start = point["start"] if point["start"] < point["c_a"] else 0
    return {"start": start, "take": point["c_a"] - start, "join": point["c_b"] > 0}


def _square_up(point: dict[str, Any]) -> dict[str, Any]:
    """A square map resized to one at least as large."""
    out = max(point["h_out"], point["h_in"])
    return {"w_in": point["h_in"], "h_out": out, "w_out": out}


def _pool_w(point: dict[str, Any]) -> dict[str, Any]:
    return {"w_in": point["h_in"]}


def _conv_macs(point: Mapping[str, Any]) -> float:
    taps = point["kh"] * point["kw"]
    return float(point["cin"] * point["cout"] * quantity("out_pixels", point) * taps)


def _dw_macs(point: Mapping[str, Any]) -> float:
    taps = point["kh"] * point["kw"]
    return float(point["channels"] * quantity("out_pixels", point) * taps)


def _cm_macs(point: Mapping[str, Any]) -> float:
    """A channel-major dense convolution's multiply-adds, over its padded plane."""
    taps = 1 if "res" in point else 9  # pwconv2d_cm's queries carry ``res``
    return float(point["cin"] * point["cout"] * quantity("plane", point) * taps)


def _cm_dw_macs(point: Mapping[str, Any]) -> float:
    return float(point["channels"] * quantity("plane", point) * point["k"] ** 2)


def _conv1d_macs(point: Mapping[str, Any]) -> float:
    return float(point["cin"] * point["cout"] * quantity("t_out", point) * point["k"])


def _convt1d_macs(point: Mapping[str, Any]) -> float:
    return float(point["cin"] * point["cout"] * quantity("t_out_transposed", point) * point["k"])


#: Each routed op's sweep: its sizes reach the largest the zoo graphs, DP3 and
#: the test blocks query (a model predicts only inside them), every
#: activation is one choice, and ``cap`` keeps each point to minutes.
SWEEPS: dict[str, Sweep] = {
    "attn_scores_hd": Sweep(
        {"heads": (1, 4, 16), "head_dim": (16, 36, 60, 64, 128), "lq": (4, 16, 64, 256),
         "lk": (9, 48, 130, 256), "batch": (1, 2, 4)},
        {"masked": (False, True)}, {}, _kv_heads, ("all_heads", "head_dim", "lq", "lk"), count=72,
        cap=5e7),
    "attn_softmax_tm": Sweep(
        {"heads": (1, 4, 16), "lq": (4, 16, 64, 256), "lk": (9, 48, 130, 256)}, {},
        {"exp2_scale": float(np.float32(0.18))}, count=30),
    "attn_v_hd": Sweep(
        {"heads": (1, 4, 16), "head_dim": (16, 36, 60, 64, 128), "lq": (4, 16, 64, 256),
         "lk": (9, 48, 130, 256), "batch": (1, 2, 4)},
        {}, {}, _kv_heads, ("all_heads", "head_dim", "lq", "lk"), count=60, cap=5e7),
    "linear_tm": Sweep(
        {"tokens": (1, 16, 64, 256, 1024), "in_features": (16, 32, 64, 128, 192, 384, 768),
         "out_features": (10, 32, 64, 128, 192, 384, 1000), "batch": (1, 4)},
        {"has_bias": (False, True), "has_residual": (False, True), "cm_out": (False, True)},
        {}, _bare_columns, ("rows", "gemm_tm_cycles", "out_features"), count=220, choices={"act_out": tuple(range(8))}, cap=6e7),
    "rmsnorm_rows": Sweep(
        {"tokens": (1, 4, 16, 64), "features": (64, 128, 256, 384)}, {"weight": (False, True)},
        {"eps": float(np.float32(1e-6))}),
    "rope_tm": Sweep(
        {"tokens": (4, 16, 64), "width": (64, 128, 256), "head_dim": (32, 64)}, {}, {}, _rope_width,
        count=18),
    "rope": Sweep({"heads": (1, 2, 4, 8), "head_dim": (32, 64, 128), "tokens": (4, 16, 64, 128)}),
    "conv2d": Sweep(
        {"cin": (3, 16, 64, 128, 256, 512), "cout": (16, 64, 128, 256, 640),
         "h_in": (7, 8, 14, 16, 28, 56, 128), "kh": (1, 3, 7), "sh": (1, 2)},
        {"residual": (False, True)}, {}, _conv_pad, ("cin", "cout", "out_pixels", "taps", "sh"),
        count=120, choices={"act": (0, 1, 2)}, cap=5e7, work=_conv_macs,
        storage=("x_p64", "y_p64")),
    "dwconv2d": Sweep(
        {"channels": (16, 32, 64, 256, 512), "h_in": (8, 16, 32, 64, 128), "kh": (3, 5), "sh": (1, 2)},
        {}, {}, _conv_pad, ("channels", "out_pixels", "taps", "sh"), count=48,
        choices={"act": (0, 1, 2)}, cap=5e7, work=_dw_macs, storage=("x_p64", "y_p64")),
    "pwconv2d_cm": Sweep(
        {"cin": (3, 16, 64, 256, 512), "cout": (4, 16, 64, 256, 640), "h": (4, 16, 48, 128),
         "w": (4, 16, 48, 128), "pad": (1, 2)},
        {"res": (False, True)}, {}, None, ("cin", "cout", "plane"), count=48,
        choices={"act": (0, 1, 2)}, cap=2e7, work=_cm_macs),
    "dwconv2d_cm": Sweep(
        {"channels": (4, 16, 64, 256), "h": (4, 16, 48, 128), "w": (4, 16, 48, 128, 150),
         "k": (3, 5), "pad": (1, 2)},
        {}, {}, None, ("channels", "plane", "k"), count=56, choices={"act": (0, 1, 2)},
        cap=2e7, work=_cm_dw_macs),
    "conv2d_cm_s1": Sweep(
        {"cin": (1, 8, 30, 64, 320), "cout": (1, 4, 16, 80, 160), "h": (2, 8, 32),
         "w": (4, 13, 40, 126)},
        {}, {"pad": 1}, None, ("cin", "cout", "plane"), count=36, choices={"act": (0, 1)}, cap=2e7,
        work=_cm_macs),
    "conv2d_cm_cps": Sweep(
        {"cin": (1, 8, 30, 64, 256), "cout": (1, 4, 16, 64, 256), "h": (2, 8, 32, 56),
         "w": (4, 13, 40, 126)},
        {}, {"pad": 1}, None, ("cin", "cout", "plane"), count=36, choices={"act": (0, 1)}, cap=2e7,
        work=_cm_macs),
    "conv2d_cm_s2": Sweep(
        {"cin": (1, 3, 8, 30, 64), "cout": (1, 4, 16, 64), "ho": (2, 8, 32, 128),
         "wo": (4, 12, 40, 128)},
        {}, {}, None, ("cin", "cout", "plane"), count=36, choices={"act": (0, 1)}, cap=2e7,
        work=_cm_macs),
    "maxpool2d_tm_ct": Sweep(
        {"channels": (16, 64, 128), "h_in": (8, 32, 112), "k": (2, 3)}, {}, {}, _pool_w,
        ("channels", "pixels_in", "k", "h_in"), count=18),
    "global_avgpool": Sweep({"pixels": (16, 49, 256), "channels": (16, 128, 640)}),
    "gated_residual_rows": Sweep(
        {"tokens": (4, 64, 512, 2048), "features": (4, 64, 512, 2048)}, {"act": (0, 1)}),
    "channel_scale_rows": Sweep(
        {"rows": (1, 49, 196, 1024, 4096, 12544), "features": (16, 96, 240, 672, 1152)},
        {"gate": (0, 1)}, cap=5e5),
    "swiglu_gate": Sweep(
        {"channels": (1, 8, 64, 256, 704, 4096), "tokens": (1, 8, 64, 256, 704, 4096)}, {}, {}, None,
        ("swiglu_gate_cycles",), choices={"gate": (0, 1, 3, 4, 5, 11, 13, 14)}, cap=2e6),
    "affine_act_rows": Sweep(
        {"batch": (1, 2, 8), "tokens": (1, 16, 64, 256, 1024, 4096), "features": (1, 14, 128, 256, 768, 4096)},
        {"shift": (False, True)}, {}, None, ("rows", "batch", "features"), count=60, cap=2e6,
        choices={"act": (0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 13, 14)}),
    "regroup_rows": Sweep(
        {"count": (1, 4, 48, 200, 1024, 8192), "width": (1, 7, 16, 32, 64)}, {"join": (False, True)},
        {}, _slots, ("regroup_rows_cycles",)),
    "splice_lanes": Sweep(
        {"rows": (1, 16, 256, 2048), "c_a": (1, 48, 116, 300, 1024), "c_b": (0, 1, 48, 300, 1024),
         "start": (0, 24, 200)},
        {}, {}, _joined, ("splice_lanes_cycles",), count=48),
    "maxpool_points": Sweep(
        {"channels": (14, 64, 128, 256, 1024), "frames": (1, 2, 4), "points": (1, 12, 128, 512, 2048)},
        cap=4e7),
    "resize_bilinear": Sweep(
        {"channels": (1, 16, 64, 128, 256, 512), "h_in": (4, 8, 16, 32, 64), "h_out": (4, 8, 16, 32, 64, 128)},
        {"align_corners": (0, 1)}, {}, _square_up, ("channels", "h_in", "w_in", "h_out", "w_out"),
        count=60, cap=3e7, work=lambda p: 512.0 * p["channels"] * p["h_out"] ** 2),
    "conv_transpose2d": Sweep(
        {"cin": (16, 64, 128, 256, 512), "cout": (1, 16, 64, 128, 256), "h_in": (4, 8, 16, 32),
         "k": (2, 4)},
        {}, {}, _pool_w, ("cin", "cout", "pixels_in", "h_in", "k"), count=60, cap=5e7,
        choices={"act": (0, 1)},
        work=lambda p: float(p["cin"] * max(p["cout"], 128) * (p["h_in"] * p["k"]) ** 2)),
    "layernorm_rows": Sweep(
        {"batch": (1, 16, 197, 1024), "features": (64, 128, 256)}, {},
        {"eps": float(np.float32(1e-5))}, count=48, choices={"act": (0, 1, 2, 3, 4)}),
    "softmax": Sweep(
        {"rows": (1, 2, 4, 8, 16, 32, 64, 128), "n": (32, 64, 128, 200, 300)}, {}, {"dim": 1}, None, (), 30),
    "concat": Sweep({"c_a": (1, 8, 64, 400, 4096), "c_b": (1, 8, 64, 400, 4096)}, {}, {"h": 1, "w": 1}),
    "concat_groups": Sweep({"groups": (1, 4, 8, 64, 256), "rows_a": (1, 8, 16), "rows_b": (1, 8, 16)}),
    "permute_rows": Sweep(
        {"rows": (1, 2, 4), "n0": (1, 2, 16), "n1": (1, 2, 4), "n2": (1, 8, 32), "n3": (1, 2, 8, 32),
         "start": (0, 1, 64, 1024)},
        {}, {}, _nest, ("rows", "blocks", "n0", "n1", "n2", "start"), count=64,
        work=lambda p: 128.0 * p["rows"] * quantity("blocks", p), cap=1e6),
    "cm_tm_convert": Sweep(
        {"channels": (4, 16, 64, 96, 160, 256, 640), "h": (1, 4, 8, 16, 32, 64),
         "w": (4, 8, 16, 32, 64, 256), "pad": (0, 1, 2)},
        {"to_cm": (False, True)}, {"stride": 1}, None, ("channels", "h", "w", "plane", "swap_words"), count=72,
        work=lambda p: 128.0 * p["channels"] * p["h"] * p["w"], cap=1.3e7),
    "conv1d": Sweep(
        {"cin": (16, 64, 128, 512, 2048, 4096), "cout": (16, 64, 128, 512, 2048),
         "t_in": (4, 8, 16, 64), "k": (1, 3, 5), "stride": (1, 2)},
        {}, {}, _pad, ("cin", "cout", "t_out", "k", "stride"), count=60, cap=1e8,
        work=_conv1d_macs),
    "conv_transpose1d": Sweep(
        {"cin": (16, 128, 512, 1024), "cout": (16, 128, 512, 1024), "t_in": (4, 8, 16, 32),
         "k": (2, 4)},
        {}, {"stride": 2, "pad": 1}, None, ("cin", "cout", "t_out_transposed", "k", "t_in"),
        count=36, cap=1e8, work=_convt1d_macs),
    "groupnorm_mish_tm": Sweep(
        {"channels": (32, 128, 512, 2048), "T": (4, 16, 64), "groups": (4, 8)},
        {"film": (False, True)}, {"eps": float(np.float32(1e-5)), "w64": 0}, count=60,
        choices={"act": (0, 1, 2, 3, 4)}),
    "linear_act": Sweep(
        {"batch": (1, 2, 4, 8), "in_features": (16, 128, 384, 640),
         "out_features": (10, 128, 1024, 4096)},
        {}, {}, count=80, choices={"act_in": (0, 1, 2), "act_out": (0, 1, 2)}, cap=6e7),
}  # fmt: skip


def routed_ops(registry_ops: Container[str]) -> frozenset[str]:
    """The registry ops the compiler queries (:func:`ipu_compiler.patterns.emitted`
    and the hand-over conversions, :data:`ipu_compiler.relayout.OPS`)
    that the registry has (``registry_ops``)."""
    return frozenset(o for o in emitted() | set(relayout.OPS) if o in registry_ops)


def sweep_points(op: str) -> list[dict[str, Any]]:
    """The queries of ``op``'s sweep, in the patterns' vocabulary."""
    sweep = SWEEPS[op]
    axes = {**sweep.sizes, **sweep.flags, **sweep.choices}
    names = list(axes)
    every = list(itertools.product(*axes.values()))
    work = {g: point_work(sweep, _point(sweep, names, g)) for g in every}
    grid = [g for g in every if work[g] <= sweep.cap]
    draw = random.Random(op)
    chosen = set(draw.sample(grid, min(sweep.count, len(grid))))
    for i, values in enumerate(axes.values()):
        for value in values:
            if not any(point[i] == value for point in chosen):
                chosen.add(min((g for g in every if g[i] == value), key=lambda g: (work[g], g)))
    chosen |= _corners(sweep, names, grid, work)
    points = [_point(sweep, names, values) for values in sorted(chosen)]
    return [p for i, p in enumerate(points) if p not in points[:i]]  # derived alike: one


def _corners(
    sweep: Sweep, names: Sequence[str], grid: Sequence[tuple[Any, ...]], work: Mapping[Any, float]
) -> set[tuple[Any, ...]]:
    """Per quantity a model may read that is no swept size (a convolution's
    output pixels, a plane), and per value of each swept parameter, the
    cheapest point of ``grid`` where the quantity is largest: each value's
    largest product, which no single swept value reaches alone."""
    found: set[tuple[Any, ...]] = set()
    for name in (n for n in sweep.model if n not in sweep.sizes):
        size: dict[tuple[Any, ...], float] = {}
        for g in grid:
            try:
                size[g] = float(quantity(name, _point(sweep, names, g)))
            except ValueError:
                continue  # the kernel's defaults give it: the query alone does not
        for i in range(len(names)):
            for value in {g[i] for g in size}:
                among = [g for g in size if g[i] == value]
                found.add(min(among, key=lambda g: (-size[g], work[g], g)))
    return found


def _point(sweep: Sweep, names: Sequence[str], values: Sequence[Any]) -> dict[str, Any]:
    point: dict[str, Any] = {**sweep.fixed, **dict(zip(names, values, strict=True))}
    if sweep.derive is not None:
        point.update(sweep.derive(point))
    return point


def point_work(sweep: Sweep, point: Mapping[str, Any]) -> float:
    """A sweep point's work, which its ``cap`` bounds (:attr:`Sweep.work`)."""
    if sweep.work is not None:
        return sweep.work(point)
    return float(math.prod(point[n] for n in sweep.sizes))


@dataclass(frozen=True)
class Fit:
    """A fitted model: terms, their coefficients and the errors.

    Attributes:
        terms: Each a tuple of (parameter, ``raw``/``tile``/``flag``/``=v``) factors.
        coefficients: One per term.
        max_rel_error: The largest ``|model - measured| / measured`` in the points.
        loo_max_rel_error: The same, each point predicted by a fit without it;
            ``None`` below :data:`~ipu_compiler.cost.POINTS_PER_TERM` points, where
            it would say nothing.
    """

    terms: tuple[Term, ...]
    coefficients: tuple[float, ...]
    max_rel_error: float
    loo_max_rel_error: float | None


def _column(term: Term, rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return np.array([evaluate([[list(f) for f in term]], [1.0], row) for row in rows])


def _minimax(columns: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, float]:
    """Coefficients that keep the largest relative error small, and that error.

    Lawson's iteration: least squares on each row's relative residual, the
    rows with the largest error weighted up each round; the best round is kept.
    """
    scaled = columns / ys[:, None]
    weight = np.full(len(ys), 1.0 / len(ys))
    best: tuple[np.ndarray, float] = (np.zeros(columns.shape[1]), float("inf"))
    for _ in range(LAWSON_ROUNDS):
        root = np.sqrt(weight)
        solution, *_ = np.linalg.lstsq(scaled * root[:, None], root, rcond=None)
        error = np.abs(scaled @ solution - 1.0)
        if error.max() < best[1]:
            best = (solution, float(error.max()))
        weight = np.maximum(weight * error, 1e-12)
        weight /= weight.sum()
    return best


def _candidates(
    sizes: Sequence[str], flags: Sequence[str], choices: Mapping[str, Sequence[int]]
) -> list[Term]:
    """Every product of up to :data:`MAX_DEGREE` factors, one per parameter."""
    options = [[(n, "raw"), (n, "tile")] for n in sizes] + [[(n, "flag")] for n in flags]
    options += [[(n, f"={v}") for v in values[1:]] for n, values in choices.items()]
    found: list[Term] = [()]
    for chosen in itertools.product(*[[None, *o] for o in options]):
        term = tuple(f for f in chosen if f is not None)
        if 0 < len(term) <= MAX_DEGREE:
            found.append(term)
    return found


def _leave_one_out(columns: np.ndarray, ys: np.ndarray) -> float | None:
    """The largest relative error of each point predicted by a fit of the
    same terms without it (the terms stay those chosen on every point, so
    this is a floor of the out-of-sample error); ``None`` below
    :data:`~ipu_compiler.cost.POINTS_PER_TERM` points a term."""
    if len(ys) < POINTS_PER_TERM * columns.shape[1]:
        return None
    worst = 0.0
    for i in range(len(ys)):
        keep = np.arange(len(ys)) != i
        solution, _ = _minimax(columns[keep], ys[keep])
        worst = max(worst, abs(columns[i] @ solution - ys[i]) / ys[i])
    return worst


def _grow(
    pool: Mapping[Term, np.ndarray], ys: np.ndarray, start: Sequence[Term], limit: int
) -> tuple[list[Term], float]:
    """Terms added to ``start`` one at a time, each the one that leaves the
    smallest maximum relative error, until :data:`GOOD_ENOUGH`, ``limit``
    terms, or no term lowers it; the terms and their error."""
    chosen = list(start)
    best = _minimax(np.column_stack([pool[t] for t in chosen]), ys)[1] if chosen else float("inf")
    while len(chosen) < limit and best > GOOD_ENOUGH:
        step: tuple[float, Term | None] = (best, None)
        for term in pool:
            if term in chosen:
                continue
            columns = np.column_stack([pool[t] for t in [*chosen, term]])
            if np.linalg.matrix_rank(columns) < columns.shape[1]:
                continue
            error = _minimax(columns, ys)[1]
            if error < step[0] - 1e-9:
                step = (error, term)
        if step[1] is None:
            break
        chosen.append(step[1])
        best = step[0]
    return chosen, best


def fit(
    rows: Sequence[Mapping[str, Any]],
    cycles: Sequence[float],
    sizes: Sequence[str],
    flags: Sequence[str],
    choices: Mapping[str, Sequence[int]] | None = None,
) -> Fit:
    """The model of up to :data:`MAX_TERMS` terms (one more per choice of a
    categorical), and at most one per :data:`~ipu_compiler.cost.POINTS_PER_TERM`
    points, that fits ``cycles`` best.

    Terms are added one at a time (:func:`_grow`), from nothing and from the
    linear basis (a constant and each size): a law that is a sum of sizes,
    ``13 + 3 (c_a + c_b)``, is found by neither size alone. The better start
    is kept: the smaller error, or the fewer terms when both reach
    :data:`GOOD_ENOUGH`.

    Args:
        rows: The parameters of each point.
        cycles: The cycles measured at each point.
        sizes: Numeric parameters that vary over the rows.
        flags: Flag parameters that vary over the rows.
        choices: Categorical parameters that vary, with their values (the
            first is the baseline, which no term names).
    """
    choices = choices or {}
    ys = np.asarray(cycles, dtype=float)
    extra = sum(len(values) - 1 for values in choices.values())
    limit = max(1, min(MAX_TERMS + extra, len(ys) // POINTS_PER_TERM))
    pool = {t: _column(t, rows) for t in _candidates(sizes, flags, choices)}
    linear = [(), *(((n, "raw"),) for n in sizes)]
    starts: list[list[Term]] = [[]]
    if len(linear) <= limit and np.linalg.matrix_rank(
        np.column_stack([pool[t] for t in linear])
    ) == len(linear):
        starts.append(linear)
    grown = [_grow(pool, ys, start, limit) for start in starts]
    chosen, _ = min(grown, key=lambda g: (max(g[1], GOOD_ENOUGH), len(g[0])))
    columns = np.column_stack([pool[t] for t in chosen])
    coefficients, error = _minimax(columns, ys)
    return Fit(
        tuple(chosen),
        tuple(float(c) for c in coefficients),
        error,
        None if (loo := _leave_one_out(columns, ys)) is None else max(loo, error),
    )


_worker: dict[str, Any] = {}


def _init_worker() -> None:
    from ipu_harness.assembly import AssemblyCache
    from ipu_harness.registry import default_registry

    _worker["registry"] = default_registry()
    _worker["cache"] = AssemblyCache()


def _measure(job: tuple[str, dict[str, Any]]) -> tuple[int | None, str]:
    """Run one kernel at one set of parameters: (cycles or None, why not)."""
    from ipu_harness.cases import at_values, expand
    from ipu_harness.runner import RunOptions, run_kernel
    from ipu_harness.variants import as_variant

    name, params = job
    manifest = _worker["registry"].kernel(name)
    cases = expand(manifest)
    base = next((c for c in cases if c.decl.name == "default"), cases[0])
    try:
        # No cycle limit: a sweep's ``cap`` bounds a point's work instead (the
        # emulator's default of 1M cycles stopped convolutions the zoo runs).
        options = RunOptions(max_cycles=0)
        result = run_kernel(
            manifest,
            at_values(base, "fit", params),
            as_variant(FORMAT),
            options,
            cache=_worker["cache"],
        )
    except Exception as error:  # noqa: BLE001 -- a point the kernel cannot run is skipped, and said
        return None, f"{type(error).__name__}: {error}"[:200]
    if result.fault is not None:
        return None, f"the run faulted: {result.fault.describe()}"[:200]
    if not result.passed:
        return None, "the run did not pass its golden"
    return result.cycles, ""


def sweep_jobs(registry: Any, ops: Sequence[str], kernels: Sequence[str] | None) -> list[Any]:
    """(op, kernel, query, kernel parameters) for every accepted point.

    A kernel runs each point at every value of each of the sweep's
    ``storage`` parameters it declares; another parameter it needs that the
    sweep does not give is queried at its default.
    """
    jobs = []
    for op in ops:
        storage = SWEEPS[op].storage
        for query in sweep_points(op):
            for manifest in registry.kernels(op):
                if kernels is not None and manifest.name not in kernels:
                    continue
                extra = {
                    n: p.default
                    for n, p in manifest.params.items()
                    if p.query_required and n not in query and n not in storage
                    and p.default is not None
                }  # fmt: skip
                axes = {
                    n: manifest.params[n].choices or (manifest.params[n].default,)
                    for n in storage
                    if n in manifest.params
                }
                for values in itertools.product(*axes.values()):
                    asked = {**query, **extra, **dict(zip(axes, values, strict=True))}
                    for verdict in registry.accepting(op, format=FORMAT, **asked):
                        if verdict.kernel.name == manifest.name:
                            jobs.append((op, manifest.name, asked, dict(verdict.params)))
    return jobs


def _record(
    op: str,
    points: list[dict[str, Any]],
    kernel: list[dict[str, Any]],
    cycles: list[int],
    skipped: int,
    exact: str | None = None,
) -> dict[str, Any]:
    """The record of one kernel: its model, and each point's query, the
    kernel's parameters it resolved to (``kernel``) and its cycles. ``exact``
    names the quantity that is the kernel's count, if one is: the one term then."""
    sweep = SWEEPS[op]
    storage = [n for n in sweep.storage if all(n in p for p in points)]
    swept = [*(sweep.model or sweep.sizes), *sweep.flags, *sweep.choices, *storage]
    # fitted as the planner asks: the kernel's parameters, the query's over them
    rows = [{**k, **p} for p, k in zip(points, kernel, strict=True)]
    sizes = [n for n in (sweep.model or sweep.sizes) if _varies(n, rows)]
    flags = [n for n in sweep.flags if _varies(n, rows)]
    choices = {
        n: sorted({r[n] for r in rows}) for n in [*sweep.choices, *storage] if _varies(n, rows)
    }  # the values this kernel took: one term each past the first
    if exact is not None:
        sizes, flags, choices = [exact], [], {}
    model = fit(rows, cycles, sizes, flags, choices)
    return {
        "op": op,
        "format": FORMAT,
        "terms": [[list(f) for f in term] for term in model.terms],
        "coefficients": list(model.coefficients),
        "max_rel_error": model.max_rel_error,
        "loo_max_rel_error": model.loo_max_rel_error,
        "sweep": {
            "variables": swept,  # guarded even where this kernel's points never varied one
            "points": [
                {"params": p, "kernel": k, "cycles": c}
                for p, k, c in zip(points, kernel, cycles, strict=True)
            ],
            "skipped": skipped,
        },
    }


def summary(name: str, record: Mapping[str, Any]) -> dict[str, Any]:
    """What the data file keeps of the record of kernel ``name``: the model,
    and of the points it was fitted on their count, the smallest and largest
    value of each variable and integer parameter, and the values of each flag
    and named parameter. The points stay only where the model is fitted to
    them, not stated by the kernel. A record without a model is kept whole."""
    if "terms" not in record:
        return dict(record)
    # as the planner asks: the kernel's parameters, the query's over them
    points = [{**p.get("kernel", {}), **p["params"]} for p in record["sweep"]["points"]]
    own = f"{name}_cycles"  # ranged only where the sweep swept it
    reads = (n for term in record["terms"] for n, _ in term if n != own)
    names = {*record["sweep"]["variables"], *reads}
    names |= {n for p in points for n, v in p.items() if type(v) is int}
    values = {n: [float(quantity(n, p)) for p in points] for n in sorted(names)}
    flags = sorted({n for p in points for n, v in p.items() if isinstance(v, bool | str)})
    kept = {k: record[k] for k in _MODEL}
    kept["fitted_points"] = len(points)
    kept["range"] = {n: [min(v), max(v)] for n, v in values.items()}
    kept["values"] = {n: sorted({p[n] for p in points if n in p}) for n in flags}
    if stated_count(name) is None:
        kept["sweep"] = record["sweep"]
    return kept


def dumps(records: Mapping[str, Mapping[str, Any]]) -> str:
    """The data file's text: kernels by name, a record's fields in their order,
    and a line each for a field, a variable's range, a flag's values and a
    measured point, so a refit of one kernel changes its lines only."""

    def lines(value: Any, depth: int) -> str:
        """``value``, its entries a line each down to ``depth`` levels."""
        if not depth or not value or not isinstance(value, dict | list):
            return json.dumps(value)
        if isinstance(value, dict):
            keys = [f"{json.dumps(k)}: " for k in value]
            items, ends = list(value.values()), "{}"
        else:
            keys, items, ends = [""] * len(value), value, "[]"
        body = []
        for key, item in zip(keys, items, strict=True):
            deeper = key in ('"range": ', '"values": ', '"sweep": ', '"points": ')
            inner = lines(item, depth - 1 if deeper or depth > 3 else 0)
            body.append(key + inner.replace("\n", "\n "))
        return ends[0] + "\n " + ",\n ".join(body) + "\n" + ends[1]

    return lines({"kernels": dict(sorted(records.items()))}, 5) + "\n"


def _varies(name: str, points: Sequence[Mapping[str, Any]]) -> bool:
    return len({repr(quantity(name, p)) for p in points}) > 1


def _fit_all(jobs: list[Any], pool: Any) -> dict[str, dict[str, Any]]:
    done: dict[str, list[Any]] = {}
    started = time.time()
    outcomes = pool.imap(_measure, [(name, params) for _, name, _, params in jobs], chunksize=1)
    for i, (job, (cycles, why)) in enumerate(zip(jobs, outcomes, strict=True), 1):
        op, name, query, params = job
        entry = done.setdefault(name, [op, [], [], [], 0, ""])
        if cycles is None:
            entry[4] += 1
            entry[5] = entry[5] or why
            print(f"  skipped {name} {query}: {why}", file=sys.stderr)
        else:
            entry[1].append(query)
            entry[2].append(params)
            entry[3].append(cycles)
        if i % 25 == 0:
            print(f"  {i}/{len(jobs)} runs, {time.time() - started:.0f}s", file=sys.stderr)
    return {
        name: _record(op, points, kernel, cycles, skipped, stated_count(name))
        if points
        else {"op": op, "reason": f"every point it accepts failed ({skipped}; the first: {why})"}
        for name, (op, points, kernel, cycles, skipped, why) in done.items()
    }


def _unreached(registry: Any, ops: Sequence[str], fitted: Mapping[str, Any]) -> dict[str, Any]:
    """A record for each kernel of ``ops`` no sweep point reached."""
    return {
        m.name: {
            "op": op,
            "reason": "the compiler's queries of this op name no parameters this kernel accepts",
        }
        for op in ops
        for m in registry.kernels(op)
        if m.name not in fitted
    }


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m ipu_compiler.fit_cycles [--ops OP ...] [--kernels K ...]
    [--measurements PATH] [--dry | --stored [PATH]]``."""
    from ipu_harness.registry import default_registry

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ops", nargs="*", help="refit only these ops (default: every routed op)")
    parser.add_argument("--kernels", nargs="*", help="refit only these kernels")
    parser.add_argument("--jobs", type=int, default=min(12, os.cpu_count() or 1))
    parser.add_argument("--out", type=Path, default=DATA_FILE)
    parser.add_argument("--dry", action="store_true", help="list the points each kernel accepts")
    parser.add_argument(
        "--measurements", type=Path, help="also write every run kernel's points to this file"
    )
    parser.add_argument(
        "--stored",
        nargs="?",
        type=Path,
        const=DATA_FILE,
        help="refit from the points this file records (default: the data file), into --out; "
        "no emulator runs",
    )
    args = parser.parse_args(argv)
    registry = default_registry()
    if args.stored:
        return _refit_stored(registry, args.stored, args.out, args.kernels)
    ops = sorted(args.ops or routed_ops(registry.operations()))
    jobs = sweep_jobs(registry, ops, args.kernels)
    counts: dict[str, int] = {}
    for _, name, _, _ in jobs:
        counts[name] = counts.get(name, 0) + 1
    if args.dry:
        for op in ops:
            print(op, {m.name: counts.get(m.name, 0) for m in registry.kernels(op)})
        return 0
    with multiprocessing.Pool(args.jobs, _init_worker) as pool:
        fitted = _fit_all(jobs, pool)
    records = fitted | _unreached(registry, ops, fitted) if args.kernels is None else fitted
    if args.measurements is not None:
        _write(args.measurements, records)
    _merge(args.out, records)
    models = sum("terms" in r for r in records.values())
    print(f"{models} kernels fitted, {len(records) - models} without a model -> {args.out}")
    return 0


def _write(path: Path, records: Mapping[str, Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(records), encoding="utf-8", newline="\n")


def _merge(out: Path, records: Mapping[str, Mapping[str, Any]]) -> None:
    """``records``, summarised, into ``out``; its other records as they are."""
    old: dict[str, Any] = {}
    if out.exists():
        old = json.loads(out.read_text(encoding="utf-8"))["kernels"]
    _write(out, old | {name: summary(name, record) for name, record in records.items()})


def _refit_stored(registry: Any, source: Path, out: Path, kernels: Sequence[str] | None) -> int:
    """Refit every model (or ``kernels``) whose points ``source`` records,
    into ``out``. A point recorded without the kernel's parameters gets them
    from the registry, as the sweep would resolve its query."""
    records: dict[str, Any] = {}
    for name, record in json.loads(source.read_text(encoding="utf-8"))["kernels"].items():
        if "sweep" not in record or (kernels is not None and name not in kernels):
            continue
        sweep = record["sweep"]
        points = [p["params"] for p in sweep["points"]]
        kernel = [p.get("kernel") or _resolved(registry, record["op"], name, p["params"])
                  for p in sweep["points"]]  # fmt: skip
        cycles = [p["cycles"] for p in sweep["points"]]
        records[name] = _record(
            record["op"], points, kernel, cycles, sweep["skipped"], stated_count(name)
        )
        print(f"  {name}: max rel err {records[name]['max_rel_error']:.1%}", file=sys.stderr)
    if missing := sorted(set(kernels or ()) - set(records)):
        print(f"  no points in {source} for: {', '.join(missing)}", file=sys.stderr)
    _merge(out, records)
    return 0


def _resolved(registry: Any, op: str, name: str, query: Mapping[str, Any]) -> dict[str, Any]:
    """The parameters kernel ``name`` resolves ``query`` to.

    Raises:
        ValueError: The kernel no longer accepts the query.
    """
    for verdict in registry.accepting(op, format=FORMAT, **query):
        if verdict.kernel.name == name:
            return dict(verdict.params)
    raise ValueError(f"{name} no longer accepts the recorded point {dict(query)}")


if __name__ == "__main__":
    sys.exit(main())
