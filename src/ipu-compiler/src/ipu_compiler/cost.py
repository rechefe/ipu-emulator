"""Kernel runtime: cycles fitted on emulator runs.

``data/cycles.json`` holds, per kernel, a model fitted by
:mod:`ipu_compiler.fit_cycles`: the cycles as a sum of coefficients times
*terms*, each term a product of factors of the kernel's parameters. A factor
is a parameter itself (``raw``), its tile count over the 128 lanes (``tile``,
``ceil(p / 128)``), a flag (``flag``: 1 when the parameter is non-zero or
true) or one choice of a categorical parameter (``=v``: 1 when it is ``v``,
as an activation's kind). A parameter may also be a *quantity* the geometry gives
(:data:`QUANTITIES`: a convolution's output size), or ``<kernel>_cycles``, the
exact count a kernel states itself (``[kernel] cycles``,
:mod:`ipu_harness.cycles`; the formula is in its folder, none is kept here).
The file also records, of the
points each model was fitted on, their count, each variable's range and each
flag's values, the maximum relative error in them and leaving each one out,
and, for a fitted kernel only, the points themselves: a stated count's formula
is held to the emulator by the kernel's own tests.

A model predicts only inside what it was fitted on: :func:`predicted` gives
``None`` for a model fitted on fewer than :data:`POINTS_PER_TERM` points a term
(too few left to check it against), for one that misses its own points by more
than :data:`MAX_ERROR` (its error on points left out is recorded, not yet
held to a limit), for a query
outside the range of any variable the sweep swept, the model reads or the
kernel takes as an integer (a variable one kernel's points never varied is
pinned to its one value), and for a flag or named parameter at a value no
point measured (another path of the kernel). A straight line through two
sizes says nothing about a third, smaller one.

The registry's ``cost`` is a rank among kernels that accept a query; this is
a runtime, which a selection can weigh against a repack.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from functools import cache
from pathlib import Path
from typing import Any

from ipu_harness.cycles import CycleFormula, cycle_formula
from ipu_harness.registry import default_registry

__all__ = [
    "COUNTED", "DATA_FILE", "EXACT", "FORMAT", "LANES", "MAX_ERROR", "POINTS_PER_TERM", "QUANTITIES", "cycles", "evaluate",
    "factor", "fitted_range", "fitted_values", "known", "model_of", "predicted", "quantity",
    "why_unusable",
]  # fmt: skip

#: The fitted models, one object per kernel.
DATA_FILE = Path(__file__).parent / "data" / "cycles.json"
#: The element format the cycle counts were measured in (the planner's).
FORMAT = "fp32"
#: Lanes of a vector: the tile of ``tile`` factors.
LANES = 128
#: Fitted points a model needs per term before it predicts: with fewer, the
#: terms were chosen to fit the very points they are checked on (a 4-point,
#: 2-term model left 61% error out of sample while recording 0.3%).
POINTS_PER_TERM = 3
#: The largest relative error, in its own points, of a model that predicts.
MAX_ERROR = 0.25


def _h_out(p: Mapping[str, Any]) -> int:
    return (p["h_in"] + 2 * p["ph"] - p["kh"]) // p["sh"] + 1


def _w_out(p: Mapping[str, Any]) -> int:
    return (p["w_in"] + 2 * p["pw"] - p["kw"]) // p["sw"] + 1


def _plane(p: Mapping[str, Any]) -> int:
    """A channel-major kernel's plane: its image and the zero ring (``pad``
    rows above and below, ``pad`` columns between rows); ``conv2d_cm_s2``'s,
    its ``ho x wo`` output at ring 1."""
    if "ho" in p:
        return (p["ho"] + 2) * (p["wo"] + 1)
    return (p["h"] + 2 * p["pad"]) * (p["w"] + p["pad"])


def _swap_words(p: Mapping[str, Any]) -> int:
    """The words of ``cm_tm_convert_bf``'s swap stages: every stage walks the
    plane's rows of a tile, log2 of the tile's swap block of them."""
    full = _tiles(p["channels"]) - 1
    last = max(8, 1 << (p["channels"] - LANES * full - 1).bit_length())  # its swap block
    stages = full * LANES * 7 + last * (last.bit_length() - 1)
    return stages * _tiles(_plane(p) + p["pad"])


def _tiles(n: int) -> int:
    return -(-n // LANES)


#: What a model may read besides a parameter: sizes the geometry gives.
QUANTITIES: dict[str, Callable[[Mapping[str, Any]], float]] = {
    "out_pixels": lambda p: _h_out(p) * _w_out(p),
    "taps": lambda p: p["kh"] * p["kw"],
    "blocks": lambda p: p["n0"] * p["n1"] * p["n2"] * p["n3"],
    "rows": lambda p: p.get("batch", 1) * p["tokens"],
    "swap_words": _swap_words,
    "all_heads": lambda p: p.get("batch", 1) * p["heads"],
    "pixels_in": lambda p: p["h_in"] * p["w_in"],
    "plane": lambda p: _plane(p),
    "t_out": lambda p: (p["t_in"] + 2 * p["pad"] - p["k"]) // p["stride"] + 1,
    "t_out_transposed": lambda p: (p["t_in"] - 1) * p["stride"] - 2 * p["pad"] + p["k"],
}


#: The kernels whose own count (``[kernel] cycles``) holds for every shape they
#: take, so it predicts past the sweep too, and the quantity it is. Another
#: kernel's count predicts only inside its sweep (:func:`predicted`).
EXACT = {
    name: f"{name}_cycles"
    for name in (
        "attn_scores_hd",
        "attn_softmax_tm",
        "attn_v_hd",
        "attn_v_hd_blocked",
        "conv1d_tm_blocked",
        "conv1x1_tm_c64",
        "conv2d_tm",
        "conv2d_tm_agg",
        "conv2d_tm_c64",
        "conv_transpose1d_tm_blocked",
        "gemm_tm",
        "gemm_tm_blocked",
        "permute_rows",
    )  # fmt: skip
}

#: A flag whose steps a kernel's own count predicts at any size, no recorded
#: point taking it: a cache append (``gemm_tm``'s ``cache_write``).
COUNTED = {"gemm_tm": "cache_write"}


def stated_count(kernel_name: str) -> str | None:
    """The quantity of the count the kernel states (``[kernel] cycles``), which
    is then its whole model; ``None`` for a kernel fitted on terms."""
    name = f"{kernel_name}_cycles"
    registry = default_registry()
    known = kernel_name in registry.manifests or kernel_name in registry.templates
    return name if known and _kernel_count(name) is not None else None


@cache
def _kernel_count(name: str) -> CycleFormula | None:
    """The formula of the quantity ``<kernel>_cycles``; ``None`` when ``name``
    is no kernel's that states one."""
    kernel = name.removesuffix("_cycles")
    return None if kernel == name else cycle_formula(default_registry().kernel(kernel))


def quantity(name: str, params: Mapping[str, Any]) -> Any:
    """A parameter's value, or the quantity of that name computed from them: one
    of :data:`QUANTITIES`, or ``<kernel>_cycles``.

    Raises:
        ValueError: ``params`` lacks what the name needs.
    """
    if name in params:
        return params[name]
    try:
        compute = QUANTITIES.get(name) or _kernel_count(name)
        if compute is None:
            raise KeyError(name)
        return compute(params)
    except KeyError as missing:
        raise ValueError(f"the model reads {name!r}, which the query lacks") from missing


@cache
def _load() -> Mapping[str, Any]:
    with DATA_FILE.open(encoding="utf-8") as f:
        data: Mapping[str, Any] = json.load(f)
    return data["kernels"]


def known(kernel_name: str) -> bool:
    """Whether ``kernel_name`` has a fitted model."""
    return "terms" in _load().get(kernel_name, {})


def model_of(kernel_name: str) -> Mapping[str, Any]:
    """The kernel's record in the data file (its terms, coefficients, ranges, errors).

    Raises:
        KeyError: The data file has no such kernel.
    """
    return _load()[kernel_name]


def factor(kind: str, value: float) -> float:
    """One factor of a term: ``raw``, ``tile``, ``flag`` or ``=v`` of a parameter's value."""
    if kind.startswith("="):
        return 1.0 if value == float(kind[1:]) else 0.0
    if kind == "raw":
        return float(value)
    if kind == "tile":
        return float(math.ceil(value / LANES))
    if kind == "flag":
        return 1.0 if value else 0.0
    raise ValueError(f"unknown factor kind {kind!r}")


def evaluate(
    terms: list[list[list[str]]], coefficients: list[float], params: Mapping[str, Any]
) -> float:
    """The model's value: the sum of each coefficient times its term's factors.

    Raises:
        ValueError: A term reads a parameter ``params`` does not give.
    """
    total = 0.0
    for term, coefficient in zip(terms, coefficients, strict=True):
        product = coefficient
        for name, kind in term:
            product *= factor(kind, quantity(name, params))
        total += product
    return total


def cycles(kernel_name: str, params: Mapping[str, Any]) -> float:
    """The cycles the kernel is predicted to take for ``params``.

    Args:
        kernel_name: A kernel with a model (:func:`known`).
        params: The kernel's parameters, as the registry's verdict gives them
            (the query's names; extra entries are ignored).

    Returns:
        Whole cycles, at least 1: two kernels of one count tie, whatever their fits' rounding.

    Raises:
        KeyError: The kernel has no model.
        ValueError: ``params`` lacks a parameter the model reads.
    """
    record = _load().get(kernel_name)
    if record is None or "terms" not in record:
        raise KeyError(f"no cycle model for kernel {kernel_name!r}")
    return max(1.0, round(evaluate(record["terms"], record["coefficients"], params)))


def fitted_range(kernel_name: str) -> Mapping[str, tuple[float, float]]:
    """Per variable the sweep swept or the model reads (but the kernel's own
    count, ranged only where the sweep swept it), and per integer
    parameter of the kernel's, the smallest and largest value among the points
    the model was fitted on (one value when they never varied it).

    Raises:
        KeyError: The kernel has no model.
    """
    return {name: (low, high) for name, (low, high) in _model(kernel_name)["range"].items()}


def fitted_values(kernel_name: str) -> Mapping[str, frozenset[object]]:
    """Per flag or named parameter of the kernel's (``cm_out``, a layout's
    name), the values its fitted points took: another value runs another path
    of the kernel, which no point measured.

    Raises:
        KeyError: The kernel has no model.
    """
    return {name: frozenset(seen) for name, seen in _model(kernel_name)["values"].items()}


def _model(kernel_name: str) -> Mapping[str, Any]:
    record = model_of(kernel_name)
    if "terms" not in record:
        raise KeyError(f"no cycle model for kernel {kernel_name!r}")
    return record


def why_unusable(kernel_name: str) -> str | None:
    """Why the kernel's model predicts nowhere, or ``None`` when it may."""
    if not known(kernel_name):
        return "no model"
    record = model_of(kernel_name)
    points, terms = record["fitted_points"], max(1, len(record["terms"]))
    if points < POINTS_PER_TERM * terms:
        return f"{points} points for {terms} terms (fewer than {POINTS_PER_TERM} a term)"
    loo = record.get("loo_max_rel_error")
    if record["max_rel_error"] > MAX_ERROR:
        return f"error {record['max_rel_error']:.0%}, left out {loo} (above {MAX_ERROR:.0%})"
    return None


def _cycles_if_known(kernel_name: str, params: Mapping[str, Any]) -> float | None:
    """:func:`cycles`, or ``None`` where a parameter it reads is not given."""
    try:
        return cycles(kernel_name, params)
    except (ValueError, ZeroDivisionError):
        return None


def predicted(kernel_name: str, params: Mapping[str, Any]) -> float | None:
    """:func:`cycles` where the model was fitted, else ``None``; anywhere for
    an exact count (:data:`EXACT`, and the steps of :data:`COUNTED`).

    ``None`` when the model predicts nowhere (:func:`why_unusable`), ``params``
    lack a variable it reads, a variable or integer parameter ``params`` give
    lies outside :func:`fitted_range`, or a flag or named parameter takes a
    value no fitted point took (:func:`fitted_values`). Float parameters (an
    epsilon, a scale) are not checked: they choose no path.
    """
    if why_unusable(kernel_name) is not None:
        return None
    if kernel_name in EXACT or params.get(COUNTED.get(kernel_name, "")):
        return _cycles_if_known(kernel_name, params)
    record = model_of(kernel_name)
    reads = {name for term in record["terms"] for name, _ in term}
    for name, seen in fitted_values(kernel_name).items():
        if name in params and params[name] not in seen:
            return None
    try:
        for name, (low, high) in fitted_range(kernel_name).items():
            try:
                value = float(quantity(name, params))
            except ValueError:
                if name in reads:
                    return None
                continue  # swept, but not a parameter this kernel's verdict carries
            if not low <= value <= high:
                return None
        return cycles(kernel_name, params)
    except (ValueError, ZeroDivisionError):
        return None
