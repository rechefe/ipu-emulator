"""Routing of the token-major convolutions over their query vocabulary.

``conv2d`` (``cin``, ``cout``, ``h_in``, ``w_in``, ``kh``, ``kw``, ``sh``,
``sw``, ``ph``, ``pw``, ``act``, ``residual``, ``x_p64``, ``y_p64``),
``dwconv2d`` (``channels`` for ``cin`` / ``cout``), ``conv1d`` and
``conv_transpose1d``. ``x_p64`` and ``y_p64`` name the layouts (0: one pixel
a row, 1: P64, two pixels a row); a kernel that takes P64 requires them in the
query, so a pixel-major query never reaches it.

Over a grid of shapes every query resolves to the kernel with the fewest
cycles among those that accept it, by each kernel's header formula (its own
test pins the formula to the measured count), or is refused, never raised.
The layouts each kernel reads and writes are written out here by hand.
"""

from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path

import pytest

from ipu_harness.cycles import cycle_formula
from ipu_harness.registry import default_registry

HERE = Path(__file__).parent


def _load(kernel: str):
    path = HERE / kernel / f"test_{kernel}.py"
    spec = importlib.util.spec_from_file_location(f"routing_tm_{kernel}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CONV2D = ("conv2d_tm", "conv2d_tm_agg", "conv2d_tm_c64", "conv2d_tm_c64b", "conv1x1_tm_c64")
DWCONV2D = ("dwconv2d_tm", "dwconv2d_tm_c64")
CONV1D = ("conv1d_tm", "conv1d_tm_c64")
FORMULA = {k: _load(k).expected_cycles for k in (*CONV2D, *DWCONV2D, *CONV1D)}


def _stated(kernel: str):
    """``kernel``'s own count (``[kernel] cycles``), of conv1d_tm's arguments."""
    count = cycle_formula(default_registry().kernel(kernel))
    names = ("cin", "cout", "t_in", "k", "stride", "pad")
    return lambda *values: count(dict(zip(names, values, strict=True)))


FORMULA["conv1d_tm_blocked"] = _stated("conv1d_tm_blocked")


def layouts(kernel: str, q: dict) -> set[tuple[int, int]]:
    """The (x_p64, y_p64) pairs ``kernel`` reads and writes for ``q``."""
    cout = q.get("cout", q.get("channels"))
    return {
        "conv2d_tm": {(0, 0)},
        "conv2d_tm_agg": {(0, 0), (0, 1)},
        "conv2d_tm_c64": {(1, int(cout <= 64))},
        "conv2d_tm_c64b": {(1, 1)},
        "conv1x1_tm_c64": {(0, 1)},
        "dwconv2d_tm": {(0, 0)},
        "dwconv2d_tm_c64": {(1, 1)},
    }[kernel]


def check(registry, op: str, q: dict, cycles) -> str | None:
    """Route ``q``; assert the choice is the cheapest acceptor. The chosen name."""
    verdict = registry.resolve(op, **q)
    if not verdict:
        return None
    chosen = verdict.kernel_name
    accepted = [chosen, *verdict.alternatives]
    want = (q.get("x_p64", 0), q.get("y_p64", 0))
    for name in accepted:
        if name in FORMULA and op != "conv1d":
            assert want in layouts(name, q), (q, name)
    counts = {
        name: cycles(name, dict(verdict.params) if name == chosen else q) for name in accepted
    }
    assert counts[chosen] == min(counts.values()), (q, counts)
    return chosen


def conv2d_cycles(name: str, q: dict) -> int:
    p = dict(sh=1, sw=1, ph=0, pw=0, act=0, residual=False, x_p64=0, y_p64=0) | q
    return FORMULA[name](p)


def test_the_reviewer_queries_route_by_layout_and_cycles():
    registry = default_registry()
    stem = dict(cin=3, cout=64, h_in=56, w_in=56, kh=3, kw=3, ph=1, pw=1)
    assert check(registry, "conv2d", stem, conv2d_cycles) == "conv2d_tm"
    assert check(registry, "conv2d", dict(stem, x_p64=1, y_p64=1), conv2d_cycles) == (
        "conv2d_tm_c64b"
    )
    k4 = dict(cin=32, cout=32, h_in=8, w_in=8, kh=4, kw=4, ph=1, pw=1)
    # cin = ct cout: the same MACs a tap, conv2d_tm_agg 2 words cheaper
    assert check(registry, "conv2d", k4, conv2d_cycles) == "conv2d_tm_agg"
    assert check(registry, "conv2d", dict(k4, x_p64=1, y_p64=1), conv2d_cycles) == "conv2d_tm_c64"
    dw = dict(channels=64, h_in=8, w_in=8, kh=3, kw=3, ph=1, pw=1)
    assert check(registry, "dwconv2d", dw, dw_cycles) == "dwconv2d_tm"
    assert check(registry, "dwconv2d", dict(dw, x_p64=1, y_p64=1), dw_cycles) == "dwconv2d_tm_c64"


def test_a_p64_kernel_needs_the_layout_in_the_query():
    verdict = default_registry().resolve("conv2d", cin=64, cout=64, h_in=4, w_in=4, x_p64=1)
    assert not verdict
    assert "the query must give y_p64" in verdict.reason


GEOS = ((1, 1, 0), (3, 1, 1), (3, 2, 1), (4, 2, 1), (5, 1, 2), (7, 2, 3))
SIZES = ((1, 1), (2, 2), (3, 5), (6, 6), (8, 7))


@pytest.mark.parametrize("xy", [(0, 0), (0, 1), (1, 1), (1, 0)])
def test_conv2d_routes_to_the_fewest_cycles(xy):
    registry = default_registry()
    chosen = set()
    grid = itertools.product(
        (1, 3, 32, 63, 64, 65, 128, 144, 256), (1, 16, 64, 65, 128, 200), SIZES, GEOS
    )
    for cin, cout, (h, w), (k, s, pad) in grid:
        q = dict(cin=cin, cout=cout, h_in=h, w_in=w, kh=k, kw=k, sh=s, sw=s, ph=pad, pw=pad)
        chosen.add(check(registry, "conv2d", q | dict(x_p64=xy[0], y_p64=xy[1]), conv2d_cycles))
    for act, residual in ((1, True), (2, False)):
        q = dict(cin=64, cout=64, h_in=6, w_in=5, kh=3, kw=3, ph=1, pw=1, act=act)
        q |= dict(residual=residual, x_p64=xy[0], y_p64=xy[1])
        chosen.add(check(registry, "conv2d", q, conv2d_cycles))
    assert chosen - {None}, f"no query of layout {xy} routed"


def dw_cycles(name: str, q: dict) -> int:
    return FORMULA[name](dict(sh=1, sw=1, ph=0, pw=0, act=0) | q)


@pytest.mark.parametrize("xy", [(0, 0), (1, 1), (0, 1)])
def test_dwconv2d_routes_to_the_fewest_cycles(xy):
    registry = default_registry()
    for c, (h, w), (k, s, pad) in itertools.product((1, 40, 64, 65, 200), SIZES, GEOS):
        q = dict(channels=c, h_in=h, w_in=w, kh=k, kw=k, sh=s, sw=s, ph=pad, pw=pad)
        check(registry, "dwconv2d", q | dict(x_p64=xy[0], y_p64=xy[1]), dw_cycles)


def conv1d_cycles(name: str, q: dict) -> int:
    p = dict(stride=1, pad=0) | q
    return FORMULA[name](*(p[n] for n in ("cin", "cout", "t_in", "k", "stride", "pad")))


def test_conv1d_routes_to_the_fewest_cycles():
    registry = default_registry()
    grid = itertools.product(
        (1, 64, 130, 512), (1, 32, 64, 65, 256), (1, 2, 5, 16), ((3, 1, 1), (5, 1, 2), (4, 2, 1))
    )
    for cin, cout, t, (k, s, pad) in grid:
        q = dict(cin=cin, cout=cout, t_in=t, k=k, stride=s, pad=pad)
        check(registry, "conv1d", q, conv1d_cycles)


def test_conv_transpose1d_takes_k4_s2_p1_only():
    registry = default_registry()
    assert registry.resolve("conv_transpose1d", cin=64, cout=64, t_in=8).kernel_name == (
        "conv_transpose1d_tm"
    )
    upsample = dict(cin=64, cout=64, t_in=8, k=4, stride=2, pad=1)
    assert registry.resolve("conv_transpose1d", **upsample).kernel_name == "conv_transpose1d_tm"
    for other in (dict(k=3), dict(stride=1), dict(pad=0)):
        verdict = registry.resolve("conv_transpose1d", **(upsample | other))
        assert not verdict
        assert next(iter(other)) in verdict.reason
