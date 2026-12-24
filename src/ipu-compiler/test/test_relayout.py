"""Hand-overs a kernel converts: the loop nest a row order steps through, which
kernel converts which storages, and a patch unfold and fold between
convolutions and a LayerNorm, run on the emulator."""

from __future__ import annotations

import itertools
import warnings
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from ipu_compiler import storage
from ipu_compiler.allocate import allocate
from ipu_compiler.capture import capture
from ipu_compiler.execute import execute
from ipu_compiler.layout import assign
from ipu_compiler.planner import plan
from ipu_compiler.relayout import Relayouts, insert, loops
from ipu_compiler.rewrite import legalize
from ipu_compiler.selection import select
from ipu_compiler.units import Step
from ipu_compiler.verify import VerifyError, check_relayouts
from ipu_harness.params import plan_case
from ipu_harness.registry import default_registry

warnings.filterwarnings("ignore")


def _walk(nest: list[tuple[int, int]]) -> np.ndarray:
    order = np.zeros(1, dtype=int)
    for count, step in reversed(nest):
        order = (np.arange(count)[:, None] * step + order).ravel()
    return order


@pytest.mark.parametrize("axes", list(itertools.permutations(range(4))))
def test_an_exchange_of_grid_axes_is_nested_loops(axes):
    order = np.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5).transpose(axes).ravel()
    nest = loops(order)
    assert nest is not None and nest[-1][1] == 1
    np.testing.assert_array_equal(_walk(nest), order)


def test_a_shuffle_is_no_nest_of_loops():
    assert loops(np.array([0, 1, 3, 2, 4, 5])) is None
    assert loops(np.random.default_rng(0).permutation(64)) is None


def _pixel_major(c: int, h: int, w: int) -> np.ndarray:
    """Pixel-major rows of a ``[1, c, h, w]`` map."""
    ids = storage.index((1, c, h, w))[0].transpose(1, 2, 0).reshape(h * w, c)
    padded = np.zeros((h * w, -(-c // 128) * 128))
    padded[:, :c] = ids
    return padded.reshape(-1, 128).astype(np.int64)


def _plane(c: int, h: int, w: int, pad: int) -> np.ndarray:
    """The cm plane: a channel's image in a zero ring, ``pad`` columns between rows."""
    pitch = w + pad
    lanes = (h + 2 * pad) * pitch + pad
    out = np.zeros((c, -(-lanes // 128) * 128))
    at = ((np.arange(h)[:, None] + pad) * pitch + np.arange(w) + pad).ravel()
    out[:, at] = storage.index((1, c, h, w)).reshape(c, -1)
    return out.reshape(-1, 128).astype(np.int64)


@pytest.mark.parametrize("pad", [1, 2])
def test_a_channel_major_map_converts_to_pixel_major_and_back(pad):
    relayouts = Relayouts(default_registry(), "fp32")
    shape, pixels, plane = (1, 20, 6, 10), _pixel_major(20, 6, 10), _plane(20, 6, 10, pad)
    for have, wanted, to_cm in ((plane, pixels, False), (pixels, plane, True)):
        found = relayouts.variant(shape, have, wanted)
        assert found is not None and found.match.op == "cm_tm_convert"
        assert found.case.params["to_cm"] is to_cm and found.case.params["pad"] == pad


def test_what_no_kernel_converts_has_no_variant():
    relayouts = Relayouts(default_registry(), "fp32")
    pixels = _pixel_major(20, 6, 10)
    shuffled = pixels[np.random.default_rng(0).permutation(60)]
    assert relayouts.variant((1, 20, 6, 10), pixels, shuffled) is None
    assert relayouts.variant((1, 20, 6, 10), pixels, pixels[:, ::-1]) is None  # lanes moved


@pytest.mark.parametrize(
    ("order", "start", "nest"),
    [
        (np.arange(30, 60), 30, (30,)),  # a slice further on
        (np.tile(np.arange(60), 2), 0, (2, 60)),  # a broadcast batch
        (np.arange(60).reshape(6, 10)[:, None].repeat(2, 1).repeat(2, 2).ravel(), 0, (6, 2, 10, 2)),
    ],
)
def test_rows_are_copied_from_further_on_and_more_than_once(order, start, nest):
    pixels = _pixel_major(20, 6, 10)
    found = Relayouts(default_registry(), "fp32").variant((1, 20, 6, 10), pixels, pixels[order])
    assert found is not None and found.match.op == "permute_rows"
    p = found.case.params
    assert p["start"] == start and p["source"] == 60
    counts = [p[k] for k in ("n0", "n1", "n2", "n3", "rows") if p[k] != 1]
    assert tuple(counts) == nest


class Patches(nn.Module):
    """A 1x1 convolution, MobileViT's 2x2 unfold, a LayerNorm over the
    channels read twice (once past a residual), the fold, a convolution."""

    def __init__(self, c: int = 144) -> None:
        super().__init__()
        self.into, self.norm = nn.Conv2d(8, c, 1), nn.LayerNorm(c)
        self.mlp, self.out = nn.Linear(c, c), nn.Conv2d(c, 8, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.into(x)
        _, c, h, w = y.shape
        y = y.reshape(c * h // 2, 2, w // 2, 2).transpose(1, 2)
        y = y.reshape(1, c, h * w // 4, 4).transpose(1, 3).reshape(4, -1, c)
        y = y + self.mlp(self.norm(y))
        y = y.contiguous().view(1, 4, -1, c).transpose(1, 3)
        y = y.reshape(c * h // 2, w // 2, 2, 2).transpose(1, 2).reshape(1, c, h, w)
        return self.out(y)


@pytest.fixture(scope="module")
def patches():
    torch.manual_seed(0)
    model, x = Patches().eval(), torch.randn(1, 8, 8, 12)
    return model, x, plan(capture(model, (x,)))


def test_an_unfold_and_a_fold_are_kernel_steps_and_run(patches):
    model, x, covered = patches
    assert covered.seams() == [] and covered.host_ops == []
    kernels = [s.kernel for s in covered.steps]
    # The LayerNorm and the residual read the same patches: one step unfolds them.
    assert kernels.count("permute_rows") == 2, kernels
    run = execute(covered, [x], check=True)
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    assert run.host_writes == 0
    with torch.no_grad():
        np.testing.assert_allclose(run.outputs[0], model(x).numpy(), atol=1e-4)


@pytest.fixture(scope="module")
def relaid(patches):
    """The graph with its conversions, the variants before and after them."""
    model, x, _ = patches
    registry = default_registry()
    graph = legalize(capture(model, (x,)), registry, "fp32")
    selection, relayouts = select(graph, registry, "fp32"), Relayouts(registry, "fp32")
    assigned = assign(graph, selection, relayouts)
    grown, _, chosen = insert(graph, selection, assigned, relayouts)
    check_relayouts(grown, assigned, chosen)
    return grown, assigned, chosen


def test_a_conversion_of_another_value_is_caught(relaid):
    """A reader handed another value's conversion."""
    grown, assigned, chosen = relaid
    first, second = sorted(set(chosen) - set(assigned))[:2]
    reader = next(n for n, v in chosen.items() if any(b.value == first for b in v.match.inputs))
    match = chosen[reader].match
    wrong = tuple(replace(b, value=second) if b.value == first else b for b in match.inputs)
    broken = {**chosen, reader: replace(chosen[reader], match=replace(match, inputs=wrong))}
    with pytest.raises(VerifyError, match=f"reads {second}, not"):
        check_relayouts(grown, assigned, broken)


def test_a_reader_given_another_view_is_caught(relaid):
    grown, assigned, chosen = relaid
    last, run = next((n, v) for n, v in chosen.items() if n in assigned)
    x, *rest = run.match.inputs
    match = replace(run.match, inputs=(replace(x, view=lambda a: x.view(a)[::-1]), *rest))
    with pytest.raises(VerifyError, match="is read by another view"):
        check_relayouts(grown, assigned, {**chosen, last: replace(run, match=match)})


def _exchanged(run):
    """``run``'s case with its two innermost loops exchanged: other rows moved."""
    p = run.case.params
    swapped = {**run.verdict.params, "n2": p["n3"], "n3": p["n2"], "s2": p["s3"], "s3": p["s2"]}
    return plan_case(run.verdict.kernel, swapped, "fp32")


def test_a_conversion_whose_loops_move_other_rows_is_caught(relaid):
    grown, assigned, chosen = relaid
    name = next(n for n, v in chosen.items() if v.match.op == "permute_rows")
    broken = {**chosen, name: replace(chosen[name], case=_exchanged(chosen[name]))}
    with pytest.raises(VerifyError, match="its parameters do not make the rows it writes"):
        check_relayouts(grown, assigned, broken)


def test_the_run_catches_a_conversion_that_moves_other_rows(patches):
    """Its golden holds (it is what those loops give): the identity does not."""
    _, x, covered = patches
    at, step = next((i, u) for i, u in enumerate(covered.units)
                    if isinstance(u, Step) and u.kernel == "permute_rows")  # fmt: skip
    p = step.case.params
    swapped = {**p, "n2": p["n3"], "n3": p["n2"], "s2": p["s3"], "s3": p["s2"]}
    units = list(covered.units)
    units[at] = replace(step, case=plan_case(step.manifest, swapped, "fp32"))
    run = execute(replace(covered, units=units), [x], check=True)
    (failed,) = [s for s in run.steps if not s.passed]
    assert failed.kernel == "permute_rows" and "elements are not" in failed.detail


@pytest.mark.parametrize("size", [192, 224])
def test_a_conversion_fits_the_banks(size):
    """The fast converter of a large map keeps more scratch rows than the
    banks hold: another one, or none, is used, and the plan is allocated."""
    stem = nn.Sequential(
        nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 32, 3, 1, 1, groups=32), nn.ReLU(),
        nn.Conv2d(32, 64, 1),
    )  # fmt: skip
    covered = plan(capture(stem.eval(), (torch.randn(1, 3, size, size),)))
    assert covered.host_ops == [] and covered.seams() == []
    allocate(covered)
