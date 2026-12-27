"""Graph files: weightless on disk, the same plan after a round trip."""

from __future__ import annotations

import warnings
from collections import Counter

import torch
from torch import nn

from ipu_compiler import archive
from ipu_compiler.capture import capture, from_program
from ipu_compiler.planner import plan

warnings.filterwarnings("ignore")


class Tagged(nn.Module):
    """A big weight, a small constant buffer and an integer input."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(256, 256)
        self.register_buffer("table", torch.arange(8, dtype=torch.float32))

    def forward(self, x: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        return nn.functional.mish(self.lin(x)) + self.table[i].sum()


def _save(tmp_path):
    torch.manual_seed(0)
    module = Tagged()
    inputs = (torch.randn(1, 256), torch.tensor([1, 2]))
    path = tmp_path / "tagged.pt2"
    archive.save(module, inputs, path, provenance={"model": "tagged"})
    return module, inputs, path


def test_weights_are_not_written_but_small_constants_and_indices_are(tmp_path):
    _, _, path = _save(tmp_path)
    assert path.stat().st_size < 64 * 1024  # the 256x256 weight alone is 256 KiB
    loaded = archive.load(path)
    assert loaded.provenance["model"] == "tagged"
    assert {"lin.weight", "lin.bias"} <= loaded.drawn
    assert torch.equal(loaded.program.state_dict["table"], torch.arange(8, dtype=torch.float32))
    assert loaded.inputs[1].tolist() == [1, 2]


class Masked(nn.Module):
    """A boolean mask and an index table, both bigger than ``keep``."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mask", torch.ones(80, 80).tril().bool())
        self.register_buffer("idx", torch.arange(5000))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.masked_fill(~self.mask, 0.0) + self.idx[:80].double().sum()


def test_a_big_mask_or_index_table_keeps_its_values(tmp_path):
    module, path = Masked(), tmp_path / "masked.pt2"
    archive.save(module, (torch.randn(80, 80),), path)
    loaded = archive.load(path)
    assert loaded.drawn == {"input0"}
    assert torch.equal(loaded.program.state_dict["mask"], module.mask)
    assert torch.equal(loaded.program.state_dict["idx"], module.idx)
    (out,) = archive.reference(loaded)
    torch.testing.assert_close(out, module(loaded.inputs[0].double()))


class Upcast(nn.Module):
    """Hugging Face's softmax and tables: a cast to a type by name, checked."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.softmax(x, -1, dtype=torch.float32).to(x.dtype)
        return y * torch.full((4,), 0.1, dtype=torch.float32)


def test_a_cast_by_name_is_float64_in_the_reference(tmp_path):
    path = tmp_path / "upcast.pt2"
    archive.save(Upcast(), (torch.randn(3, 4),), path)
    loaded = archive.load(path)
    (out,) = archive.reference(loaded)
    want = torch.softmax(loaded.inputs[0].double(), -1) * 0.1
    assert out.dtype == torch.float64
    torch.testing.assert_close(out, want, rtol=1e-12, atol=0)


def test_drawn_values_are_the_same_on_every_load(tmp_path):
    _, _, path = _save(tmp_path)
    a, b = archive.load(path), archive.load(path)
    assert torch.equal(a.program.state_dict["lin.weight"], b.program.state_dict["lin.weight"])
    assert not torch.equal(
        a.program.state_dict["lin.weight"],
        archive.load(path, seed=1).program.state_dict["lin.weight"],
    )


def test_a_loaded_graph_plans_like_the_module(tmp_path):
    module, inputs, path = _save(tmp_path)
    loaded = archive.load(path)
    direct, via_file = plan(capture(module, inputs)), plan(from_program(loaded.program))
    assert Counter(s.kernel for s in via_file.steps) == Counter(s.kernel for s in direct.steps)
    assert via_file.gaps() == direct.gaps()


def test_the_reference_runs_the_drawn_weights_in_float64(tmp_path):
    _, _, path = _save(tmp_path)
    loaded = archive.load(path)
    (out,) = archive.reference(loaded)
    assert out.dtype == torch.float64 and out.shape == (1, 256)


def test_without_weights_a_program_plans_the_same_and_keeps_its_constants(tmp_path):
    _, _, path = _save(tmp_path)
    loaded = archive.load(path, weights=False)
    state = loaded.program.state_dict
    assert torch.equal(state["table"], torch.arange(8, dtype=torch.float32))
    assert state["lin.weight"].shape == (256, 256)
    graph = from_program(loaded.program)
    weight = next(v.data for v in graph.values.values() if v.shape == (256, 256))
    assert not any(weight.strides)  # one number: no memory for the weight
    drawn = plan(from_program(archive.load(path).program))
    assert [s.kernel for s in plan(graph).steps] == [s.kernel for s in drawn.steps]
