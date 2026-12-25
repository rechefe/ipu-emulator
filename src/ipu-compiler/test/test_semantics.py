"""Torch semantics the compiler must keep, each once given a wrong answer
silently: attention whose K and V are broadcast over the batch, a bool mask
buffer, an input written in place (and returned, or read after), a random
op, one made in float32; and what the executor checks
(the rows a step reads in place, a step that does not halt)."""

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from ipu_compiler import execute as execute_module
from ipu_compiler.capture import capture
from ipu_compiler.execute import execute
from ipu_compiler.host import host_eval
from ipu_compiler.planner import fold_constants, plan
from ipu_compiler.rewrite import legalize
from ipu_harness.registry import default_registry

warnings.filterwarnings("ignore")


def _on_host(graph, inputs):
    """The graph's outputs computed on the host, node by node."""
    values = {
        n: t.double() if t.is_floating_point() else t
        for n, t in zip(graph.inputs, inputs, strict=True)
    }
    for name, value in graph.values.items():
        if value.data is not None:
            values[name] = torch.from_numpy(value.data)
    for node in graph.nodes:
        values[node.out] = host_eval(node, values)
    return [values[name].numpy() for name in graph.outputs]


class BroadcastKV(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v)


def test_attention_with_kv_broadcast_over_the_batch_is_not_folded_into_heads():
    torch.manual_seed(0)
    q, k, v = torch.randn(2, 2, 8, 32), torch.randn(1, 2, 8, 32), torch.randn(1, 2, 8, 32)
    model = BroadcastKV()
    covered = plan(capture(model, (q, k, v)))
    assert all(s.match.op != "attn_v_hd" for s in covered.steps)
    run = execute(covered, [q, k, v], check=True)
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    want = model(q.double(), k.double(), v.double()).numpy()
    np.testing.assert_allclose(run.outputs[0], want, rtol=1e-5, atol=1e-6)


class MaskBuffer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("m", torch.ones(8, 8).tril().bool())

    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=self.m)


class MaskBuilt(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=torch.ones(8, 8).tril().bool())


def test_a_bool_mask_stays_a_mask():
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, 8, 32) for _ in range(3))
    for model in (MaskBuffer(), MaskBuilt()):
        graph = legalize(fold_constants(capture(model, (q, k, v)))[0], default_registry(), "fp32")
        want = model(q.double(), k.double(), v.double()).numpy()
        np.testing.assert_allclose(_on_host(graph, [q, k, v])[0], want, rtol=1e-6, atol=1e-7)


class Mutates(nn.Module):
    def forward(self, a):
        a.add_(1)
        return a * 2


def test_an_input_written_in_place_is_no_output():
    x = torch.randn(4, 128)
    graph = capture(Mutates(), (x.clone(),))
    assert len(graph.outputs) == 1
    assert list(graph.mutated) == graph.inputs
    run = execute(plan(graph), [x.clone()], check=True)
    np.testing.assert_allclose(run.outputs[0], ((x + 1) * 2).numpy(), rtol=1e-6)
    np.testing.assert_allclose(run.mutated[graph.inputs[0]], (x + 1).numpy(), rtol=1e-6)


class MutatesAndReturns(nn.Module):
    def forward(self, a):
        a.mul_(2)
        return a + 1, a


def test_an_input_written_in_place_and_returned_is_both():
    x = torch.randn(4, 128)
    graph = capture(MutatesAndReturns(), (x.clone(),))
    assert len(graph.outputs) == 2 and graph.mutated == {graph.inputs[0]: graph.outputs[1]}
    run = execute(plan(graph), [x.clone()], check=True)
    np.testing.assert_allclose(run.outputs[0], (x * 2 + 1).numpy(), rtol=1e-6)
    np.testing.assert_allclose(run.outputs[1], (x * 2).numpy(), rtol=1e-6)
    np.testing.assert_allclose(run.mutated[graph.inputs[0]], (x * 2).numpy(), rtol=1e-6)


class WrittenThenRead(nn.Module):
    """The input's new value is computed by a kernel and read by the next:
    its rows must outlive every later step."""

    def __init__(self) -> None:
        super().__init__()
        self.f = nn.ModuleList(nn.Linear(128, 128) for _ in range(4))

    def forward(self, a):
        a.add_(self.f[0](a))
        return self.f[3](self.f[2](self.f[1](a)))


def test_an_input_written_in_place_keeps_its_rows_to_the_end():
    torch.manual_seed(0)
    model, x = WrittenThenRead().eval(), torch.randn(4, 128)
    graph = capture(model, (x.clone(),))
    covered = plan(graph)
    written = covered.placed[graph.mutated[graph.inputs[0]]].buffer
    assert covered.lifetimes()[written].last == len(covered.units)
    run = execute(covered, [x.clone()], check=True)
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    with torch.no_grad():
        new = x + model.f[0](x)
        want = model.f[3](model.f[2](model.f[1](new)))
    np.testing.assert_allclose(run.mutated[graph.inputs[0]], new.numpy(), atol=1e-5)
    np.testing.assert_allclose(run.outputs[0], want.numpy(), atol=1e-5)


class ViewedTwice(nn.Module):
    """A value and a view of it read by one step: one buffer, two tables."""

    def __init__(self) -> None:
        super().__init__()
        self.a, self.b = nn.Linear(128, 128), nn.Linear(128, 128)

    def forward(self, x):
        h = self.a(x)
        return self.b(h + h.view(2, 2, 128).view(4, 128))


def test_a_value_and_its_view_read_by_one_step_pass_the_table_check():
    torch.manual_seed(0)
    model, x = ViewedTwice(), torch.randn(4, 128)
    run = execute(plan(capture(model, (x,))), [x], check=True)
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    with torch.no_grad():
        np.testing.assert_allclose(run.outputs[0], model(x).numpy(), atol=1e-5)


class Float32Draw(nn.Module):
    def forward(self, x):
        return torch.bmm(x, torch.randn(2, 5, 3))


def test_a_tensor_made_in_float32_on_the_host_mixes_with_float64_values():
    x = torch.randn(2, 4, 5)
    run = execute(plan(capture(Float32Draw(), (x,))), [x], check=True)
    assert run.outputs[0].dtype == np.float64 and run.outputs[0].shape == (2, 4, 3)


class Noise(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(128, 128)

    def forward(self, x):
        return self.fc(x + torch.randn(4, 128))


def test_a_random_op_draws_on_every_run():
    x = torch.randn(4, 128)
    covered = plan(capture(Noise(), (x,)))
    assert not any("rand" in n.op for n in covered.folded)
    first = execute(covered, [x], check=True)
    second = execute(covered, [x], check=True)
    assert first.passed and second.passed, [s.detail for s in first.steps + second.steps]
    assert not np.allclose(first.outputs[0], second.outputs[0])


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a, self.b = nn.Linear(128, 128), nn.Linear(128, 128)

    def forward(self, x):
        return self.b(torch.relu(self.a(x)))


@pytest.mark.parametrize("scale", [1.0, 1e-3])
def test_rows_read_in_place_are_checked_exactly(scale):
    """A layout proof that is wrong (the plan says the hand-over's rows are in
    the reverse order) fails the step that reads them, though each kernel's
    own golden holds: at any magnitude (the check is bit for bit)."""
    torch.manual_seed(0)
    model, x = MLP(), torch.randn(4, 128)
    with torch.no_grad():
        model.a.weight.mul_(scale)
        model.a.bias.mul_(scale)
    covered = plan(capture(model, (x,)))
    value = covered.steps[1].inputs[0].value
    at = covered.placed[value]
    covered.placed[value] = replace(at, storage=at.storage[::-1].copy())
    run = execute(covered, [x], check=True)
    assert not run.passed
    assert any("read in place is not what wrote" in s.detail for s in run.steps)


def test_a_step_that_does_not_halt_ends_the_run(monkeypatch):
    x = torch.randn(4, 128)
    covered = plan(capture(MLP(), (x,)))
    monkeypatch.setattr(execute_module, "cycle_limit", lambda step: 5)
    run = execute(covered, [x], check=True)
    assert len(run.steps) == 1 and not run.steps[0].halted and not run.passed
