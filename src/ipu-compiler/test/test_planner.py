"""The planner's rules on small modules: fusion fallback, why an op lands on
the host, which index ops are free (each case a few ops, captured in
milliseconds)."""

from __future__ import annotations

import time
import warnings
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from ipu_compiler.capture import capture
from ipu_compiler.patterns import preserved
from ipu_compiler.patterns.core import candidates
from ipu_compiler.patterns.rope import rope
from ipu_compiler.planner import Elided, plan
from ipu_compiler.rewrite import legalize
from ipu_harness.registry import default_registry

warnings.filterwarnings("ignore")


class Refusing:
    """The default registry, refusing the queries ``when`` names."""

    def __init__(self, when: Any) -> None:
        self.inner, self.when = default_registry(), when

    def resolve(self, op: str, **query: Any) -> Any:
        if self.when(op, query):
            return SimpleNamespace(supported=False, reason="refused by the test")
        return self.inner.resolve(op, **query)

    def accepting(self, op: str, **query: Any) -> tuple[Any, ...]:
        return () if self.when(op, query) else self.inner.accepting(op, **query)


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a, self.b = nn.Linear(128, 128), nn.Linear(128, 128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(nn.functional.mish(self.a(x)))


def test_a_refused_fusion_falls_back_and_the_freed_op_is_fused_elsewhere():
    graph = capture(MLP(), (torch.randn(1, 128),))
    fused = plan(graph)
    assert [s.match.label for s in fused.steps] == [
        "Linear 128->128 -> Mish",
        "Linear 128->128",  # gemv_act: 140 cycles, gemm_tm 141
    ]

    no_act_out = Refusing(lambda op, q: q.get("act_out", 0) != 0)
    fallback = plan(graph, registry=no_act_out)  # type: ignore[arg-type]
    assert [s.match.label for s in fallback.steps] == [
        "Linear 128->128",
        "Mish -> Linear 128->128",
    ]
    assert not fallback.host_ops


def test_every_refused_candidate_is_named_in_the_host_op():
    graph = capture(MLP(), (torch.randn(1, 128),))
    covered = plan(graph, registry=Refusing(lambda op, q: True))  # type: ignore[arg-type]
    kinds = {u.node.op: u.kind for u in covered.host_ops}
    assert kinds["aten.linear.default"] == "refused"
    linear = next(u for u in covered.host_ops if u.node.op == "aten.linear.default")
    assert "Linear 128->128 -> Mish: refused by the test" in linear.reason
    assert "Linear 128->128: refused by the test" in linear.reason


def test_a_pattern_reject_gives_its_reason():
    covered = plan(capture(nn.Conv3d(4, 8, 3), (torch.randn(1, 4, 8, 8, 8),)))
    (conv,) = covered.host_ops
    assert conv.kind == "rejected"
    assert "conv1d: 3-d convolution" in conv.reason  # every pattern anchored there says why
    assert "conv2d: 3-d convolution" in conv.reason


class ConvThenSelect(nn.Module):
    def __init__(self, index: tuple[Any, ...]) -> None:
        super().__init__()
        self.conv, self.index = nn.Conv1d(128, 128, 3, padding=1), index

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)[self.index]


def test_a_time_step_of_a_time_major_output_is_one_row_no_kernel():
    covered = plan(capture(ConvThenSelect((0, slice(None), 0)), (torch.randn(1, 128, 8),)))
    assert not covered.host_ops
    assert any(isinstance(u, Elided) and u.on == "ipu" for u in covered.units)


def test_a_channel_of_a_time_major_output_moves_data():
    covered = plan(capture(ConvThenSelect((0, 0, slice(None))), (torch.randn(1, 128, 8),)))
    (select,) = covered.host_ops
    assert select.kind == "moves_data"


@pytest.mark.parametrize("op", ["linear", "group_norm", "mish"])
def test_capture_keeps_whole_what_a_pattern_anchors_or_fuses(op):
    assert getattr(torch.ops.aten, op).default in preserved()


class DropoutResidual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc, self.drop = nn.Linear(128, 128), nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.fc(x)).clone()


def test_identity_ops_are_removed_so_a_residual_still_fuses():
    graph = capture(DropoutResidual(), (torch.randn(4, 128),))
    assert not any(n.op == "aten.clone.default" for n in graph.nodes)
    assert [s.match.op for s in plan(graph).steps] == ["linear_tm"]


class Fn(nn.Module):
    """``f(self, x)`` with the given submodules."""

    def __init__(self, f: Any, **mods: nn.Module) -> None:
        super().__init__()
        self.f = f
        for name, mod in mods.items():
            setattr(self, name, mod)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.f(self, x)


def _host(module: nn.Module, x: torch.Tensor) -> dict[str, str]:
    return {u.node.op: u.kind for u in plan(capture(module, (x,))).host_ops}


@pytest.mark.parametrize(
    "pool", [dict(kernel_size=3, stride=2, padding=1, dilation=2),
             dict(kernel_size=3, stride=2, padding=1, ceil_mode=True)])  # fmt: skip
def test_a_max_pool_with_dilation_or_ceil_mode_is_no_kernel(pool):
    module = Fn(lambda s, x: nn.functional.max_pool2d(x, **pool))
    host = _host(module, torch.randn(1, 8, 9, 9))
    assert host["aten.max_pool2d_with_indices.default"] == "rejected"


def test_a_tanh_gelu_is_not_fused_into_a_norm():
    gn = nn.GroupNorm(8, 32)
    module = Fn(lambda s, x: nn.functional.gelu(s.gn(x), approximate="tanh"), gn=gn)
    covered = plan(capture(module, (torch.randn(1, 32, 16),)))
    assert covered.steps[0].match.params["act"] == 0
    assert [s.kernel for s in covered.steps[1:]] == ["affine_act_rows"]


def test_film_with_an_alpha_is_not_fused():
    gn, scale, bias = nn.GroupNorm(8, 32), torch.randn(1, 32, 1), torch.randn(1, 32, 1)

    def f(s: Any, x: torch.Tensor) -> torch.Tensor:
        return torch.add(scale * nn.functional.mish(s.gn(x)), bias, alpha=2)

    covered = plan(capture(Fn(f, gn=gn), (torch.randn(1, 32, 16),)))
    assert not covered.steps[0].match.params["film"]


def test_a_concat_of_one_value_twice_copies_it_twice():
    def f(s: Any, x: torch.Tensor) -> torch.Tensor:
        h = s.a(x)
        return s.b(torch.cat([h, h], 0))

    module = Fn(f, a=nn.Linear(128, 128), b=nn.Linear(128, 128))
    covered = plan(capture(module, (torch.randn(4, 128),)))
    assert covered.host_ops == []
    assert [s.kernel == "concat_rows" for s in covered.steps] == [False, True, False]


def test_an_input_and_its_alias_are_both_read_in_place():
    def f(s: Any, x: torch.Tensor) -> torch.Tensor:
        h = s.a(x)
        return s.b(h) + h.unsqueeze(0).squeeze(0)

    covered = plan(
        capture(Fn(f, a=nn.Linear(128, 128), b=nn.Linear(128, 128)), (torch.randn(8, 128),))
    )
    edges = {e.tensor: e for e in covered.steps[-1].inputs}
    assert edges["x"].kind == edges["r"].kind == "resident"
    assert covered.placed[edges["x"].value].buffer == covered.placed[edges["r"].value].buffer


# --- the argument contract -------------------------------------------------------------


def test_an_unread_argument_off_its_default_is_named_as_the_reason():
    module = Fn(lambda s, x: nn.functional.max_pool2d(x, 3, 2, 1, ceil_mode=True))
    (pool,) = plan(capture(module, (torch.randn(1, 8, 9, 9),))).host_ops
    assert pool.kind == "rejected" and "ceil_mode=True is not read" in pool.reason


def test_a_pattern_that_does_not_read_alpha_leaves_the_add_to_one_that_does():
    module = Fn(lambda s, x: torch.add(s.a(x), x, alpha=2), a=nn.Linear(128, 128))
    linear, add = plan(capture(module, (torch.randn(2, 4, 128),))).steps
    assert linear.match.params["has_residual"] is False
    gate = next(b for b in add.match.inputs if b.tensor == "gate")
    assert (
        add.kernel == "gated_residual_rows" and gate.const is not None and (gate.const == 2).all()
    )


def test_an_argument_at_its_default_needs_no_read():
    # max_pool2d leaves dilation and ceil_mode out of its reads: at 1 and False it fuses.
    module = Fn(lambda s, x: nn.functional.max_pool2d(x, 3, 2, 1))
    covered = plan(capture(module, (torch.randn(1, 8, 9, 9),)))
    assert [s.kernel for s in covered.steps] == ["maxpool2d_tm_ct"]


@pytest.mark.parametrize(
    ("reads", "error"),
    [
        ({"aten.relu.default": ()}, "have no default"),
        ({"aten.relu.default": ("self", "inplace")}, "has no argument"),
        ({"aten.gelu.default": ("self",)}, "anchor aten.relu.default has no reads"),
    ],
)
def test_a_pattern_must_declare_its_reads_against_the_schema(reads, error):
    from ipu_compiler.patterns.core import pattern

    with pytest.raises(ValueError, match=error):
        pattern("test", ["aten.relu.default"], reads=reads)


def test_a_pattern_covering_an_op_it_declares_no_reads_for_is_an_error():
    from ipu_compiler.patterns.core import PATTERNS, Match, Pattern

    def build(graph: Any, node: Any) -> list[Match]:
        relu = graph.users(node.out)[0]
        return [Match("test", {}, (node.name, relu.name), (), (), "test")]

    module = Fn(lambda s, x: torch.relu(torch.tanh(x)))
    graph = capture(module, (torch.randn(4, 128),))
    rogue = Pattern(
        "test", ("aten.tanh.default",), {"aten.tanh.default": frozenset({"self"})}, build
    )
    PATTERNS.append(rogue)
    try:
        with pytest.raises(ValueError, match="covers aten.relu.default"):
            candidates(graph, graph.nodes[0])
    finally:
        PATTERNS.remove(rogue)


class SwiGLU(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate, self.up = nn.Linear(128, 256, bias=False), nn.Linear(128, 256, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.silu(self.gate(x)) * self.up(x)


def test_a_gate_is_fused_once_whichever_kernel_takes_its_activation():
    """The gate Linear fuses the SiLU and a bare product follows, or the
    Linear is bare and ``swiglu_gate`` computes ``silu(g) * u``: three steps."""
    covered = plan(capture(SwiGLU(), (torch.randn(1, 4, 128),)))
    assert [s.match.op for s in covered.steps[:2]] == ["linear_tm"] * 2
    assert [s.kernel for s in covered.steps[2:]] == ["swiglu_gate"]
    assert not covered.host_ops and not covered.seams()
    in_linear = [s.case.params["act_out"] != 0 for s in covered.steps[:2]]
    assert sum(in_linear) + (covered.steps[2].case.params["gate"] != 0) == 1


class Rope(nn.Module):
    """RoPE on a [1, H, L, D] input with tables given at run time."""

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        return x * cos + rotated * sin


def test_rope_takes_one_angle_a_pair_only_when_the_halves_are_equal():
    """Tables given at run time: nothing says their halves are equal, so only
    rope_tm (each lane's value) is offered; rope (one a pair) says why not."""
    x, t = torch.randn(1, 2, 5, 32), torch.randn(1, 1, 5, 32)
    graph = legalize(capture(Rope(), (x, t, t)), default_registry(), "fp32")
    (add,) = [n for n in graph.nodes if n.op == "aten.add.Tensor"]
    assert "halves are not equal" in rope(graph, add).reason
    (step,) = plan(graph).steps
    assert step.kernel == "rope_tm" and step.alternatives == ()


def test_a_weight_computed_from_parameters_is_folded_before_the_rules_look():
    """``weight_norm``'s patch convolution: its weight is a constant only once
    folded, and only then does patchify make it a Linear."""
    torch.manual_seed(0)
    conv = nn.utils.parametrizations.weight_norm(nn.Conv2d(3, 16, 16, 16))
    covered = plan(capture(conv.eval(), (torch.randn(1, 3, 32, 32),)))
    assert [s.match.op for s in covered.steps] == ["linear_tm"] and covered.host_ops == []


class _MLP(nn.Module):
    """ReLU between Linears: each ReLU is offered to the Linear before it and
    the one after (``linear_act``), so the whole chain is one group of
    overlapping options."""

    def __init__(self, layers: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(8, 8) for _ in range(layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = torch.relu(layer(x))
        return x


def test_a_deep_chain_of_overlapping_options_is_packed_fast():
    """16 layers once took 7 minutes (branch and bound on a sum of weights
    that never pruned); the packing is exact and grows with the chain."""
    start = time.perf_counter()
    covered = plan(capture(_MLP(48).eval(), (torch.randn(2, 8),)))
    assert time.perf_counter() - start < 60
    assert covered.host_ops == []
    assert len(covered.steps) == 48


def test_no_candidate_covers_a_node_left_out():
    """What the host prepares from a position stays out of a kernel's step; the
    step without it is still offered."""
    graph = capture(
        torch.nn.Sequential(torch.nn.ReLU(), torch.nn.Linear(8, 8)), (torch.randn(1, 8),)
    )
    act, linear = graph.nodes
    fused, alone = candidates(graph, linear), candidates(graph, linear, without={act.name})
    assert isinstance(fused, list) and isinstance(alone, list)
    assert any(act.name in m.nodes for m in fused)
    assert alone and not any(act.name in m.nodes for m in alone)
