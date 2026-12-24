"""Random small graphs, a fixed seed each: planned (every pass verified), the
legalised graph's host evaluation held to torch eager in float64, and a few
run on the emulator against the same.

The generator draws from the op families the kernels cover: Linear with an
activation, residual adds, LayerNorm, RMSNorm, SwiGLU, softmax, a
concatenation, a row slice, a flip, a reshape, sums and differences, attention
(its product written out or not, K and V heads repeated), one or two outputs. Every value
is ``[rows, 128]``, so any op can read any value of the same shape.
"""

from __future__ import annotations

import random
import warnings
from collections.abc import Callable

import numpy as np
import pytest
import torch
from torch import nn

from ipu_compiler.capture import Graph, capture
from ipu_compiler.execute import execute
from ipu_compiler.host import host_eval
from ipu_compiler.planner import plan

warnings.filterwarnings("ignore")

FEATURES = 128
SEEDS = range(60)
#: Seeds also run on the emulator (each takes tens of seconds).
RUN_SEEDS = tuple(range(8))
ACTIVATIONS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "relu": torch.relu,
    "silu": nn.functional.silu,
    "gelu": nn.functional.gelu,
    "tanh": torch.tanh,
}


KINDS = (
    "lin", "lin_act", "ln", "rms", "add", "addres", "swiglu", "softmax", "cat", "slice", "flip",
    "reshape", "mulc", "divc", "sub", "alpha", "reluadd", "attn", "eager",
)  # fmt: skip


def _attention(q: torch.Tensor, kv: torch.Tensor, repeats: int, *, eager: bool) -> torch.Tensor:
    """Four heads of ``q`` over ``kv``, whose first ``4 / repeats`` heads are
    repeated for them."""
    split = lambda a: a.reshape(1, a.shape[0], 4, -1).transpose(1, 2)  # noqa: E731
    q, k = split(q), split(kv)[:, : 4 // repeats].repeat_interleave(repeats, 1)
    if eager:
        y = torch.softmax(q @ k.transpose(2, 3) / q.shape[-1] ** 0.5, -1) @ k
    else:
        y = nn.functional.scaled_dot_product_attention(q, k, k)
    return y.transpose(1, 2).reshape(-1, FEATURES)


class Random(nn.Module):
    """A random program over ``[rows, 128]`` values, drawn from ``seed``: each
    entry of :attr:`program` is ``(kind, input value, *operands)``."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        rnd = random.Random(seed)
        self.rows = rnd.choice([3, 4, 6])
        self.mods = nn.ModuleList()
        self.scale = nn.Parameter(1 + 0.1 * torch.randn(FEATURES))
        self.program: list[tuple] = []
        rows = [self.rows]  # the row count of each value; value 0 is the input
        for _ in range(rnd.randint(3, 8)):
            a = rnd.randrange(len(rows))
            kind = rnd.choice(KINDS if rows[a] > 1 else [k for k in KINDS if k != "slice"])
            same = [j for j in range(len(rows)) if rows[j] == rows[a]]
            entry = (kind, a, *self._operands(kind, rnd, rows[a], same))
            self.program.append(entry)
            rows.append(
                {"cat": 2 * rows[a], "slice": rows[a] - entry[2] if kind == "slice" else 0}.get(
                    kind, rows[a]
                )
            )
        self.outputs = [len(rows) - 1]
        if rnd.random() < 0.4:
            self.outputs.append(rnd.randrange(len(rows)))

    def _operands(self, kind: str, rnd: random.Random, rows: int, same: list[int]) -> tuple:
        """What ``kind`` reads besides its input: module indices, a second
        value, an activation or a cut."""
        linear = {
            "lin": 1,
            "lin_act": 1,
            "addres": 1,
            "swiglu": 2,
            "cat": 1,
            "attn": 1,
            "eager": 1,
        }.get(kind, 0)
        mods = [self._add(nn.Linear(FEATURES, FEATURES)) for _ in range(linear)]
        if kind == "ln":
            mods = [self._add(nn.LayerNorm(FEATURES))]
        extra: tuple = {
            "lin_act": (rnd.choice(sorted(ACTIVATIONS)),),
            "add": (rnd.choice(same),),
            **{k: (rnd.choice(same),) for k in ("addres", "sub", "alpha", "reluadd")},
            **{k: (rnd.choice((1, 2)),) for k in ("attn", "eager")},
            "cat": (rnd.choice(same),),
            "slice": (rnd.randint(1, max(rows - 1, 1)),),
        }.get(kind, ())
        return (*mods, *extra) if kind != "add" else extra

    def _add(self, module: nn.Module) -> int:
        self.mods.append(module)
        return len(self.mods) - 1

    def _op(self, kind: str, h: torch.Tensor, v: list[torch.Tensor], rest: tuple) -> torch.Tensor:
        m = self.mods
        table: dict[str, Callable[[], torch.Tensor]] = {
            "lin": lambda: m[rest[0]](h),
            "lin_act": lambda: ACTIVATIONS[rest[1]](m[rest[0]](h)),
            "ln": lambda: m[rest[0]](h),
            "rms": lambda: h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * self.scale,
            "add": lambda: h + v[rest[0]],
            "addres": lambda: m[rest[0]](h) + v[rest[1]],
            "swiglu": lambda: nn.functional.silu(m[rest[0]](h)) * m[rest[1]](h),
            "softmax": lambda: torch.softmax(h, -1),
            "cat": lambda: m[rest[0]](torch.cat([h, v[rest[1]]], 0)),
            "slice": lambda: h[rest[0] :],
            "flip": lambda: h.flip(0),
            "reshape": lambda: h.reshape(h.shape[0], 2, FEATURES // 2).reshape(-1, FEATURES),
            "mulc": lambda: h * 0.5,
            "divc": lambda: h / 3,
            "sub": lambda: h - v[rest[0]],
            "alpha": lambda: torch.add(h, v[rest[0]], alpha=0.25),
            "reluadd": lambda: torch.relu(h + v[rest[0]]),
            "attn": lambda: _attention(m[rest[0]](h), h, rest[1], eager=False),
            "eager": lambda: _attention(m[rest[0]](h), h, rest[1], eager=True),
        }
        return table[kind]()

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        v = [x]
        for kind, a, *rest in self.program:
            v.append(self._op(kind, v[a], v, tuple(rest)))
        outs = tuple(v[i] for i in self.outputs)
        return outs if len(outs) > 1 else outs[0]


def host_run(graph: Graph, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
    """``graph`` evaluated node by node on the host (what the host ops run)."""
    values = {n: torch.from_numpy(v.data) for n, v in graph.values.items() if v.data is not None}
    values.update({n: t.double() for n, t in zip(graph.inputs, inputs, strict=True)})
    for node in graph.nodes:
        values[node.out] = host_eval(node, values)
    return [values[o] for o in graph.outputs]


def build(seed: int) -> tuple[Random, torch.Tensor]:
    torch.manual_seed(seed)
    model = Random(seed).eval()
    return model, torch.randn(model.rows, FEATURES)


def eager(model: Random, x: torch.Tensor) -> list[np.ndarray]:
    out = model.double()(x.double())
    return [o.detach().numpy() for o in (out if isinstance(out, tuple) else (out,))]


@pytest.mark.parametrize("seed", SEEDS)
def test_the_plan_verifies_and_its_graph_matches_torch(seed):
    model, x = build(seed)
    covered = plan(capture(model, (x,)), verify=True)
    want = eager(model, x)
    got = [t.numpy() for t in host_run(covered.graph, [x])]
    assert len(got) == len(want)
    for g, w in zip(got, want, strict=True):
        np.testing.assert_allclose(g, w, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("seed", RUN_SEEDS)
def test_the_random_graph_runs_on_the_emulator_and_matches_torch(seed):
    model, x = build(seed)
    covered = plan(capture(model, (x,)))
    run = execute(covered, [x], check=True)
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    want = eager(model, x)
    assert len(run.outputs) == len(want)
    for g, w in zip(run.outputs, want, strict=True):
        np.testing.assert_allclose(g, w, rtol=1e-4, atol=1e-4)
