"""Capture a torch module as a graph of ATen ops (the compiler's input).

``torch.export`` then ``run_decompositions`` to Core ATen, except the ops a
pattern anchors on or fuses (:func:`ipu_compiler.patterns.preserved`): those
are what kernels implement whole (``aten.mish`` is a kernel's activation, not
six Core ATen ops; ``aten.linear`` is ``gemv_act``, not a permute and an
``addmm``), the way ExecuTorch keeps a backend's ops.

The result is a :class:`Graph`: every tensor a :class:`Value` (a user input,
a parameter or buffer with its data, a constant, or a node's result) and every
op a :class:`Node`, in the exported program's (topological) order.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, cast

import numpy as np
import torch
from torch.export import ExportedProgram
from torch.export.graph_signature import InputKind, OutputKind

__all__ = [
    "IDENTITY_OPS", "Graph", "Node", "Value", "as_data", "capture", "from_program", "schema",
]  # fmt: skip

#: Ops whose result is their first argument's value: removed at capture.
IDENTITY_OPS = frozenset(
    {
        torch.ops.aten.clone.default,
        torch.ops.aten.alias.default,
        torch.ops.aten.detach.default,
        torch.ops.aten.lift_fresh_copy.default,
    }
)

Kind = Literal["input", "param", "const", "node"]


@dataclass(frozen=True)
class Value:
    """One tensor of the graph.

    Attributes:
        name: Its name (the exported node's).
        shape: Its shape.
        kind: ``input`` (the caller's), ``param`` (a weight or buffer, with
            ``data``), ``const`` (a lifted constant, with ``data``) or ``node``
            (an op's result).
        data: A parameter's or constant's values.
        target: A parameter's name in the module (``down_modules.0.0...``).
        dtype: Its element type (``torch.bool`` for a mask): only a floating
            one is ever a kernel's.
    """

    name: str
    shape: tuple[int, ...]
    kind: Kind
    data: np.ndarray | None = field(default=None, compare=False, repr=False)
    target: str = ""
    dtype: torch.dtype = torch.float32

    @property
    def floating(self) -> bool:
        return self.dtype.is_floating_point

    @property
    def numel(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64))


@dataclass(frozen=True)
class Node:
    """One op: ``out = op(*args)``.

    Attributes:
        name: Its result's name.
        op: The op's name (``aten.convolution.default``).
        target: The callable (an ``OpOverload``): what the host runs.
        args: Its arguments, a :class:`Value`'s name where the op takes a
            tensor (as :meth:`Graph.inputs` lists them), else the literal.
        out: Its result's :class:`Value` name.
        kwargs: Its keyword arguments (literals: ``dtype``, ``device``).
        scope: The module path that made it (``down_modules.0.0.blocks.0``).
        item: For an op returning several tensors, the one this node is
            (``getitem`` folded in: one node a used result); ``None`` else.
    """

    name: str
    op: str
    target: Callable[..., Any]
    args: tuple[Any, ...]
    out: str
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    scope: str = ""
    item: int | None = None

    @property
    def reads(self) -> list[str]:
        """The values it reads: every tensor among its arguments, positional
        then keyword."""
        return tensor_args(self.args) + tensor_args(list(self.kwargs.values()))

    def reading(self, instead: Mapping[str, str]) -> Node:
        """It, reading ``instead[value]`` for each value named there."""

        def new(a: Any) -> Any:
            if isinstance(a, _Ref):
                return ref(instead.get(a.name, a.name))
            return type(a)(new(x) for x in a) if isinstance(a, list | tuple) else a

        if not instead.keys() & set(self.reads):
            return self
        return replace(
            self, args=new(self.args), kwargs={k: new(v) for k, v in self.kwargs.items()}
        )

    def arguments(self) -> dict[str, Any]:
        """Every argument by its name in the op's schema, defaults filled in
        (``max_pool2d_with_indices``'s ``ceil_mode`` is ``False`` when the
        call leaves it out)."""
        out: dict[str, Any] = {}
        for i, arg in enumerate(schema(self.target).arguments):
            if not arg.kwarg_only and i < len(self.args):
                out[arg.name] = self.args[i]
            elif arg.name in self.kwargs:
                out[arg.name] = self.kwargs[arg.name]
            elif arg.has_default_value():
                out[arg.name] = arg.default_value
            else:
                raise ValueError(f"{self.name}: {self.op} is called without {arg.name}")
        return out


def schema(target: Callable[..., Any]) -> Any:
    """An ATen op's schema (``torch.FunctionSchema``)."""
    return target._schema  # type: ignore[attr-defined]


@dataclass
class Graph:
    """The captured program.

    Attributes:
        values: Every tensor, by name.
        nodes: Every op, in order.
        inputs: The caller's inputs, in order.
        outputs: What the module returns, in order.
        program: The exported program.
        mutated: The inputs the module writes in place (``x.add_(1)``): each
            input's new value, by the input's name. Not among ``outputs``:
            the caller applies it to its own tensor. A buffer the module
            writes is one too, beside :attr:`inputs`.
        initial: The buffers the module writes, each an ``input`` value no
            caller passes (:attr:`Value.target` is its name in the module):
            what it held at capture, the state before the first call.
        shared: The inputs and buffers this module only reads and another
            plan's module writes from call to call
            (:func:`ipu_compiler.caches.shared`): the rows that plan keeps each
            in, ``None`` for one its host keeps. A buffer among them is in
            :attr:`initial` too.
    """

    values: dict[str, Value]
    nodes: list[Node]
    inputs: list[str]
    outputs: list[str]
    program: ExportedProgram = field(repr=False)
    mutated: dict[str, str] = field(default_factory=dict)
    initial: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    shared: dict[str, np.ndarray | None] = field(default_factory=dict, repr=False)

    @property
    def given(self) -> set[str]:
        """The values no node makes and no constant is: the caller's inputs
        and the module's state."""
        return {*self.inputs, *self.initial}

    def node(self, name: str) -> Node:
        return self._by_name[name]

    def producer(self, value: str) -> Node | None:
        return self._by_name.get(value)

    def users(self, value: str) -> list[Node]:
        """The nodes reading ``value``, in order."""
        return self._users.get(value, [])

    @property
    def results(self) -> set[str]:
        """The values the caller sees: the outputs and each mutated input's
        new value."""
        return {*self.outputs, *self.mutated.values()}

    def is_result(self, value: str) -> bool:
        return value in self.results

    def pruned(self) -> Graph:
        """The graph without the nodes and constants no result needs."""
        live = self.results
        nodes: list[Node] = []
        for node in reversed(self.nodes):
            if node.out in live:
                nodes.append(node)
                live.update(node.reads)
        live |= self.given
        values = {name: v for name, v in self.values.items() if name in live}
        return replace(self, values=values, nodes=nodes[::-1])

    def __post_init__(self) -> None:
        self._by_name = {n.name: n for n in self.nodes}
        self._users: dict[str, list[Node]] = {}
        for node in self.nodes:
            for name in node.reads:
                self._users.setdefault(name, []).append(node)


def tensor_args(args: Sequence[Any]) -> list[str]:
    """The value names among ``args`` (tensor lists flattened), in order."""
    out: list[str] = []
    for a in args:
        if isinstance(a, _Ref):
            out.append(a.name)
        elif isinstance(a, list | tuple):
            out.extend(tensor_args(a))
    return out


class _Ref(str):
    """A value name in a node's arguments (a ``str``, told apart from literals)."""

    __slots__ = ()

    @property
    def name(self) -> str:
        return str(self)


def ref(name: str) -> _Ref:
    return _Ref(name)


def _shape(node: torch.fx.Node) -> tuple[int, ...]:
    val = node.meta.get("val")
    return tuple(int(d) for d in val.shape) if val is not None and hasattr(val, "shape") else ()


def as_data(tensor: torch.Tensor) -> np.ndarray:
    """``tensor``'s values as stored data: a floating tensor in float64 (the
    host's precision), any other (a bool mask, integer indices) in its own
    dtype, so a mask stays a mask. One number seen at a shape
    (:func:`ipu_compiler.archive.load` without weights) stays one number."""
    tensor = tensor.detach()
    if tensor.dim() and tensor.numel() and not any(tensor.stride()):
        return np.broadcast_to(as_data(tensor[(0,) * tensor.dim()]), tuple(tensor.shape))
    return (tensor.double() if tensor.is_floating_point() else tensor).numpy()


def _dtype(node: torch.fx.Node) -> torch.dtype:
    val = node.meta.get("val")
    dtype = getattr(val, "dtype", None)
    return dtype if isinstance(dtype, torch.dtype) else torch.float32


def _convert(arg: Any) -> Any:
    if isinstance(arg, torch.fx.Node):
        return ref(arg.name)
    if isinstance(arg, list | tuple):
        return type(arg)(_convert(a) for a in arg)
    return arg


def _scope(node: torch.fx.Node) -> str:
    stack = node.meta.get("nn_module_stack") or {}
    if not stack:
        return ""
    path = list(stack.values())[-1][0]
    return str(path).replace("L['self'].", "").replace("L__self__.", "")


def _results(fx: torch.fx.Node) -> list[tuple[torch.fx.Node, int | None]]:
    """The tensors an op node gives the graph: itself, or each ``getitem``
    of its results something reads (none for an op that returns nothing, an
    assertion)."""
    if hasattr(fx.meta.get("val"), "shape"):
        return [(fx, None)]
    if isinstance(fx.meta.get("val"), torch.SymInt | torch.SymFloat | torch.SymBool):
        raise ValueError(
            f"{fx.name} ({fx.target}) reads a number out of a tensor (.item()): the compiler "
            "takes a run-time position as an integer tensor that indexes (k[:, :, position] = new)"
        )
    items = [u for u in fx.users if u.op == "call_function" and u.target is operator.getitem]
    if len(items) != len(fx.users):
        raise ValueError(f"{fx.name} ({fx.target}) returns several tensors, read whole")
    return [(u, int(cast(int, u.args[1]))) for u in items if u.users]  # getitem's index


def _kinds(program: ExportedProgram) -> dict[str, tuple[Kind, str]]:
    """Each placeholder's kind, and a parameter's or constant's name in the module."""
    kinds: dict[str, tuple[Kind, str]] = {}
    for spec in program.graph_signature.input_specs:
        name = spec.arg.name
        if spec.kind == InputKind.USER_INPUT:
            kinds[name] = ("input", "")
        elif spec.kind in (InputKind.PARAMETER, InputKind.BUFFER):
            kinds[name] = ("param", str(spec.target))
        else:
            kinds[name] = ("const", str(spec.target))
    return kinds


def capture(
    module: torch.nn.Module,
    example_inputs: Sequence[torch.Tensor],
    *,
    preserved: Sequence[Any] | None = None,
) -> Graph:
    """``module`` as a :class:`Graph`, its parameters' values attached.

    Raises:
        ValueError: An op reads a number out of a tensor (``.item()``), or
            returns several tensors the compiler does not split.
    """
    # The exporter takes one tensor passed twice for one input: its own copy each.
    examples = [t.clone() if any(t is u for u in example_inputs[:i]) else t
                for i, t in enumerate(example_inputs)]  # fmt: skip
    program = torch.export.export(module.eval(), tuple(examples))
    return from_program(program, preserved=preserved)


def _remove_identities(program: ExportedProgram) -> None:
    """Remove :data:`IDENTITY_OPS` (not a graph output: its name is the
    caller's), their readers reading their input."""
    graph = program.graph
    for fx in list(graph.nodes):
        if fx.op != "call_function" or fx.target not in IDENTITY_OPS:
            continue
        if any(user.op == "output" for user in fx.users):
            continue
        fx.replace_all_uses_with(fx.args[0])
        graph.erase_node(fx)


def from_program(program: ExportedProgram, *, preserved: Sequence[Any] | None = None) -> Graph:
    """An exported program (:func:`capture`'s, or a graph file's:
    :func:`ipu_compiler.archive.load`) as a :class:`Graph`; ``preserved``
    (default: the ops a rewrite or a pattern takes,
    :func:`ipu_compiler.rewrite.preserved`) kept whole through the
    decomposition."""
    if preserved is None:
        from ipu_compiler.rewrite import preserved as rewritten_or_covered

        preserved = rewritten_or_covered()
    table = torch.export.default_decompositions()
    for op in preserved:
        table.pop(op, None)
    program = program.run_decompositions(table)
    _remove_identities(program)
    signature = program.graph_signature
    state: Mapping[str, torch.Tensor] = {**program.state_dict, **program.constants}
    kinds = _kinds(program)
    written = set(signature.buffers_to_mutate.values())
    initial: dict[str, np.ndarray] = {}
    values: dict[str, Value] = {}
    nodes: list[Node] = []
    inputs: list[str] = []
    outputs: list[str] = []
    for fx in program.graph.nodes:
        if fx.op == "placeholder":
            kind, target = kinds[fx.name]
            data = None
            if kind == "param" and target in written:  # its own copy: the module may go on
                kind, initial[fx.name] = "input", as_data(state[target]).copy()
            elif kind != "input":
                data = as_data(state[target])
            else:
                inputs.append(fx.name)
            values[fx.name] = Value(fx.name, _shape(fx), kind, data, target, _dtype(fx))
        elif fx.op == "call_function" and fx.target is not operator.getitem:
            for out, item in _results(fx):
                values[out.name] = Value(out.name, _shape(out), "node", dtype=_dtype(out))
                nodes.append(
                    Node(
                        out.name,
                        str(fx.target),
                        fx.target,
                        _convert(fx.args),
                        out.name,
                        {k: _convert(v) for k, v in fx.kwargs.items()},
                        _scope(fx),
                        item,
                    )
                )
        elif fx.op == "output":
            outputs.extend(a.name for a in fx.args[0])
    buffers = {v.target: name for name, v in values.items() if name in initial}
    returned, mutated = _route(outputs, signature, buffers)
    return Graph(values, nodes, inputs, returned, program, mutated, initial)


def _route(
    outputs: list[str], signature: Any, buffers: Mapping[str, str]
) -> tuple[list[str], dict[str, str]]:
    """The module's own outputs, and the new value of each input and buffer
    written in place by its value's name (``buffers``: by the module's). An input written in place comes back as a leading
    output, told apart by its spec's kind, not its name: the same value may
    also be one the module returns (``a.mul_(2); return a``)."""
    returned, mutated = [], {}
    for name, spec in zip(outputs, signature.output_specs, strict=True):
        if spec.kind == OutputKind.USER_INPUT_MUTATION:
            mutated[spec.target] = name
        elif spec.kind == OutputKind.BUFFER_MUTATION:
            mutated[buffers[spec.target]] = name
        else:
            returned.append(name)
    return returned, mutated
