"""ATen subgraphs as kernel queries.

A :class:`Pattern` is one registry op's record: the ATen ops it starts at (its
*anchors*: a convolution, a GroupNorm, a linear, an add), the ops it may fuse
(an activation before or after a linear, a GroupNorm's activation and FiLM),
and a builder. At an anchor node the builder answers either

* a list of :class:`Match` candidates, most fused first: the planner takes
  the first the registry routes (so a refused fusion falls back to a smaller
  one, and the op it no longer fuses is matched on its own), or
* a :class:`Reject` with the reason no candidate fits (``groups=2``), which
  the report shows for the node the host then runs.

A neighbour is fused only when the anchor's chain is its sole reader, so no
intermediate a fused kernel never writes is read by anything else.

A match is the registry op and its parameters (the query
:meth:`ipu_harness.registry.Registry.resolve` routes), and for each of the
kernel's tensors a :class:`Binding`: the graph value it is and the view that
turns the torch value into the kernel's logical tensor (``[1, C, T]`` ->
``[T, C]``). Tensors the model does not have (a missing bias, the FiLM rows of
a GroupNorm without FiLM) are constants the binding makes.

A pattern knows nothing of layouts in XMEM: the planner computes them from
the bindings (:mod:`ipu_compiler.storage`).

**The argument contract.** A pattern declares, for every ATen op it may cover,
the arguments it *reads* (``reads``: interprets, or checks and rejects). Every
other argument of a covered node must be at its schema default, or the
candidate is dropped, with the argument named as the reason: an unread
``ceil_mode=True``, ``approximate="tanh"`` or ``alpha=2`` can never be fused by
accident (default-deny, as TOSA legalisation and XLA's HLO verifier treat an
attribute they do not know). :func:`pattern` checks the declaration when it
registers: an argument the schema gives no default must be read, and every
name must be the schema's.

The ops a pattern may cover are the ones capture keeps whole through the
decomposition to Core ATen (:func:`preserved`): the table is the one list.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Container, Iterable, Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np

from ipu_compiler import storage
from ipu_compiler.capture import Graph, Node, schema
from ipu_compiler.positions import Position
from ipu_harness.packing import stored_rows
from ipu_harness.params import CasePlan

__all__ = [
    "ACT", "ACT_NAMES", "ACT_READS", "ADD_READS", "INPUT_ACTS", "MUL_READS", "PATTERNS",
    "Binding", "Match", "Pattern", "Reject", "View",
    "candidates", "const", "epilogues", "flat", "following_act", "laid", "number", "op_overload", "pattern",
    "pixel_major", "pixels", "preserved", "producer_act", "rows", "same", "shape_of", "sole",
    "time_major", "token_orders", "unread",
]  # fmt: skip

View = Callable[[np.ndarray], np.ndarray]

#: Activation ops, by the GroupNorm kernel's ``act`` code (gemv_act takes 0-2).
ACT = {
    "aten.relu.default": 1,
    "aten.mish.default": 2,
    "aten.silu.default": 3,
    "aten.gelu.default": 4,
}
ACT_NAMES = {0: "", 1: "ReLU", 2: "Mish", 3: "SiLU", 4: "GELU"}

#: What a pattern fusing one of :data:`ACT` reads of it: the input alone (an
#: exact GELU: ``approximate`` unread, so a tanh GELU is never fused).
ACT_READS: dict[str, tuple[str, ...]] = {op: ("self",) for op in ACT}
#: An add a pattern fuses (a residual, FiLM's bias): ``alpha`` unread, so 1.
ADD_READS: dict[str, tuple[str, ...]] = {"aten.add.Tensor": ("self", "other")}
#: A product a pattern fuses (FiLM's scale).
MUL_READS: dict[str, tuple[str, ...]] = {"aten.mul.Tensor": ("self", "other")}


def time_major(a: np.ndarray) -> np.ndarray:
    """``[1, C, T]`` -> ``[T, C]``."""
    return a[0].T


def flat(a: np.ndarray) -> np.ndarray:
    return a.reshape(-1)


def same(a: np.ndarray) -> np.ndarray:
    return a


def rows(a: np.ndarray) -> np.ndarray:
    """``[..., F]`` -> ``[tokens, F]``: every leading axis a token."""
    return a.reshape(-1, a.shape[-1])


def pixel_major(a: np.ndarray) -> np.ndarray:
    """``[1, C, H, W]`` -> ``[H, W, C]``."""
    return a[0].transpose(1, 2, 0)


def pixels(a: np.ndarray) -> np.ndarray:
    """``[1, C, ...]`` -> ``[pixels, C]``: every axis after the channels a
    token (an image's ``H W``; for ``[1, C, T]``, :func:`time_major`)."""
    return a[0].reshape(a.shape[1], -1).T


def token_orders(shape: tuple[int, ...]) -> list[tuple[View, int, int]]:
    """Each ``(view, tokens, features)`` an element-wise kernel can take a
    tensor in: its channels the features (``[1, C, ...]``), then its last axis."""
    out: list[tuple[View, int, int]] = []
    if len(shape) > 2 and shape[0] == 1:
        out.append((pixels, math.prod(shape[2:]), shape[1]))
    if shape:
        out.append((rows, math.prod(shape[:-1]), shape[-1]))
    return out


@dataclass(frozen=True)
class Binding:
    """One kernel tensor, and where its values come from.

    Attributes:
        tensor: The kernel's tensor name (``x``).
        value: The graph value (``None``: a constant the pattern makes).
        view: The torch value -> the kernel's logical tensor.
        const: The values of a made constant.
        over: For an output the kernel writes into rows that are there already
            (a cache's), the value they hold before: its other elements stay.
    """

    tensor: str
    value: str | None
    view: View = same
    const: np.ndarray | None = field(default=None, compare=False, repr=False)
    over: str | None = None

    def shape(self, graph: Graph) -> tuple[int, ...]:
        """The shape of the value it binds (of its constant, for a made one)."""
        if self.value is not None:
            return tuple(graph.values[self.value].shape)
        assert self.const is not None  # a binding has a value or a constant
        return tuple(np.shape(self.const))

    def stored(self, graph: Graph, case: CasePlan) -> np.ndarray:
        """The rows kernel ``case`` keeps this tensor in."""
        return storage.kernel_storage(case, self.tensor, self.shape(graph), self.view)

    def row_count(self, case: CasePlan) -> int:
        """How many rows :meth:`stored` gives, without building them: a weight's
        are millions of elements."""
        return stored_rows(case.manifest.tensors[self.tensor], case)


@dataclass(frozen=True)
class Match:
    """A kernel query and the nodes it covers.

    Attributes:
        op: The registry op.
        params: Its parameters.
        nodes: The nodes it covers, anchor first.
        inputs: The kernel's inputs.
        outputs: The kernel's outputs (the last covered node's value).
        label: A short description (``Conv1d 26->512 k5``).
        runtime: The parameters computed on every call (``params`` names their
            lowest value).
    """

    op: str
    params: dict[str, Any]
    nodes: tuple[str, ...]
    inputs: tuple[Binding, ...]
    outputs: tuple[Binding, ...]
    label: str
    runtime: Mapping[str, Position] = field(default_factory=dict)


@dataclass(frozen=True)
class Reject:
    """Why no candidate fits the node (shown for the host op it becomes)."""

    reason: str


Builder = Callable[[Graph, Node], "list[Match] | Reject"]


@dataclass(frozen=True)
class Pattern:
    """A registry op's record.

    Attributes:
        op: The registry op the matches query.
        anchors: The ATen overloads it starts at.
        reads: For each ATen overload it may cover (its anchors among them),
            the arguments it reads: every other one must be at its default.
        build: Its builder.
        priority: Between candidates fusing as many nodes, and reading their
            inputs as stored, the lower first (Torch-TensorRT's converter
            priority): a specialised kernel before a general one.
        also: The registry ops its matches query besides ``op`` (a
            convolution's depthwise and channel-major kernels). A match of
            an op not in :attr:`emits` is an error (:func:`candidates`).
    """

    op: str
    anchors: tuple[str, ...]
    reads: Mapping[str, frozenset[str]]
    build: Builder
    priority: int = 10
    also: tuple[str, ...] = ()

    @property
    def emits(self) -> tuple[str, ...]:
        """Every registry op its matches query: ``op``, then :attr:`also`."""
        return (self.op, *self.also)


#: Every pattern, in the order tried at a node (several may share an anchor).
PATTERNS: list[Pattern] = []


def op_overload(name: str) -> Any:
    """The overload named ``name`` (``aten.add.Tensor``, ``ipu.attn_v.default``)."""
    import torch

    import ipu_compiler.ops  # noqa: F401 -- registers torch.ops.ipu.*

    namespace, op, overload = name.split(".")
    return getattr(getattr(getattr(torch.ops, namespace), op), overload)


def pattern(
    op: str,
    anchors: Iterable[str],
    reads: Mapping[str, Iterable[str]],
    priority: int = 10,
    emits: Iterable[str] = (),
) -> Callable[[Builder], Builder]:
    """Register a pattern (see :class:`Pattern`); ``emits``: the ops its
    matches query besides ``op``.

    Raises:
        ValueError: An anchor is not in ``reads``, a name in ``reads`` is no
            argument of its op, or an argument without a default is not read.
    """
    declared = {name: frozenset(args) for name, args in reads.items()}
    for anchor in anchors:
        if anchor not in declared:
            raise ValueError(f"pattern {op}: anchor {anchor} has no reads entry")
    for name, args in declared.items():
        arguments = schema(op_overload(name)).arguments
        unknown = args - {a.name for a in arguments}
        if unknown:
            raise ValueError(f"pattern {op}: {name} has no argument {sorted(unknown)}")
        required = [a.name for a in arguments if not a.has_default_value() and a.name not in args]
        if required:
            raise ValueError(f"pattern {op}: {name}'s {required} have no default: read them")

    def register(build: Builder) -> Builder:
        also = tuple(o for o in dict.fromkeys(emits) if o != op)
        PATTERNS.append(Pattern(op, tuple(anchors), declared, build, priority, also))
        PATTERNS.sort(key=lambda p: p.priority)  # stable: registration order within one
        return build

    return register


def _is_default(default: Any, value: Any) -> bool:
    if value == default:
        return True
    if isinstance(value, list | tuple):  # int[2] padding=0 given as [0, 0]
        if isinstance(default, list | tuple):
            if len(default) != 1:
                return list(value) == list(default)
            default = default[0]
        return all(v == default for v in value)
    return False


def unread(node: Node, reads: Container[str]) -> str | None:
    """The first argument of ``node`` not in ``reads`` and not at its
    default, as ``op name=value``; ``None`` when there is none."""
    given = node.arguments()
    for arg in schema(node.target).arguments:
        if arg.name in reads:
            continue
        if not _is_default(arg.default_value, given[arg.name]):
            return f"{node.op} {arg.name}={given[arg.name]!r}"
    return None


def candidates(
    graph: Graph, node: Node, without: Container[str] = ()
) -> list[Match] | Reject | None:
    """The candidates at ``node`` from every pattern anchored there, most
    fused first (none covering a node of ``without``, each holding the argument
    contract); a :class:`Reject` when patterns are anchored there but none fits;
    ``None`` when none is.

    Raises:
        ValueError: A pattern covers an op it declares no reads for, or emits
            one it does not declare.
    """
    found: list[Match] = []
    reasons: list[str] = []
    for p in PATTERNS:
        if node.op not in p.anchors:
            continue
        answer = p.build(graph, node)
        if isinstance(answer, Reject):
            reasons.append(f"{p.op}: {answer.reason}")
            continue
        for m in answer:
            if m.op not in p.emits:
                raise ValueError(f"pattern {p.op} emits {m.op}, which it does not declare")
            if any(n in without for n in m.nodes):
                continue
            why = _contract(graph, p, m)
            if why is None:
                found.append(m)
            elif f"{p.op}: {why} is not read" not in reasons:
                reasons.append(f"{p.op}: {why} is not read")
    if found:
        return sorted(found, key=lambda m: -len(m.nodes))  # stable: pattern order breaks ties
    return Reject("; ".join(reasons)) if reasons else None


def _contract(graph: Graph, p: Pattern, m: Match) -> str | None:
    """The first covered node's argument ``p`` leaves unread, not at its default."""
    for name in m.nodes:
        covered = graph.node(name)
        reads = p.reads.get(covered.op)
        if reads is None:
            raise ValueError(f"pattern {p.op} covers {covered.op} ({name}) and declares no reads")
        why = unread(covered, reads)
        if why is not None:
            return why
    return None


def preserved() -> list[Any]:
    """The ATen overloads capture keeps whole: every op a pattern may cover
    (the ones the decomposition to Core ATen would split)."""
    return [op_overload(name) for name in sorted({n for p in PATTERNS for n in p.reads})]


# --- helpers -----------------------------------------------------------------------------


def sole(graph: Graph, value: str, op: str | None = None) -> Node | None:
    """The one node reading ``value``, if exactly one does (of ``op``), and
    ``value`` is no graph result."""
    users = graph.users(value)
    if len(users) != 1 or graph.is_result(value):
        return None
    return users[0] if op is None or users[0].op == op else None


#: The :data:`ACT` codes a Linear's kernel (``gemv_act``) applies to its input.
INPUT_ACTS = (1, 2)


def producer_act(graph: Graph, value: str, allowed: Container[int]) -> Node | None:
    """The activation that makes ``value``, read by one node only, whose
    :data:`ACT` code is ``allowed``."""
    node = graph.producer(value)
    if node is None:
        return None
    if ACT.get(node.op) not in allowed or sole(graph, value) is None:
        return None
    return node


def following_act(graph: Graph, value: str, allowed: Container[int]) -> Node | None:
    """The activation reading ``value`` (its sole reader) whose :data:`ACT`
    code is ``allowed`` (a GELU's ``approximate`` is the contract's:
    :data:`ACT_READS`)."""
    after = sole(graph, value)
    return after if after is not None and ACT.get(after.op) in allowed else None


def number(graph: Graph, operand: object) -> float | None:
    """``operand`` as a number: a literal, or a constant of one element."""
    if isinstance(operand, bool):
        return None
    if isinstance(operand, int | float):
        return float(operand)
    if not isinstance(operand, str):
        return None
    data = graph.values[operand].data
    return float(data.reshape(-1)[0]) if data is not None and data.size == 1 else None


def shape_of(graph: Graph, value: Any) -> tuple[int, ...]:
    return graph.values[value].shape


def epilogues(residual: Any, act: Node | None) -> list[tuple[Any, Node | None]]:
    """A kernel's fusable tail ``[+ residual] [-> act]``, longest first: the
    candidates a refusal falls back through (the act only follows what is
    fused: dropping the residual drops it too)."""
    out: list[tuple[Any, Node | None]] = []
    for option in [(residual, act), (residual, None), (None, None)]:
        if option not in out:
            out.append(option)
    return out


def laid(wanted: np.ndarray) -> View:
    """The view that lays a value out in ``wanted`` (a storage of it): a kernel
    that takes whole rows whatever they hold."""
    return partial(storage.to_rows, storage=wanted)


def const(tensor: str, values: np.ndarray) -> Binding:
    return Binding(tensor, None, const=values)
