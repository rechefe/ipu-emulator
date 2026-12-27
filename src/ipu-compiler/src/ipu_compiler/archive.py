"""Graph files: a model's exported program, without its weights.

The compiler reads models from ``.pt2`` archives (``torch.export.save``), so
it needs no model package: an exporter, run where the model's package is
installed, writes the archive once (:func:`save`), and the compiler loads it
anywhere torch is (:func:`load`).

An archive keeps the graph and every tensor's shape, not the weights:

* floating-point parameters, and floating-point buffers, constants and
  example inputs of more than ``keep`` elements, are saved on the ``meta``
  device (no data). Small buffers keep their values, because they are often
  real constants a model computes with (a RoPE table, a frequency vector)
  and :func:`~ipu_compiler.planner.fold_constants` folds them;
* every tensor that is not floating point (a boolean mask, an index table,
  token ids) keeps its values whatever its size: they are structure, and
  random ones would change what the program computes, or not be valid.

:func:`load` gives every tensor without data a value, drawn from a generator
seeded by the tensor's name (the same values on every load, whatever the
order). Weights are drawn the way ``nn.Linear`` initialises its own (uniform,
``1/sqrt(fan_in)``), so activations stay in range through a deep network and
an emulator run against :func:`reference` is a meaningful comparison.

An archive also carries a provenance record (``ipu_compiler.json``): where the
model came from (package, version, class, config) and the torch that exported
it, since an archive is only guaranteed to load in the torch that wrote it.
"""

from __future__ import annotations

import json
import math
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch.export import ExportedProgram
from torch.utils._pytree import tree_map

__all__ = ["KEEP", "Archive", "load", "reference", "save"]

#: Tensors of at most this many elements keep their values in an archive.
KEEP = 4096

_RECORD = "ipu_compiler.json"

#: Node metadata an archive drops: debugging aids, a third of a graph file.
#: ``nn_module_stack`` (the module path a report shows) stays.
_DEBUG_META = ("stack_trace", "source_fn_stack", "from_node", "torch_fn")


@dataclass
class Archive:
    """A loaded graph file.

    Attributes:
        program: The exported program, every tensor with values.
        inputs: The example inputs, with values.
        provenance: The record :func:`save` wrote.
        drawn: The state and input names whose values :func:`load` drew.
    """

    program: ExportedProgram
    inputs: tuple[torch.Tensor, ...]
    provenance: dict[str, Any] = field(default_factory=dict)
    drawn: set[str] = field(default_factory=set)


def _strip(tensor: torch.Tensor, keep: int) -> torch.Tensor:
    """``tensor`` as ``meta`` if it is floating with more than ``keep``
    elements. A mask or an index table is structure, not a weight: it stays
    (values drawn for it would change what the program computes)."""
    if tensor.device.type == "meta" or not tensor.is_floating_point() or tensor.numel() <= keep:
        return tensor
    meta = torch.empty_like(tensor, device="meta")
    if isinstance(tensor, torch.nn.Parameter):
        return torch.nn.Parameter(meta, requires_grad=tensor.requires_grad)
    return meta


def save(
    module: torch.nn.Module,
    example_inputs: Sequence[torch.Tensor],
    path: str | Path,
    *,
    provenance: Mapping[str, Any] | None = None,
    keep: int = KEEP,
) -> ExportedProgram:
    """Export ``module`` on ``example_inputs`` and write its graph file.

    Export runs on real tensors (CPU): model code often makes tensors without
    a device (``torch.arange(n)``), which a ``meta`` module would mix with
    ``meta`` ones. Weights are stripped after export, before writing.

    Returns:
        The program as written (stripped).
    """
    program = torch.export.export(module.eval(), tuple(example_inputs))
    for node in program.graph.nodes:
        for key in _DEBUG_META:
            node.meta.pop(key, None)
    params = set(program.graph_signature.parameters)
    for name, tensor in list(program.state_dict.items()):
        program.state_dict[name] = _strip(tensor, 0 if name in params else keep)
    for name, tensor in list(program.constants.items()):
        if isinstance(tensor, torch.Tensor):
            program.constants[name] = _strip(tensor, keep)
    args, kwargs = program.example_inputs or ((), {})
    program.example_inputs = (
        tuple(_strip(a, keep) for a in args),
        kwargs,
    )
    record = {"torch": torch.__version__, **(provenance or {})}
    torch.export.save(program, str(path), extra_files={_RECORD: json.dumps(record, indent=1)})
    return program


def _generator(seed: int, name: str) -> torch.Generator:
    return torch.Generator().manual_seed(seed * 1_000_003 + zlib.crc32(name.encode()))


def _draw(like: torch.Tensor, name: str, seed: int, *, weight: bool) -> torch.Tensor:
    """Values for a ``meta`` tensor: ``nn.Linear``-style for a weight, a unit
    normal for an input."""
    g = _generator(seed, name)
    shape, dtype = tuple(like.shape), like.dtype
    if not dtype.is_floating_point:
        return torch.zeros(shape, dtype=dtype)
    if not weight:
        return torch.randn(shape, generator=g, dtype=torch.float64).to(dtype)
    if len(shape) >= 2:
        bound = 1 / math.sqrt(max(1, math.prod(shape[1:])))
        values = (torch.rand(shape, generator=g, dtype=torch.float64) * 2 - 1) * bound
    else:  # a norm's scale or a running variance (around 1, positive), else a bias (small)
        values = (torch.rand(shape, generator=g, dtype=torch.float64) * 2 - 1) * 0.1
        if name.endswith(("weight", "scale", "var")):
            values = values + 1
    return values.to(dtype)


def load(path: str | Path, *, seed: int = 0, weights: bool = True) -> Archive:
    """Read a graph file and give every tensor without data a value.

    Args:
        path: The graph file.
        seed: Of the drawn values.
        weights: ``False`` for a program that is only planned, never run:
            each weight without data is one number seen at its shape, which
            takes no memory. The values the file keeps are read either way.
    """

    def value(like: torch.Tensor, name: str) -> torch.Tensor:
        if weights:
            return _draw(like, name, seed, weight=True)
        return torch.ones((), dtype=like.dtype).expand(like.shape)

    extra = {_RECORD: ""}
    program = torch.export.load(str(path), extra_files=extra)
    drawn: set[str] = set()
    for name, tensor in list(program.state_dict.items()):
        if tensor.device.type == "meta":
            values = value(tensor, name)
            if isinstance(tensor, torch.nn.Parameter):
                values = torch.nn.Parameter(values, requires_grad=False)
            program.state_dict[name] = values
            drawn.add(name)
    for name, tensor in list(program.constants.items()):
        if isinstance(tensor, torch.Tensor) and tensor.device.type == "meta":
            program.constants[name] = value(tensor, name)
            drawn.add(name)
    args, _ = program.example_inputs or ((), {})
    inputs = []
    for i, a in enumerate(args):
        if a.device.type == "meta":
            a = _draw(a, f"input{i}", seed, weight=False)
            drawn.add(f"input{i}")
        inputs.append(a)
    provenance = json.loads(extra[_RECORD]) if extra[_RECORD] else {}
    return Archive(program, tuple(inputs), provenance, drawn)


class _Widened(torch.fx.Interpreter):
    """Runs a program in float64 where its ops name a narrower type
    (Hugging Face's ``x.to(torch.float32)``), its checks of a tensor's type left out."""

    def call_function(self, target: Any, args: Any, kwargs: Any) -> Any:
        if target is torch.ops.aten._assert_tensor_metadata.default:
            return None
        held = [i for i, a in enumerate(args) if isinstance(a, torch.fx.GraphModule)]
        if len(held) == 1 and not _autocast(target, args):  # a block under a torch setting
            return _Widened(args[held[0]]).run(*args[held[0] + 1 :])
        args, kwargs = tree_map(
            lambda a: torch.float64 if isinstance(a, torch.dtype) and a.is_floating_point else a,
            (args, kwargs),
        )
        return super().call_function(target, args, kwargs)


def _autocast(target: Any, args: Any) -> bool:
    """Whether ``target`` runs its block in a narrower type (autocast, enabled)."""
    return target is torch.ops.higher_order.wrap_with_autocast and bool(args[2])


def reference(archive: Archive, written: Sequence[int] = ()) -> list[torch.Tensor]:
    """The program's outputs on its inputs, then the new value of each input
    at a position in ``written`` (inputs it writes in place), in float64 (the
    compiler's reference): every floating-point tensor widened."""
    module = _Widened(archive.program.module().double())
    inputs = [a.clone().double() if a.is_floating_point() else a.clone() for a in archive.inputs]
    out = module.run(*inputs)
    outputs = list(out) if isinstance(out, list | tuple) else [out]
    return [t.detach() for t in (*outputs, *(inputs[i] for i in written))]
