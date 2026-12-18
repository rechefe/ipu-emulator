"""Loading and calling a PyTorch reference, on the standard library and NumPy alone.

:mod:`ipu_harness.reference` builds on it for a kernel's manifest; the golden
archive's build (:mod:`ipu_harness.golden_evaluate`) calls it from the names a
request records. It imports nothing else of the harness, so the golden actions
that run it (``kernels/defs.bzl``) do not rerun when the rest of the harness
changes. PyTorch is imported only by :func:`evaluate`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ipu_harness._plugins import import_named, load_file

__all__ = ["SHARED", "ReferenceFn", "ReferenceLoadError", "evaluate", "load_function"]

#: ``fn(**inputs, **params) -> {output name: tensor}``.
ReferenceFn = Callable[..., Mapping[str, Any]]

#: Where the shared references live, by operation name.
SHARED = "ipu_kernels.reference.ops"


class ReferenceLoadError(Exception):
    """The reference did not load: the ``kernel.toml`` key that names it, and why.

    Attributes:
        key: ``golden.reference`` or ``golden.op``.
        message: Why.
    """

    def __init__(self, key: str, message: str) -> None:
        super().__init__(f"[{key}]: {message}")
        self.key = key
        self.message = message


def _callable(found: object, what: str, key: str) -> ReferenceFn:
    if not callable(found):
        raise ReferenceLoadError(key, f"{what} is not a function")
    return found


def load_function(
    directory: Path, reference: str | None, op: str | None, shared: str = SHARED
) -> ReferenceFn | None:
    """The function ``reference`` or ``op`` names, if either does.

    Args:
        directory: The kernel's folder.
        reference: ``"file.py:fn"`` in ``directory``, or None.
        op: A function of ``shared``, or None.
        shared: The module of shared references.

    Returns:
        The function, or None when neither is given.

    Raises:
        ReferenceLoadError: The file or op does not load or define a function
            (chained to what the import raised, if anything).
    """
    if reference is not None:
        file, _, name = reference.partition(":")
        try:
            module = load_file(directory / file)
        except Exception as error:
            message = f"cannot load {file}: {type(error).__name__}: {error}"
            raise ReferenceLoadError("golden.reference", message) from error
        return _callable(getattr(module, name, None), reference, "golden.reference")
    if op is not None:
        try:
            ops = import_named(shared)
        except Exception as error:
            message = f"cannot import {shared}: {type(error).__name__}: {error}"
            raise ReferenceLoadError("golden.op", message) from error
        if ops is None:
            raise ReferenceLoadError("golden.op", f"{shared} is not installed")
        return _callable(getattr(ops, op, None), f"{shared}.{op}", "golden.op")
    return None


def evaluate(
    fn: ReferenceFn, inputs: Mapping[str, npt.NDArray[Any]], params: Mapping[str, Any]
) -> dict[str, npt.NDArray[Any]]:
    """``fn``'s outputs for one case.

    Args:
        fn: From :func:`load_function` (or ``reference.load_reference``).
        inputs: Each input as the format holds it (``inputs_for``); passed as
            float64 torch tensors.
        params: The case's parameters, passed as keywords.

    Returns:
        Each output, by name, as a float64 array.

    Raises:
        TypeError: ``fn`` returned something other than a mapping of tensors
            or arrays by name.
    """
    import torch  # test-only (Q74b): only a comparison against a reference needs it

    # Copies: a reference that works in place must not change the case's inputs.
    tensors = {
        name: torch.from_numpy(np.array(a, dtype=np.float64, copy=True))
        for name, a in inputs.items()
    }
    made = fn(**tensors, **params)
    if not isinstance(made, Mapping):
        raise TypeError(f"the reference returned {type(made).__name__}, not outputs by name")
    out = {}
    for name, value in made.items():
        if isinstance(value, torch.Tensor):
            # float64 first: NumPy has no bfloat16.
            value = value.detach().to(torch.float64).cpu().numpy()
        out[name] = np.asarray(value, dtype=np.float64)
    return out
