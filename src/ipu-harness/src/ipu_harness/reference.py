"""The PyTorch reference a kernel's outputs are compared with (E06-09, Q74b).

``[golden]`` names it: ``reference = "reference.py:fn"`` (a function in the
kernel folder, loaded from its file), or ``op = "layernorm"`` (the shared
``ipu_kernels.reference.ops.layernorm``, imported by name: Q62), or neither
with a ``reference.py`` in the folder (its ``reference``, which the loader
already fills in). Without any, the kernel is checked only against user
``expected`` files.

PyTorch is a test-only dependency: :func:`evaluate` imports it when it runs,
so loading a kernel, or running one against ``expected`` files, needs no torch.
"""

from __future__ import annotations

from ipu_harness._reference_call import (
    SHARED,
    ReferenceFn,
    ReferenceLoadError,
    evaluate,
    load_function,
)
from ipu_harness.manifest import KernelManifest
from ipu_harness.params import PlanError

__all__ = ["ReferenceFn", "evaluate", "load_reference"]


def load_reference(manifest: KernelManifest, *, shared: str = SHARED) -> ReferenceFn | None:
    """The kernel's reference function, if it names one.

    Args:
        manifest: The kernel.
        shared: The module of shared references (a test names another).

    Returns:
        The function, or None when the kernel has no reference.

    Raises:
        PlanError: The named file or op does not load or define a function,
            located at ``golden.reference`` or ``golden.op``.
    """
    golden = manifest.golden
    try:
        return load_function(manifest.directory, golden.reference, golden.op, shared)
    except ReferenceLoadError as error:
        raise PlanError(manifest, error.key, error.message) from error.__cause__
