"""A kernel's exact cycle count: ``[kernel] cycles = "cycles.py:cycles"``.

The formula is stated once, in the kernel's folder. Its test holds it to
emulator runs and the model compiler predicts with it, so neither keeps a copy.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from ipu_emu.errors import ConfigurationError
from ipu_harness._manifest_decls import KernelManifest
from ipu_harness._plugins import load_file

__all__ = ["CycleFormula", "cycle_formula"]

#: Parameter values by name to the cycles of a run.
CycleFormula = Callable[[Mapping[str, Any]], int]


def cycle_formula(manifest: KernelManifest) -> CycleFormula | None:
    """The function ``[kernel] cycles`` names; ``None`` for a kernel without one.
    A parameter left out of the call takes its ``[params]`` default.

    Args:
        manifest: The kernel.

    Returns:
        The formula, loaded from the kernel's folder.

    Raises:
        ConfigurationError: The file has no such function.
    """
    hook = manifest.cycles_hook
    if hook is None:
        return None
    file, _, name = hook.partition(":")
    formula: object = getattr(load_file(manifest.directory / file), name, None)
    if not callable(formula):
        raise ConfigurationError(f"{manifest.name}: {hook} is no function")
    defaults = {n: p.default for n, p in manifest.params.items() if p.default is not None}
    return lambda params: formula({**defaults, **params})
