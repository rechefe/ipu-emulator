"""The three ways the emulator can run a kernel, for the benchmarks (#353).

* ``python_faithful``: the Python backend, faithful model (the default build);
* ``python_prototyping``: the Python backend with the prototyping fast paths
  (``ipu_emu.prototyping``), only in a ``--define=ipu_proto=1`` build;
* ``rust_faithful``: the Rust backend, which has only the faithful model (D8).

A process picks one with :func:`activate`: it sets ``IPU_EMU_BACKEND`` and
``IPU_EMU_PROTOTYPING``, which each new ``ReferenceModel`` reads, so one process
can measure every mode its build allows in turn.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Mode:
    """A backend and whether it runs the prototyping fast paths.

    Attributes:
        name: The name in result names and command lines (``rust_faithful``).
        label: The name in a report (``Rust faithful``).
        backend: ``python`` or ``rust`` (``ipu_emu.backend``).
        prototyping: Whether the fast paths are on.
    """

    name: str
    label: str
    backend: str
    prototyping: bool


PYTHON_FAITHFUL = Mode("python_faithful", "Python faithful", "python", prototyping=False)
PYTHON_PROTOTYPING = Mode("python_prototyping", "Python prototyping", "python", prototyping=True)
RUST_FAITHFUL = Mode("rust_faithful", "Rust faithful", "rust", prototyping=False)

#: Every mode, in report order.
MODES: tuple[Mode, ...] = (PYTHON_FAITHFUL, PYTHON_PROTOTYPING, RUST_FAITHFUL)


def by_name(name: str) -> Mode:
    """The mode called ``name``.

    Raises:
        ValueError: No mode has that name.
    """
    for mode in MODES:
        if mode.name == name:
            return mode
    raise ValueError(f"unknown mode {name!r}; known: {[m.name for m in MODES]}")


def prototyping_built() -> bool:
    """Whether this build may run the prototyping fast paths (``--config=proto``)."""
    from ipu_emu.prototyping import build_enabled

    return build_enabled()


def available() -> tuple[Mode, ...]:
    """The modes this build can run: prototyping needs ``--config=proto``."""
    built = prototyping_built()
    return tuple(m for m in MODES if built or not m.prototyping)


def activate(mode: Mode) -> None:
    """Make every model built from now on run in ``mode``.

    Both variables are set explicitly: a ``--config=proto`` or
    ``--config=rust`` build changes their defaults.
    """
    os.environ["IPU_EMU_BACKEND"] = mode.backend
    os.environ["IPU_EMU_PROTOTYPING"] = "1" if mode.prototyping else "0"
