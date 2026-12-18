"""The Rust backend of :class:`~ipu_emu.reference.ReferenceModel`
(planning/rust-port, phase 1).

:class:`RustModel` drives ``ipu_emu._native``, the extension built from
``src/ipu-emu/rust``. It does what each ``ReferenceModel`` method's docstring
says, with the same results as the Python backend, bit for bit (D2, D11), for
what it has ported: loading, stepping and running programs whose every
instruction has a Rust handler, their status, statistics and flags, reset, the
fault enables, IMEM reads, the registers and the PC. Like the Python backend,
a model with no program loaded runs IMEM's empty words as idle words up to its
end, then faults F-2. Any other method (``debug_run`` with its
``RunControl``, the alias profile, XMEM and its tables), and ``load_program``
of a program that uses an instruction with no handler, raise
:class:`~ipu_emu.errors.NotYetPortedError` and change nothing. The host's
arguments are checked by the same functions as on the Python backend
(:mod:`ipu_emu.host_access`), so a refusal reads the same.

A run stays in Rust: no Python object is made per word unless a trace asks
for the records.

The private ``_native_*`` functions run the port's numerics (the
activations, NX8 coding and FP32 lane arithmetic) a batch at a time. They are
test-only, not part of this module's surface: the tests that hold the numerics
bit-exact with ``ipu_emu.activations``, ``ipu_emu.numerics`` and
``ipu_isa.nx8`` (#344) call them here, so Python still reaches Rust only
through this module.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any, NoReturn

import numpy as np
import numpy.typing as npt

from ipu_emu.activations import ActivationParams
from ipu_emu.alias_profile import AliasProfile
from ipu_emu.commit import CommitRecord, FaultInfo, Outcome, RegWrite, SlotOp
from ipu_emu.emulator import DebugAction
from ipu_emu.errors import ConfigurationError, NotYetPortedError
from ipu_emu.host_access import check_pc, register, register_write, vector_bank_write
from ipu_emu.ipu_state import DEFAULT_CYCLE_LIMIT, check_format
from ipu_emu.program_file import program_words
from ipu_emu.run_control import RunControl
from ipu_emu.run_status import RunResult, RunState, Stats, Status
from ipu_emu.stats import RunStats
from ipu_emu.trace import TraceWriter, program_trace_header
from ipu_emu.xmem_access import XmemAccess
from ipu_isa.codec.word import DecodedWord, pack_program
from ipu_isa.errors import IsaValueError
from ipu_isa.faults import ArithmeticEvent, FaultId
from ipu_isa.formats import ElementFormat
from ipu_isa.nx8 import EncodedRow, Nx8Format

try:  # built by //src/ipu-emu/rust; absent in a plain checkout
    from ipu_emu import _native
except ImportError:  # pragma: no cover - depends on the build, not the code
    _native = None  # type: ignore[assignment]

__all__ = ["RustModel"]

#: The largest limit the extension takes; a run cannot reach it.
_I64_MAX = (1 << 63) - 1

#: An op of a native record: (slot, mnemonic, ((operand, value), ...), emulator_only).
_NativeOp = tuple[str, str, list[tuple[str, int]], bool]
#: A scalar register write of a native record: (bank, index, value).
_NativeWrite = tuple[str, int, int]
#: A native record: (cycle, pc_before, pc_after, ops, reg_writes, outcome,
#: (F-n's n, pc) or None).
_NativeRecord = tuple[
    int, int, int, list[_NativeOp], list[_NativeWrite], str, tuple[int, int] | None
]


def _record(native: _NativeRecord) -> CommitRecord:
    cycle, pc_before, pc_after, ops, writes, outcome, fault = native
    slots = tuple(SlotOp(slot, mnemonic, dict(fields), emu) for slot, mnemonic, fields, emu in ops)
    reg_writes = tuple(RegWrite(bank, index=index, value=value) for bank, index, value in writes)
    info = None if fault is None else FaultInfo(FaultId(fault[0]).label, fault[1])
    return CommitRecord(
        cycle,
        pc_before,
        pc_after,
        slots,
        reg_writes,
        outcome=_outcome(outcome),
        fault=info,
    )


def _imem_word(raw: bytes) -> int:
    """An IMEM entry's word as ``read_imem`` returns it: decoded and encoded
    again, as the Python backend keeps it."""
    return DecodedWord.from_word(int.from_bytes(raw, "little")).to_word()


def _outcome(name: str) -> Outcome:
    if name in ("retired", "break", "halt", "fault"):
        return name  # type: ignore[return-value]  # checked against Outcome's values
    raise ValueError(f"the Rust model returned outcome {name!r}")


def _not_ported(method: str) -> NoReturn:
    raise NotYetPortedError(f"ReferenceModel.{method}")


@contextmanager
def _native_errors() -> Iterator[None]:
    """The extension's errors as this package's (``ipu_emu._native``'s
    docstring). Wrap only a call into the extension: a ``ValueError`` or
    ``NotImplementedError`` raised by Python code inside the block would be
    taken for the extension's."""
    try:
        yield
    except NotImplementedError as error:
        if len(error.args) != 3:  # not the extension's (slot, mnemonic, pc)
            raise
        slot, mnemonic, pc = error.args
        raise NotYetPortedError(f"{slot} {mnemonic}", slot=slot, mnemonic=mnemonic, pc=pc) from None
    except ValueError as error:
        raise ConfigurationError(str(error)) from None


class RustModel:
    """One IPU, emulated in Rust.

    Args:
        fmt: The element format to start in.

    Raises:
        ConfigurationError: This build has no Rust extension.
    """

    def __init__(self, fmt: ElementFormat) -> None:
        if _native is None:
            raise ConfigurationError(
                "the Rust backend is not built: run under Bazel (//src/ipu-emu:ipu_emu_lib)"
            )
        self._fmt = check_format(fmt)
        self._native = _native.NativeModel(DEFAULT_CYCLE_LIMIT)
        self._observers: list[Callable[..., None]] = []
        # The ``enabled`` value of each set_fault_enable since the last reset,
        # as given: Python's FaultControl stores it unconverted, and
        # fault_enabled returns it (Rust holds a bit).
        self._enables: dict[FaultId, Any] = {}

    # -- ported --------------------------------------------------------------

    def load_program(self, words: bytes | Sequence[int]) -> None:
        """See ``ReferenceModel.load_program``."""
        with _native_errors():
            self._native.check_writable()
        program = pack_program(program_words(words))
        with _native_errors():
            self._native.load_program(program)

    def element_format(self) -> ElementFormat:
        """See ``ReferenceModel.element_format``."""
        return self._fmt

    def step(self) -> CommitRecord:
        """See ``ReferenceModel.step``."""
        with _native_errors():
            native = self._native.step()
        return _record(native)

    def run(self, max_cycles: int | None, trace: TraceWriter | None) -> RunResult:
        """See ``ReferenceModel.run``."""
        # As in Python, any negative limit faults F-9 before the first word.
        limit = None if max_cycles is None else max(-1, min(max_cycles, _I64_MAX))
        with _native_errors():
            cycles = self._native.run(limit, trace is not None)
        if trace is not None:
            records = self._native.take_records()
            for number, native in enumerate(records):
                trace.write(dataclasses.replace(_record(native), cycle=number))
        return RunResult(self.status, cycles)

    @property
    def status(self) -> Status:
        """See ``ReferenceModel.status``."""
        state, pc, fault = self._native.status()
        return Status(RunState(state), pc, None if fault is None else FaultId(fault))

    def stats(self) -> Stats:
        """See ``ReferenceModel.stats``."""
        cycles, mult, acc, reads, writes, lane_ops, identity = self._native.stats()
        # The ratios are RunStats' own properties, so they are the same floats.
        run = RunStats(
            total_cycles=cycles,
            mult_lane_ops=lane_ops,
            mult_identity_lane_ops=identity,
        )
        return Stats(
            cycles=cycles,
            mult_active_cycles=mult,
            acc_active_cycles=acc,
            xmem_reads=reads,
            xmem_writes=writes,
            mult_lane_ops=lane_ops,
            mult_identity_lane_ops=identity,
            lane_occupancy=run.lane_occupancy,
            effective_mac_utilization=run.effective_mac_utilization,
        )

    def reset(self, fmt: ElementFormat) -> None:
        """See ``ReferenceModel.reset``. (A loaded program has no
        ``ACTIVATE.EXACT``, the one FP32-only instruction: Rust has not ported it.)"""
        checked = check_format(fmt)
        self._native.reset()
        self._enables.clear()
        self._fmt = checked

    def set_fault_enable(self, fault: FaultId, enabled: bool) -> None:
        """See ``ReferenceModel.set_fault_enable``."""
        hash(fault)  # as in Python, which keys a dict by it: TypeError if unhashable
        try:
            fid = FaultId(fault)
        except (ValueError, TypeError):
            return  # as in Python: an enable bit of no fault is never read
        # Rust refuses to clear F-2 to F-6 with FaultControl's message.
        with _native_errors():
            self._native.set_fault_enable(fid.value, bool(enabled))
        self._enables[fid] = enabled

    def fault_enabled(self, fault: FaultId) -> bool:
        """See ``ReferenceModel.fault_enabled``."""
        if not isinstance(fault, FaultId):
            raise ConfigurationError(f"{fault!r} is no FaultId")
        enabled: bool = self._enables.get(fault, self._native.fault_enabled(fault.value))
        return enabled

    def fault_flags(self) -> frozenset[FaultId]:
        """See ``ReferenceModel.fault_flags``."""
        return frozenset(FaultId(fault) for fault in self._native.fault_flags())

    def arith_flags(self) -> frozenset[ArithmeticEvent]:
        """See ``ReferenceModel.arith_flags``."""
        return frozenset(ArithmeticEvent(name) for name in self._native.arith_flags())

    def read_imem(self, pc: int) -> int | None:
        """See ``ReferenceModel.read_imem``."""
        raw = self._native.read_imem(check_pc(pc, past_imem=False, what="IMEM has words"))
        return None if raw is None else _imem_word(raw)

    def read_register(self, name: str, index: int) -> int | bytes:
        """See ``ReferenceModel.read_register``."""
        definition, _ = register(name, index)
        if definition["vector"]:
            return self._native.read_vector(name, index)
        return self._native.read_scalar(name, index)

    def write_register(self, name: str, value: int | bytes, index: int) -> None:
        """See ``ReferenceModel.write_register``."""
        with _native_errors():
            self._native.check_writable()
        offset, data = register_write(name, value, index)
        with _native_errors():
            self._native.write_register_bytes(name, offset, data)

    def write_register_bytes(self, name: str, offset: int, data: bytes) -> None:
        """See ``ReferenceModel.write_register_bytes``."""
        with _native_errors():
            self._native.check_writable()
        vector_bank_write(name, offset, data)
        with _native_errors():
            self._native.write_register_bytes(name, offset, bytes(data))

    def write_pc(self, pc: int) -> None:
        """See ``ReferenceModel.write_pc``."""
        with _native_errors():
            self._native.check_pc_writable()
        self._native.set_pc(check_pc(pc, past_imem=True, what="a PC is"))

    def observe_xmem_reads(self, callback: Callable[[int, int], None]) -> Callable[[], None]:
        """See ``ReferenceModel.observe_xmem_reads``. No instruction Rust runs
        reads XMEM yet, so *callback* is never called."""
        return self._observe(callback)

    def observe_xmem_writes(self, callback: Callable[[int, int], None]) -> Callable[[], None]:
        """See ``ReferenceModel.observe_xmem_writes``. No instruction Rust runs
        writes XMEM yet, so *callback* is never called."""
        return self._observe(callback)

    def observe_xmem_accesses(self, callback: Callable[[XmemAccess], None]) -> Callable[[], None]:
        """See ``ReferenceModel.observe_xmem_accesses``. No instruction Rust
        runs accesses XMEM yet, so *callback* is never called."""
        return self._observe(callback)

    def tables(self) -> Mapping[int, tuple[int, int]] | None:
        """See ``ReferenceModel.tables``: ``None``, as ``bind_tables`` is not
        ported yet."""
        return None

    def trace_header(self) -> dict[str, Any]:
        """See ``ReferenceModel.trace_header``."""
        words = (0 if raw is None else _imem_word(raw) for raw in self._native.program_words())
        return program_trace_header(self._fmt, words)

    def _observe(self, callback: Callable[..., None]) -> Callable[[], None]:
        """Keep *callback* until the returned function detaches it. The XMEM
        slots' port (LOAD, ACC, AAQ) calls them."""
        self._observers.append(callback)

        def detach() -> None:
            if callback in self._observers:
                self._observers.remove(callback)

        return detach

    # -- not yet ported ------------------------------------------------------

    def read_xmem(self, address: int, size: int) -> bytes:
        """Not yet ported."""
        _not_ported("read_xmem")

    def write_xmem(self, address: int, data: bytes) -> None:
        """Not yet ported."""
        _not_ported("write_xmem")

    def read_xmem_metadata(self, address: int) -> int:
        """Not yet ported."""
        _not_ported("read_xmem_metadata")

    def write_xmem_metadata(self, address: int, word: int) -> None:
        """Not yet ported."""
        _not_ported("write_xmem_metadata")

    def bind_tables(self, tables: Mapping[int, tuple[int, int]] | None) -> None:
        """Not yet ported."""
        _not_ported("bind_tables")

    def table_row(self, table_id: int, offset: int) -> int:
        """Not yet ported."""
        _not_ported("table_row")

    def debug_run(
        self,
        callback: Callable[[int], DebugAction],
        break_on_entry: bool,
        max_cycles: int | None,
        control: RunControl | None,
    ) -> RunResult:
        """Not yet ported."""
        _not_ported("debug_run")

    def attach_alias_profile(self, profile: AliasProfile) -> None:
        """Not yet ported."""
        _not_ported("attach_alias_profile")

    def alias_profile(self) -> AliasProfile | None:
        """Not yet ported."""
        _not_ported("alias_profile")


# ---------------------------------------------------------------------------
# Numerics (#344): the Rust port's scalar functions, a batch at a time, for the
# differential tests against ipu_emu.activations, ipu_emu.numerics and
# ipu_isa.nx8. Arrays cross as little-endian bytes.
# ---------------------------------------------------------------------------

#: A batch status: the value is a result.
_STATUS_OK = 0
#: A batch status: Python raises ``OverflowError`` (``math.exp``, ``struct.pack``).
_STATUS_OVERFLOW = 1
#: A batch status: Python raises ``EmulatorError``.
_STATUS_EMULATOR_ERROR = 2

_F64 = np.dtype("<f8")
_U32 = np.dtype("<u4")


def _extension() -> Any:
    if _native is None:
        raise ConfigurationError(
            "the Rust backend is not built: run under Bazel (//src/ipu-emu:ipu_emu_lib)"
        )
    return _native


def _f64_bytes(values: npt.ArrayLike) -> bytes:
    return np.ascontiguousarray(values, dtype=_F64).tobytes()


def _batch(raw: tuple[bytes, bytes]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8]]:
    values, status = raw
    return np.frombuffer(values, dtype=_F64), np.frombuffer(status, dtype=np.uint8)


def _native_activation(
    fn_id: int, xs: npt.ArrayLike, params: ActivationParams | None = None
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8]]:
    """``apply_activation(fn_id, x, ...)`` of each ``x``, in Rust.

    Returns:
        The results (0.0 where Python raises) and each one's status
        (:data:`_STATUS_OK` or :data:`_STATUS_OVERFLOW`).
    """
    p = ActivationParams() if params is None else params
    raw = _extension().numerics_activation(
        fn_id, _f64_bytes(xs), p.elu_alpha, p.window_a, p.window_b
    )
    return _batch(raw)


def _native_aaq_activation(
    fn_id: int, xs: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8]]:
    """``apply_aaq_activation(fn_id, x)`` of each ``x``, in Rust; ``generic``
    is the error Python raises with no function declared.

    Returns:
        The results and their statuses (:data:`_STATUS_OK` or
        :data:`_STATUS_EMULATOR_ERROR`).
    """
    return _batch(_extension().numerics_aaq_activation(fn_id, _f64_bytes(xs)))


def _native_aaq_error(fn_id: int, x: float) -> str | None:
    """The ``EmulatorError`` message of ``apply_aaq_activation(fn_id, x)`` in Rust, or ``None``."""
    message: str | None = _extension().numerics_aaq_error(fn_id, x)
    return message


def _native_widen(bits: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """FP32 bit patterns widened to float64, in Rust."""
    raw = _extension().numerics_widen(np.ascontiguousarray(bits, dtype=_U32).tobytes())
    return np.frombuffer(raw, dtype=_F64)


def _native_narrow(xs: npt.ArrayLike) -> npt.NDArray[np.uint32]:
    """float64 values rounded to FP32 bit patterns as numpy's ``astype`` does, in Rust."""
    return np.frombuffer(_extension().numerics_narrow(_f64_bytes(xs)), dtype=_U32)


def _native_pack_f32(xs: npt.ArrayLike) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.uint8]]:
    """float64 values packed as ``struct.pack("<f")`` does, in Rust.

    Returns:
        FP32 bit patterns and statuses (:data:`_STATUS_OVERFLOW` where struct raises).
    """
    bits, status = _extension().numerics_pack_f32(_f64_bytes(xs))
    return np.frombuffer(bits, dtype=_U32), np.frombuffer(status, dtype=np.uint8)


def _native_lanes(op: str, a: npt.ArrayLike, b: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """The codec's lane ``op`` (``add``, ``sub``, ``mul`` or ``max``) of each pair, in Rust."""
    raw = _extension().numerics_lanes(op, _f64_bytes(a), _f64_bytes(b))
    return np.frombuffer(raw, dtype=_F64)


@contextmanager
def _isa_errors() -> Iterator[None]:
    try:
        yield
    except ValueError as error:
        raise IsaValueError(str(error)) from None


def _format_args(fmt: Nx8Format) -> tuple[int, int, int, bool]:
    return fmt.sign, fmt.exp_format, fmt.num_bits, fmt.dynamic


def _native_nx8_encode_row(
    values: Sequence[float], fmt: Nx8Format, active: Sequence[bool] | None = None
) -> EncodedRow:
    """``ipu_isa.nx8.encode_row``, in Rust.

    Raises:
        IsaValueError: Where Python raises it, with the same message.
    """
    with _isa_errors():
        elements, scale, dyn, saturated = _extension().nx8_encode_row(
            _f64_bytes(values), *_format_args(fmt), None if active is None else list(active)
        )
    return EncodedRow(elements, scale, dyn, saturated)


def _native_nx8_dynamic_scores(
    values: Sequence[float], num_bits: int = 8, active: Sequence[bool] | None = None
) -> tuple[int, int]:
    """``ipu_isa.nx8.dynamic_scores``, in Rust (``num_bits`` 2-8).

    Raises:
        IsaValueError: Where Python raises it, with the same message.
    """
    with _isa_errors():
        scores: tuple[int, int] = _extension().nx8_dynamic_scores(
            _f64_bytes(values), num_bits, None if active is None else list(active)
        )
    return scores


def _native_nx8_decode(
    codes: bytes, fmt: Nx8Format, scale: int, dynamic_exponent: int = 0
) -> npt.NDArray[np.float64]:
    """``ipu_isa.nx8.decode_element`` of each code, in Rust."""
    raw = _extension().nx8_decode(codes, *_format_args(fmt), scale, dynamic_exponent)
    return np.frombuffer(raw, dtype=_F64)


def _native_nx8_table(fmt: Nx8Format, metadata: int) -> npt.NDArray[np.float64]:
    """``ipu_emu.numerics.nx8_table``, in Rust."""
    return np.frombuffer(_extension().nx8_table(*_format_args(fmt), metadata), dtype=_F64)
