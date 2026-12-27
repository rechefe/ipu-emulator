"""Run one case in one format, from the manifest to a verdict (E06-11, Q80).

:func:`run_kernel` is the only execution path for a kernel in the harness.
It plans the case once, makes its inputs, places and packs its tensors,
assembles its program, programs the registers, runs the program on the
reference model to ``HALT``, unpacks the outputs and compares them with
their goldens. It drives the model through the stable reference-model API
(``ipu_emu.reference``, E04-30) only.

A run that faults (a hardware fault F-1 to F-9, the cycle limit F-9 among
them) returns a result with its :class:`RunFault`; a wrong kernel answer
returns failed comparisons. Neither raises. A bad request (a parameter, a
file, the manifest) raises ``ConfigurationError``; a program that does not
assemble raises the assembler's error; an instruction the model cannot run in
the mode (``ACTIVATE.EXACT`` in NX8, refused at load) raises
``EmulatorError``, and no outputs are written then.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from ipu_as.session import AssemblyResult, AssemblySession
from ipu_emu.errors import ConfigurationError
from ipu_emu.ipu_state import DEFAULT_CYCLE_LIMIT
from ipu_emu.reference import ReferenceModel, RunState, Stats
from ipu_emu.reference import RunResult as ModelRun
from ipu_emu.trace import EMULATOR_VERSION, TraceWriter
from ipu_harness._codec import Array
from ipu_harness.abi import RegisterWrite, apply, check_cr_reads, register_writes
from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import Case, inputs_for
from ipu_harness.compare import Comparison, compare, expected_for, nx8_steps, tier_for
from ipu_harness.debug import DebugLaunch, attach_alias_profile, debug_run, new_alias_profile
from ipu_harness.kernel_start import start_kernel, start_rng
from ipu_harness.manifest import KernelManifest, TensorDecl
from ipu_harness.packing import Packed, pack, region_fill, stored_rows, unpack
from ipu_harness.params import CasePlan, plan_case
from ipu_harness.placement import Placement, place
from ipu_harness.reference import evaluate, load_reference
from ipu_harness.stages import StageOptions, StagesRun, run_stages
from ipu_harness.table_bases import check_table_bases
from ipu_harness.table_ids import MAX_TABLES, TableBinder, TableSet
from ipu_harness.tables import TableRecorder, TableReport, check, overhead_rows
from ipu_harness.variants import Variant, as_variant
from ipu_isa.codec.word import word_bytes
from ipu_isa.faults import FaultId
from ipu_isa.trace_schema import SCHEMA_VERSION, isa_digest

if TYPE_CHECKING:
    from ipu_emu.alias_profile import AliasProfile

__all__ = [
    "Executor",
    "RunContext",
    "RunFault",
    "RunOptions",
    "RunResult",
    "SharedModel",
    "Staged",
    "run_kernel",
    "stage",
]


@dataclass(frozen=True)
class RunOptions:
    """How to run a case, besides the case itself.

    Attributes:
        max_cycles: The cycle limit; ``None`` keeps the model's, 0 removes it.
        inputs: Input files that replace the case's inputs, by tensor name
            (``--input x=path.npy``).
        output_dir: Where to write ``<output>.npy`` for each output, failed
            runs included (``--output``).
        trace: Where to write the run's trace (``--trace``), JSON Lines in
            the E04 trace schema. Not with ``debug``.
        debug: Stop in the debugger (``--debug``, E06-12).
        alias_profile: Profile the ISA aliases of this run (``--profile-aliases``):
            the profile attaches to the one run the case makes.
        executor: Runs the loaded program in place of ``model.run``: a tool
            that steps the model itself (the Inspector's curated traces)
            gets the :class:`RunContext`. The runner then reads the status
            and the cycles from the model. Not with ``debug`` or ``trace``.
        tables: Record the run's XMEM accesses and hold them to the kernel's
            ``[tables]`` (``--tables``, :mod:`ipu_harness.tables`): the
            result's ``tables``. A multi-stage kernel's stages each against
            their own ``[tables.stage<N>]``.
        table_id_order: The table IDs free tables draw from, first to last
            (default ``0..15``): a test passes a permutation to show that no
            program relies on an ID's value.
    """

    max_cycles: int | None = None
    inputs: Mapping[str, Path] = field(default_factory=lambda: MappingProxyType({}))
    output_dir: Path | None = None
    trace: Path | None = None
    debug: DebugLaunch | None = None
    alias_profile: bool = False
    executor: Executor | None = None
    tables: bool = False
    table_id_order: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.debug is not None and self.trace is not None:
            raise ConfigurationError("--trace and --debug do not combine")
        if self.executor is not None and (self.debug is not None or self.trace is not None):
            raise ConfigurationError("an executor runs the program itself: no debug or trace")


@dataclass(frozen=True)
class RunContext:
    """A case loaded on the model and ready to run, for an :data:`Executor`.

    Attributes:
        model: The reference model: program loaded, inputs and scratch
            written, registers programmed, halted at PC 0.
        program: The assembled program (``words``, ``rendered``, ``symbols``).
        format: The element format (``plan.format``).
        plan: The checked case.
        placement: Where each tensor lives in XMEM.
        trace_header: The header of a trace of this run (``trace.v1.json``),
            for a tool that writes the records ``model.step()`` returns.
        cycle_limit: The run's cycle limit, resolved (0: none). ``step()`` has
            none of its own: an executor stops there, or calls ``model.run``.
    """

    model: ReferenceModel
    program: AssemblyResult
    format: Variant
    plan: CasePlan
    placement: Placement
    trace_header: Mapping[str, str]
    cycle_limit: int


#: Runs a loaded case in place of ``model.run``: steps ``context.model`` to a
#: HALT, a fault or ``context.cycle_limit`` (``step()`` returns each word's commit
#: record). The runner then takes the status and cycles from the model, and
#: unpacks and compares as after any run; a run left RUNNING does not pass.
Executor = Callable[[RunContext], None]


@dataclass(frozen=True)
class SharedModel:
    """A run on a model an earlier run left its state in (E06-15's ``Chain``).

    Attributes:
        model: The model; it keeps its XMEM between runs.
        inputs: The input tensors to pack and write, by name, as the format
            holds them (``cases.checked_input``).
        pinned: Inputs already in XMEM, by name, at these base rows: placed
            there, not written. Every input is in ``inputs`` or here, not both.
        check: Hold the outputs to their goldens (an intermediate step of a
            chain need not; its result then has no comparisons).
        placed: Base rows the caller fixes for regions the run still writes
            (an array input, an output, a scratch region), by name: placed
            there instead of by first fit.
        reserved: Rows no region of the run may take, as ``(base row, rows)``
            by a name for messages (``placement.place``): tensors the chain
            holds.
        avoid: Rows first fit leaves free besides, as ``(base row, rows)``
            (``placement.place``).
        step: Which run on the model this is (a chain's step number, 0 for the
            first), so each kernel start has its own garbage.
        table_hints: The table ID each resident input had where it came from
            (:class:`ipu_harness.chain.Resident`); the step keeps it when it
            can, else retags the table.
        kernel_written: The inputs an earlier kernel wrote (not the host): a
            pinned table (``CR0``) takes none of them.
        kept_ids: Table IDs tensors the chain holds keep (``Chain.keep_id``):
            a table of the run has one only by its hint.
        before: What each output written into a resident tensor held before the
            run, by name: for a reference that takes ``before``
            (:func:`ipu_harness.reference.evaluate`).
    """

    model: ReferenceModel
    inputs: Mapping[str, Array]
    pinned: Mapping[str, int]
    check: bool = False
    placed: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))
    reserved: Mapping[str, tuple[int, int]] = field(default_factory=lambda: MappingProxyType({}))
    avoid: tuple[tuple[int, int], ...] = ()
    step: int = 0
    table_hints: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))
    kernel_written: frozenset[str] = frozenset()
    kept_ids: frozenset[int] = frozenset()
    before: Mapping[str, Array] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class RunFault:
    """The hardware fault a run stopped on.

    Attributes:
        fault: Its ID (F-1 to F-9; F-9 is the cycle limit).
        pc: The program counter of the word that faulted.
        line: That word's line of the rendered program, if found.
    """

    fault: FaultId
    pc: int
    line: str | None

    def describe(self) -> str:
        """One line for a report: ``F-9 at PC 4: BLT.S LR1 CR4 row_loop ;;``."""
        where = f"{self.fault.label} at PC {self.pc}"
        return f"{where}: {self.line}" if self.line else where


@dataclass(frozen=True)
class RunResult:
    """One case run in one format.

    Attributes:
        kernel: The kernel's name.
        case: The case's name (``sweep[rows=7]`` for a sweep point).
        format: The element format.
        cycles: The words the program retired.
        mac_utilization: Effective MAC utilization (0 to 1): multiplier lanes
            that did a multiply other than by a constant 1, over the run's
            peak.
        outputs: Each output's values, unpacked.
        raw_outputs: Each output region's XMEM bytes, before unpacking.
        raw_metadata: Each output region's metadata words, one per row, in NX8
            (empty in FP32, which has none).
        plan: The checked case the run used (``None`` if the user quit the
            debugger), so a caller does not plan it a second time.
        comparisons: Each output held to its golden; empty without one.
        fault: The fault the run stopped on, if it faulted.
        alias_profile: The run's ``AliasProfile``, when it was profiled.
        quit: The user quit the debugger: the run has no result (no outputs,
            no comparisons) and did not pass.
        halted: The run reached ``HALT``.
        stages: A multi-stage kernel's stages (E06-14), each as its program
            and the words it retired; ``cycles`` is their sum. Empty for a
            one-program kernel.
        placement: Where the case's tensors were in XMEM (E06-15 chains an
            output region into the next kernel's input).
        stats: The model's run statistics (reference-model API 1.1.0): busy
            slots, lanes and MACs, as the benchmark reports them (E06-11);
            for a multi-stage kernel its stages' summed (E07-19).
        tables: The run's tables and the findings against their
            declarations, when ``RunOptions.tables`` asked; ``passed`` does
            not read them.
        table_ids: The table ID each tensor had (:mod:`ipu_harness.table_ids`),
            which a chain hands to the next step.
        retagged: The tensors whose table the step retagged: the ID the
            producer gave them and the one they have here.
    """

    kernel: str
    case: str
    format: Variant
    cycles: int
    mac_utilization: float
    outputs: Mapping[str, Array]
    raw_outputs: Mapping[str, bytes]
    comparisons: tuple[Comparison, ...]
    fault: RunFault | None
    raw_metadata: Mapping[str, tuple[int, ...]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    plan: CasePlan | None = None
    alias_profile: AliasProfile | None = None
    quit: bool = False
    halted: bool = True
    stages: tuple[tuple[str, int], ...] = ()
    placement: Placement | None = None
    stats: Stats | None = None
    tables: TableReport | None = None
    table_ids: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))
    retagged: Mapping[str, tuple[int, int]] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def passed(self) -> bool:
        """Whether the run reached ``HALT`` and every comparison passed."""
        return self.halted and self.fault is None and all(c.passed for c in self.comparisons)

    def describe(self) -> str:
        """The report line: ``scale/one_row/e4: PASS  cycles=9  MAC util=12.5%  y: ...``."""
        if self.quit:
            return f"{self.kernel}/{self.case}/{self.format.value}: QUIT  (no result)"
        verdict = "PASS" if self.passed else "FAIL"
        head = (
            f"{self.kernel}/{self.case}/{self.format.value}: {verdict}  cycles={self.cycles}  "
            f"MAC util={self.mac_utilization * 100:.1f}%"
        )
        parts = [head]
        if self.stages:
            parts.append("stages " + " ".join(f"{p}={c}" for p, c in self.stages))
        if self.fault is not None:
            parts.append(f"fault {self.fault.describe()}")
        parts.extend(
            f"{c.output}: max|err|={c.max_abs:g} ({c.tier.name})" if c.passed else c.describe()
            for c in self.comparisons
        )
        return "  ".join(parts)


def _row_bytes(plan: CasePlan) -> int:
    return plan.format.row_bytes


def write_region(
    model: ReferenceModel, plan: CasePlan, placement: Placement, tensor: TensorDecl, data: Packed
) -> None:
    """Write a region's rows and, in NX8, each row's metadata word."""
    base = placement.region(tensor.name).base_row * _row_bytes(plan)
    model.write_xmem(base, data.data)
    for index, word in enumerate(data.metadata or ()):
        model.write_xmem_metadata(base + index * _row_bytes(plan), word)


def read_region(
    model: ReferenceModel, plan: CasePlan, placement: Placement, tensor: TensorDecl
) -> Packed:
    """A region's rows and, in NX8, each row's metadata word."""
    region = placement.region(tensor.name)
    row_bytes = _row_bytes(plan)
    data = model.read_xmem(region.base_row * row_bytes, region.rows * row_bytes)
    if not plan.format.nx8:
        return Packed(data)
    metadata = tuple(
        model.read_xmem_metadata((region.base_row + index) * row_bytes)
        for index in range(region.rows)
    )
    return Packed(data, metadata)


#: A comment runs from ``#`` or ``//`` to the end of the line.
_COMMENT = re.compile(r"#|//")
#: A label at the start of a word: ``row_loop:``.
_LABEL = re.compile(r"^\s*[A-Za-z_][\w.]*\s*:")


def _source_line(rendered: str, pc: int) -> str | None:
    """The rendered program's line where word ``pc`` starts, stripped.

    A word ends at ``;;`` (the last word may omit it) and may span lines; its
    first line with an instruction on it names it.
    """
    lines = rendered.splitlines()
    word, first = 0, None
    for number, line in enumerate(lines):
        code = _COMMENT.split(line, maxsplit=1)[0]
        for index, part in enumerate(code.split(";;")):
            if index:  # a ";;" ended the word
                if word == pc:
                    return lines[first if first is not None else number].strip()
                word, first = word + 1, None
            if first is None and _LABEL.sub("", part).strip():
                first = number
    if word == pc and first is not None:
        return lines[first].strip()
    return None


def _trace_header(words: tuple[int, ...], fmt: Variant) -> dict[str, str]:
    """The trace header (``trace.v1.json``) of ``words`` run in ``fmt``'s mode."""
    width = word_bytes()
    digest = hashlib.sha256()
    for word in words:
        digest.update(word.to_bytes(width, "little"))
    return {
        "schema_version": SCHEMA_VERSION,
        "isa_digest": isa_digest(),
        "format": fmt.mode.value,
        "program_digest": digest.hexdigest(),
        "emulator_version": EMULATOR_VERSION,
    }


def _goldens(
    case: Case, plan: CasePlan, inputs: Mapping[str, Array], before: Mapping[str, Array]
) -> dict[str, Array]:
    """Each output's expected values. The reference (and torch) loads only when
    an output has no expected file."""
    outputs = [t.name for t in plan.manifest.tensors.values() if t.role == "output"]
    ref_out = None
    if any(name not in case.expected for name in outputs):
        fn = load_reference(plan.manifest)
        if fn is not None:
            ref_out = evaluate(fn, inputs, plan.params, before)
    return expected_for(case, plan, ref_out)


def _compared(name: str, got: Array, want: Array, plan: CasePlan) -> Comparison:
    """Output ``name`` held to its golden at its tier (in NX8 steps when the
    tier counts them)."""
    tensor = plan.manifest.tensors[name]
    tier = tier_for(plan, tensor)
    steps = nx8_steps(tensor, want, plan) if tier.counts_steps and plan.format.nx8 else None
    return compare(name, got, want, tier, plan.format, steps)


def _execute(
    context: RunContext,
    manifest: KernelManifest,
    case: Case,
    fmt: Variant,
    options: RunOptions,
) -> tuple[ModelRun | None, AliasProfile | None]:
    """Run the loaded model as ``options`` say: profiled, in the debugger, by the
    executor, traced.

    Returns:
        The model's result (``None`` when the user quit the debugger), and the
        profile when the run was profiled.
    """
    model = context.model
    profile = None
    if options.alias_profile:
        profile = new_alias_profile(kernel=manifest.name, case=case.name, format=fmt.value)
        attach_alias_profile(model, profile)
    if options.debug is not None:
        outcome = debug_run(
            model,
            options.debug.hook(manifest.name),
            break_on_entry=options.debug.break_on_entry,
            max_cycles=options.max_cycles,
        )
        return outcome.run, profile
    if options.executor is not None:
        options.executor(context)
        return ModelRun(model.status, model.stats().cycles), profile
    if options.trace is not None:
        with TraceWriter(options.trace, dict(context.trace_header)) as trace:
            return model.run(options.max_cycles, trace=trace), profile
    return model.run(options.max_cycles), profile


def _execute_stages(  # noqa: PLR0913 -- the run's pieces: model, case, options, shared
    model: ReferenceModel,
    plan: CasePlan,
    placement: Placement,
    case: Case,
    options: RunOptions,
    cache: AssemblyCache | None,
    shared: SharedModel | None,
    binder: TableBinder,
) -> tuple[ModelRun | None, AliasProfile | None, StagesRun]:
    """Run a multi-stage kernel's hook (E06-14) as ``options`` say: one
    profile over every stage, each stage in the debugger, a trace per stage."""
    manifest = plan.manifest
    profile = None
    if options.alias_profile:
        profile = new_alias_profile(kernel=manifest.name, case=case.name, format=plan.format.value)
        attach_alias_profile(model, profile)
    debug = options.debug
    staged = run_stages(
        plan,
        placement,
        model,
        cache=cache,
        options=StageOptions(
            max_cycles=options.max_cycles,
            debug=debug.hook(manifest.name) if debug is not None else None,
            break_on_entry=debug.break_on_entry if debug is not None else False,
            trace=options.trace,
            tables=options.tables,
            case=case.name,
            fresh=shared is None or shared.step == 0,
            step=0 if shared is None else shared.step,
            binder=binder,
        ),
    )
    return staged.result, profile, staged


def _shared_inputs(plan: CasePlan, shared: SharedModel) -> Mapping[str, Array]:
    """``shared``'s array inputs, once its inputs are checked to be the kernel's."""
    manifest = plan.manifest
    declared = {t.name for t in manifest.tensors.values() if t.role == "input"}
    given = [*shared.inputs, *shared.pinned]
    if sorted(given) != sorted(declared):
        raise ConfigurationError(
            f"{manifest.name} takes inputs {sorted(declared)}, given {sorted(given)}"
        )
    return shared.inputs


def _write_tensors(
    model: ReferenceModel,
    plan: CasePlan,
    placement: Placement,
    inputs: Mapping[str, Array],
    shared: SharedModel | None,
) -> Mapping[str, Array]:
    """Write every input and scratch region but the pinned inputs, which are
    already in XMEM; return every input's values as XMEM holds them, the pinned
    ones read back (for the goldens)."""
    inputs = dict(inputs)
    for tensor in plan.manifest.tensors.values():
        if tensor.role == "input" and shared is not None and tensor.name in shared.pinned:
            data = read_region(model, plan, placement, tensor)
            inputs[tensor.name] = unpack(tensor, data.data, plan, data.metadata)
        elif tensor.role == "input":
            packed = pack(tensor, inputs[tensor.name], plan)
            write_region(model, plan, placement, tensor, packed)
            # The goldens see what XMEM holds: an NX8 row re-quantized from held
            # values may choose another dynamic exponent (the rule is not idempotent).
            inputs[tensor.name] = unpack(tensor, packed.data, plan, packed.metadata)
        elif tensor.role == "scratch":
            fill = region_fill(tensor, plan, placement.region(tensor.name).rows)
            write_region(model, plan, placement, tensor, fill)
    return inputs


@dataclass(frozen=True)
class Staged:
    """A case loaded into a model, every register written, not yet run.

    Attributes:
        plan: The checked case.
        inputs: Each input's values, rounded to the format.
        placement: Where each tensor sits in XMEM.
        program: The assembled program, loaded into ``model``.
        writes: The register writes applied (``[abi]`` and the default DS).
        tables: The table IDs bound on the model (the tensors' CRs hold them).
        binder: The run's table-ID binder, with every ID it gave.
        model: The model, halted at PC 0, its XMEM and registers set up.
    """

    plan: CasePlan
    inputs: Mapping[str, Array]
    placement: Placement
    program: AssemblyResult
    writes: tuple[RegisterWrite, ...]
    model: ReferenceModel
    tables: TableSet
    binder: TableBinder

    def region_bytes(self, tensor: str) -> tuple[int, int]:
        """The XMEM byte range ``(start, size)`` of ``tensor``'s region."""
        region = self.placement.region(tensor)
        row_bytes = _row_bytes(self.plan)
        return region.base_row * row_bytes, region.rows * row_bytes


def _prepare(
    manifest: KernelManifest,
    case: Case,
    fmt: Variant,
    inputs: Mapping[str, Path] | None,
    shared: SharedModel | None,
) -> tuple[CasePlan, Mapping[str, Array], Placement]:
    """The checked case, its inputs (``shared``'s, when given) and its placement."""
    plan = plan_case(manifest, case.values, fmt, case=case.decl)
    if shared is None:
        values = inputs_for(case, plan, overrides=inputs or {}).tensors
    else:
        values = _shared_inputs(plan, shared)
    tensors = plan.manifest.tensors
    placement = place(
        plan,
        {name: stored_rows(t, plan) for name, t in tensors.items()},
        pins=None if shared is None else {**shared.pinned, **shared.placed},
        reserved=None if shared is None else shared.reserved,
        avoid=() if shared is None else shared.avoid,
        overhead=overhead_rows(plan),
        resident=() if shared is None else tuple(shared.pinned),
    )
    return plan, values, placement


def binder_for(
    plan: CasePlan,
    placement: Placement,
    shared: SharedModel | None,
    order: tuple[int, ...] | None = None,
) -> TableBinder:
    """The table-ID binder of one kernel run: a chain step's resident inputs
    hint the IDs their producers gave them, and the IDs the chain keeps for
    the tensors it holds go to no other table."""
    ids = tuple(range(MAX_TABLES)) if order is None else order
    if shared is None:
        return TableBinder(plan, placement, order=ids)
    return TableBinder(
        plan,
        placement,
        hints=shared.table_hints,
        kernel_written=shared.kernel_written,
        order=tuple(i for i in ids if i not in shared.kept_ids),
    )


def _check_program(
    manifest: KernelManifest, program: AssemblyResult, cache: AssemblyCache | None
) -> None:
    """:func:`check_cr_reads` and :func:`check_table_bases`, parsing the program
    once; with a ``cache``, once for each program under each set of bindings."""
    key = repr((manifest.directory, manifest.abi, manifest.tensors, program.rendered))
    if cache is not None and key in cache.checked:
        return
    words = AssemblySession("", name=manifest.asm.name).parse_rendered(program.rendered)
    check_cr_reads(manifest, program.rendered, parsed=words)
    check_table_bases(manifest, program.rendered, parsed=words)
    if cache is not None:
        cache.checked.add(key)


def stage(  # noqa: PLR0913 -- the run's pieces, as run_kernel's
    manifest: KernelManifest,
    case: Case,
    fmt: Variant,
    *,
    inputs: Mapping[str, Path] | None = None,
    cache: AssemblyCache | None = None,
    shared: SharedModel | None = None,
    table_id_order: tuple[int, ...] | None = None,
) -> Staged:
    """Everything :func:`run_kernel` does before it runs the program.

    It plans the case, makes its inputs, places and packs its tensors,
    assembles and loads the program, writes the input and scratch regions,
    gives every tensor its table ID, binds the IDs to the tensors' rows on the
    model and programs the registers.

    Args:
        manifest: The kernel.
        case: One of its cases.
        fmt: The element format.
        inputs: Input files that replace the case's inputs, by tensor name.
        cache: Reuses programs already assembled.
        shared: Stage on this model, with these inputs, some already in XMEM
            (E06-15); ``None``: a fresh model and the case's inputs.
        table_id_order: The IDs free tables draw from
            (``RunOptions.table_id_order``).

    Returns:
        The staged model and what went into it.

    Raises:
        ConfigurationError: As for :func:`run_kernel`; or the kernel has a
            stages hook (E06-14), so no one program to load.
        ipu_as.errors.AssemblerError: The program does not render, parse or
            encode.
    """
    if manifest.stages is not None:
        raise ConfigurationError(f"{manifest.name}: a multi-stage kernel has no one program")
    fmt = as_variant(fmt)
    plan, values, placement = _prepare(manifest, case, fmt, inputs, shared)
    program = assemble(plan, cache)
    _check_program(plan.manifest, program, cache)  # the case's bindings (``when``)

    model = ReferenceModel(fmt.mode) if shared is None else shared.model
    model.load_program(program.words)
    values = _write_tensors(model, plan, placement, values, shared)
    start_kernel(
        model,
        start_rng(manifest.name, case.name, step=0 if shared is None else shared.step),
        keep_mask=manifest.keeps_mask,
        fresh=shared is None or shared.step == 0,
    )
    binder = binder_for(plan, placement, shared, table_id_order)
    tables = binder.bind(plan.manifest.abi)
    writes = tuple(register_writes(plan, placement, tables=tables))
    model.bind_tables(tables.storage)
    apply(model, writes)
    return Staged(
        plan, MappingProxyType(dict(values)), placement, program, writes, model, tables, binder
    )


@dataclass(frozen=True)
class _Ran:
    """A case that ran, one program or every stage: what the report needs."""

    plan: CasePlan
    inputs: Mapping[str, Array]
    placement: Placement
    model: ReferenceModel
    run: ModelRun | None
    profile: AliasProfile | None
    cycles: int
    mac_utilization: float
    rendered: str
    stages: tuple[tuple[str, int], ...] = ()
    stats: Stats | None = None
    tables: TableReport | None = None
    binder: TableBinder | None = None


def _run_program(
    manifest: KernelManifest,
    case: Case,
    fmt: Variant,
    options: RunOptions,
    cache: AssemblyCache | None,
    shared: SharedModel | None,
) -> _Ran:
    """Stage the kernel's one program and run it as ``options`` say."""
    staged = stage(
        manifest,
        case,
        fmt,
        inputs=options.inputs,
        cache=cache,
        shared=shared,
        table_id_order=options.table_id_order,
    )
    model, program = staged.model, staged.program
    limit = DEFAULT_CYCLE_LIMIT if options.max_cycles is None else options.max_cycles
    header = _trace_header(program.words, fmt)
    context = RunContext(model, program, fmt, staged.plan, staged.placement, header, limit)
    recorder = TableRecorder(model) if options.tables else None
    run, profile = _execute(context, manifest, case, fmt, options)
    tables = None
    if recorder is not None:
        recorder.stop()
        launch = {w.index: w.value for w in staged.writes if w.bank == "cr"}
        tables = check(
            staged.plan, staged.placement, launch, recorder.accesses, ids=staged.tables.ids
        )
    stats = model.stats()
    cycles = run.cycles if run is not None else stats.cycles
    return _Ran(
        staged.plan,
        staged.inputs,
        staged.placement,
        model,
        run,
        profile,
        cycles,
        stats.effective_mac_utilization,
        program.rendered,
        stats=stats,
        tables=tables,
        binder=staged.binder,
    )


def _run_staged_kernel(
    manifest: KernelManifest,
    case: Case,
    fmt: Variant,
    options: RunOptions,
    cache: AssemblyCache | None,
    shared: SharedModel | None,
) -> _Ran:
    """Write a multi-stage kernel's tensors and run its stages hook (E06-14)."""
    if options.executor is not None:
        raise ConfigurationError(f"{manifest.name}: an executor runs one program, not stages")
    plan, values, placement = _prepare(manifest, case, fmt, options.inputs, shared)
    model = ReferenceModel(fmt.mode) if shared is None else shared.model
    values = _write_tensors(model, plan, placement, values, shared)
    binder = binder_for(plan, placement, shared, options.table_id_order)
    run, profile, staged = _execute_stages(
        model, plan, placement, case, options, cache, shared, binder
    )
    return _Ran(
        plan,
        MappingProxyType(dict(values)),
        placement,
        model,
        run,
        profile,
        staged.cycles,
        staged.mac_utilization,
        staged.stages[-1].rendered,
        tuple((s.program, s.cycles) for s in staged.stages),
        staged.stats,
        staged.tables,
        binder,
    )


def _ids(ran: _Ran) -> Mapping[str, int]:
    return MappingProxyType({} if ran.binder is None else dict(ran.binder.ids))


def _retagged(ran: _Ran) -> Mapping[str, tuple[int, int]]:
    return MappingProxyType({} if ran.binder is None else dict(ran.binder.retagged))


def run_kernel(
    manifest: KernelManifest,
    case: Case,
    fmt: Variant,
    options: RunOptions | None = None,
    *,
    cache: AssemblyCache | None = None,
    shared: SharedModel | None = None,
) -> RunResult:
    """Run ``case`` in ``fmt`` and hold its outputs to their goldens.

    Args:
        manifest: The kernel.
        case: One of its cases (``cases.expand``).
        fmt: The element format.
        options: Limits, input overrides, output and trace files.
        cache: Reuses programs already assembled (a sweep renders few).
        shared: Run on this model, with these inputs, some already in XMEM
            (E06-15); ``None``: a fresh model and the case's inputs.

    Returns:
        The result; ``passed`` says whether the run reached ``HALT`` and
        matched every golden.

    Raises:
        ConfigurationError: The case, its files or the program are wrong for
            the kernel (``PlanError`` locates it in ``kernel.toml``), or
            ``shared``'s inputs are not the kernel's.
        ipu_as.errors.AssemblerError: The program does not render, parse or
            encode.
        EmulatorError: An instruction the model cannot run in ``fmt``.
        OSError: An input, output or trace file cannot be read or written.
    """
    options = options or RunOptions()
    fmt = as_variant(fmt)
    if manifest.stages is None:
        ran = _run_program(manifest, case, fmt, options, cache, shared)
    else:
        ran = _run_staged_kernel(manifest, case, fmt, options, cache, shared)
    plan, inputs, placement, model, run = ran.plan, ran.inputs, ran.placement, ran.model, ran.run
    tensors = plan.manifest.tensors
    if run is None:  # the user quit the debugger: no result
        return RunResult(
            kernel=manifest.name,
            case=case.name,
            format=fmt,
            cycles=ran.cycles,
            mac_utilization=ran.mac_utilization,
            outputs=MappingProxyType({}),
            raw_outputs=MappingProxyType({}),
            comparisons=(),
            fault=None,
            alias_profile=ran.profile,
            quit=True,
            halted=False,
            stages=ran.stages,
            placement=placement,
            stats=ran.stats,
            table_ids=_ids(ran),
            retagged=_retagged(ran),
        )

    regions = {
        t.name: read_region(model, plan, placement, t)
        for t in tensors.values()
        if t.role == "output"
    }
    raw = {name: data.data for name, data in regions.items()}
    metadata = {name: data.metadata for name, data in regions.items() if data.metadata is not None}
    outputs = {
        name: unpack(tensors[name], data.data, plan, data.metadata)
        for name, data in regions.items()
    }
    if options.output_dir is not None:
        options.output_dir.mkdir(parents=True, exist_ok=True)
        for name, values in outputs.items():
            np.save(options.output_dir / f"{name}.npy", values)

    fault = None
    comparisons: tuple[Comparison, ...] = ()
    if run.status.state is RunState.FAULTED:
        assert run.status.fault is not None  # a faulted status names its fault
        fault = RunFault(run.status.fault, run.status.pc, _source_line(ran.rendered, run.status.pc))
    elif shared is None or shared.check:
        golden = _goldens(case, plan, inputs, {} if shared is None else shared.before)
        comparisons = tuple(
            _compared(name, outputs[name], want, plan) for name, want in golden.items()
        )
    return RunResult(
        kernel=manifest.name,
        case=case.name,
        format=fmt,
        cycles=ran.cycles,
        mac_utilization=ran.mac_utilization,
        outputs=MappingProxyType(outputs),
        raw_outputs=MappingProxyType(raw),
        raw_metadata=MappingProxyType(metadata),
        plan=plan,
        comparisons=comparisons,
        fault=fault,
        alias_profile=ran.profile,
        halted=run.status.state is RunState.HALTED,
        stages=ran.stages,
        placement=placement,
        stats=ran.stats,
        tables=ran.tables,
        table_ids=_ids(ran),
        retagged=_retagged(ran),
    )
