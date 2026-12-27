"""Chain kernels in memory: one kernel's output region is the next one's input
(E06-15).

A :class:`Chain` runs kernels one after another on one reference model, so a
step reads what the step before it left in XMEM, with no file between them
and no harness internals patched. A step's outputs come back as
:class:`Resident` tensors; passing one as the next step's input pins that
input's region at the resident rows (placement checks it against the step's
other regions) instead of packing and writing it. A resident's layout, its
pack transform and its stored format, must be what the consumer declares, or
the step fails before it runs.

A step places its own regions by first fit, or where ``at`` puts them
(``chain.run(k, params, inputs, at={"y": 64})``: an output at row 64), and
knows nothing of an
earlier step's residents but its inputs, so a step may overwrite a resident it does
not take. The chain keeps track: a resident that a later step's placed regions
cover is stale, and passing it fails. A resident the chain
*holds* (:meth:`Chain.hold`, until :meth:`Chain.release`) is never covered:
every later step places around it, and a step that pins a region on it fails
before it runs. Hold a tensor a step several steps on
reads, such as a residual. A held tensor may also keep one table ID
(:meth:`Chain.keep_id`): every step has it under that ID, and gives it to no
other table (a KV cache that stays in its banks from call to call).

A tensor's rows can be used in parts: :meth:`Resident.slice` is a part of a
resident, an input of a step that reads only it (one third of a QKV output).
:meth:`Chain.reserve` holds free rows for steps to write into, a slice each
(``at={"y": whole.slice(g, 1)}``), such as one tensor many one-row steps
fill (each AaQ store writes exactly its row, ADR 0007).

Between steps the host reads and writes rows: :meth:`Chain.read` gives a
resident's rows as values (NX8: decoded with each row's metadata),
:meth:`Chain.write` puts rows in XMEM (NX8: quantized row by row, metadata
written) (a copy to
row 0, a repack the host computes, a mutation in place) and returns them as
a resident; what a write covers goes stale, as after a step.

A tensor's CR holds a table ID, not a row (:mod:`ipu_harness.table_ids`): each
step gives its tensors IDs and binds them to their rows on the model. A
resident remembers the ID its producer gave it. The consumer keeps that ID when
it is free, else *retags* the table (another ID, the rows never move: the
hardware retags banks); :attr:`Chain.retags` lists them. A table on a hardwired
CR (``CR0``: table 0) is *pinned*, its ID is not the binder's to change, so a
buffer a kernel wrote is never handed to it: the step is refused, and the host
copies the rows first (:meth:`Chain.write`; :attr:`Chain.host_writes` counts the
host's writes). A host-written resident goes to a pinned table.

Only XMEM is the chain's state. Each step is a kernel start
(:mod:`ipu_harness.kernel_start`): the step writes its ``[abi]`` registers and
CR15 (the default DS), R_MASK is all ones, and the LRs and the vector
registers are seeded garbage, whatever the step before left in them. A kernel
that declares ``[kernel] keeps_mask`` finds R_MASK as the step before left it.

    chain = Chain(variant("e4"))
    first = chain.run(scale, {"rows": 2, "s": 2.0}, {"x": x})
    second = chain.run(scale, {"rows": 2, "s": 3.0}, {"x": first.resident["y"]})
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

import numpy as np

from ipu_emu.errors import ConfigurationError
from ipu_emu.reference import ReferenceModel
from ipu_harness._codec import Array, decode_rows, encode_rows
from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import Case, checked_input
from ipu_harness.manifest import CaseDecl, KernelManifest
from ipu_harness.packing import stored_rows, unpack
from ipu_harness.params import CasePlan, PlanError, plan_case
from ipu_harness.placement import Region, place
from ipu_harness.registry import default_registry
from ipu_harness.runner import RunOptions, RunResult, SharedModel, run_kernel
from ipu_harness.table_ids import MAX_TABLES, PINNED
from ipu_harness.variants import Variant, as_variant
from ipu_isa.formats import addressable_rows
from ipu_isa.geometry import LANES

__all__ = ["Chain", "ChainStep", "Resident", "Retag"]

#: The case name a chain step reports.
_STEP_CASE = "chain"


@dataclass
class _Provenance:
    """Who wrote a resident's rows, which the chain updates as steps run.

    Attributes:
        table_id: The table ID the kernel that wrote it gave it (``None``: the
            host wrote it, or the parts have different IDs).
        kernel_written: A kernel wrote it, all or in part.
    """

    table_id: int | None = None
    kernel_written: bool = False


@dataclass(frozen=True)
class Resident:
    """A tensor already in XMEM: where it is and how it is laid out.

    Attributes:
        base_row: Its first row.
        rows: The rows it occupies.
        pack: The pack transform it was written with (``None``: none).
        format: The variant its rows are stored in (the chain's mode; in
            NX8, the element type its rows were quantized to).
        step: What wrote it, counted over the chain's steps, host writes and
            reserves in order (0 for the first), so a later output in the
            same rows is a different tensor.
        parent: The resident this is a :meth:`slice` of (``None``: a whole
            tensor); it is in XMEM while its parent is.
        provenance: Who wrote it (see :attr:`table_id`, :attr:`kernel_written`).
    """

    base_row: int
    rows: int
    pack: str | None
    format: Variant
    step: int = 0
    parent: Resident | None = field(default=None, compare=False, repr=False)
    provenance: _Provenance = field(default_factory=_Provenance, compare=False, repr=False)

    @property
    def table_id(self) -> int | None:
        """The table ID its producer gave it, which a consumer keeps when it
        can; ``None`` for rows the host wrote."""
        return self.provenance.table_id

    @property
    def kernel_written(self) -> bool:
        """Whether a kernel wrote it (all or in part): never handed to a
        pinned table."""
        return self.provenance.kernel_written

    def __post_init__(self) -> None:
        if self.base_row < 0 or self.rows < 1:
            raise ConfigurationError(
                f"a resident tensor starts at a row >= 0 and has rows >= 1, "
                f"not row {self.base_row}, {self.rows} rows"
            )

    def overlaps(self, region: Region) -> bool:
        """Whether ``region`` shares a row with this tensor."""
        return region.base_row < self.base_row + self.rows and self.base_row < region.end_row

    def slice(self, first_row: int, rows: int) -> Resident:
        """Rows ``first_row .. first_row + rows - 1`` of this tensor, as a
        resident of their own (same pack, format and step): an input of a
        step that reads one part, such as one third of a QKV output, or an
        ``at`` target a step writes.

        Raises:
            ConfigurationError: The rows are not this tensor's.
        """
        if first_row < 0 or rows < 1 or first_row + rows > self.rows:
            raise ConfigurationError(
                f"a slice of rows {first_row}..{first_row + rows - 1} of a resident tensor "
                f"of {self.rows} rows"
            )
        return Resident(
            self.base_row + first_row,
            rows,
            self.pack,
            self.format,
            self.step,
            parent=self,
            provenance=replace(self.provenance),
        )

    def root(self) -> Resident:
        """The whole tensor this is (a slice of)."""
        return self if self.parent is None else self.parent.root()


@dataclass(frozen=True)
class Retag:
    """A table a chain step retagged: the ID its resident input had where it
    was produced was not free here, so the step's table has another.

    Attributes:
        step: The chain step (counted from 0).
        kernel: The kernel.
        tensor: The input.
        was: The ID the producer gave it.
        now: The ID it has in this step.
    """

    step: int
    kernel: str
    tensor: str
    was: int
    now: int


@dataclass(frozen=True)
class ChainStep:
    """One step of a chain.

    Attributes:
        result: The kernel's run, as ``run_kernel`` gives it.
        resident: This step's outputs, by name, ready to feed the next step.
        retags: The inputs whose table this step retagged.
    """

    result: RunResult
    resident: Mapping[str, Resident]
    retags: tuple[Retag, ...] = ()


class Chain:
    """Kernels run in turn on one model.

    Args:
        fmt: The variant every step runs in.
        options: How each step runs (limits, debugger, profile). A trace is
            written per step, as ``<stem>.<i>.jsonl`` beside ``trace``; the
            outputs per step, in ``output_dir/<i>``.

    Raises:
        ConfigurationError: ``options`` gives ``inputs`` (a step's inputs are
            ``run``'s).
    """

    def __init__(self, fmt: Variant | str, *, options: RunOptions | None = None) -> None:
        self.format = as_variant(fmt)
        fmt = self.format
        self.options = options or RunOptions()
        if self.options.inputs:
            raise ConfigurationError("a chain step takes its inputs from Chain.run, not --input")
        self.model = ReferenceModel(fmt.mode)
        self._cache = AssemblyCache()
        self._steps = 0
        self._writers = 0  # steps, host writes and reserves: Resident.step
        self._live: list[Resident] = []
        self._held: list[Resident] = []
        self._kept_ids: dict[int, Resident] = {}  # table ID -> the held tensor that has it
        self._retags: list[Retag] = []
        self._host_writes = 0

    @property
    def retags(self) -> tuple[Retag, ...]:
        """Every table a step retagged, in order."""
        return tuple(self._retags)

    @property
    def host_writes(self) -> int:
        """How many times the host wrote rows between steps (:meth:`write`):
        the copies a chain pays where a kernel-written buffer cannot be handed
        over (to a pinned table)."""
        return self._host_writes

    def hold(self, resident: Resident) -> Resident:
        """Keep ``resident`` in XMEM until :meth:`release`: later steps place
        their regions around it.

        Returns:
            ``resident``.

        Raises:
            ConfigurationError: It is stale, or another chain's.
        """
        if not self._is_live(resident):
            raise ConfigurationError(
                f"cannot hold rows {_rows(resident)}: the resident tensor is no longer in "
                "XMEM, or it is not this chain's"
            )
        if not _among(resident, self._live):
            self._live.append(resident)  # a slice outlives a write to its parent's other rows
        if not _among(resident, self._held):
            self._held.append(resident)
        return resident

    def keep_id(self, resident: Resident, table_id: int) -> Resident:
        """Give a held tensor the table ID ``table_id`` until it is released:
        every step that reads or writes it has it under that ID, and no other
        tensor's table takes the ID (a buffer that stays in its banks across
        many kernels, such as a KV cache). A step that reads it as two inputs
        has two tables on its rows: one has the kept ID, the other is retagged.

        Returns:
            ``resident``.

        Raises:
            ConfigurationError: The chain does not hold it, the ID is none of
                the 16 or a hardwired CR's, or another tensor has it.
        """
        if not _among(resident, self._held):
            raise ConfigurationError(f"rows {_rows(resident)}: the chain does not hold them")
        if table_id not in range(MAX_TABLES) or table_id in PINNED.values():
            raise ConfigurationError(
                f"table ID {table_id}: a kept ID is one of 0..{MAX_TABLES - 1} that no "
                f"hardwired CR names ({', '.join(PINNED)})"
            )
        owner = self._kept_ids.get(table_id, resident)
        if owner is not resident:
            raise ConfigurationError(f"table ID {table_id} is rows {_rows(owner)}'s")
        self._kept_ids = {i: t for i, t in self._kept_ids.items() if t is not resident}
        self._kept_ids[table_id] = resident
        return resident

    def _kept_id(self, resident: Resident) -> int | None:
        """The ID :meth:`keep_id` gave ``resident``, or the tensor it is rows of."""
        lineage = _lineage(resident)
        return next((i for i, t in self._kept_ids.items() if _among(t, lineage)), None)

    def _hints(self, tensors: Mapping[str, Resident]) -> dict[str, int]:
        """The table ID each of ``tensors`` is to have: its kept one, else its producer's."""
        hints = {}
        for name, resident in tensors.items():
            kept = self._kept_id(resident)
            hint = resident.table_id if kept is None else kept
            if hint is not None:
                hints[name] = hint
        return hints

    def _contents(self, plan: CasePlan, targets: Mapping[str, Resident]) -> dict[str, Array]:
        """What each output written into a resident tensor holds before the step."""
        row_bytes, out = self.format.row_bytes, {}
        for name, target in targets.items():
            raw = self.model.read_xmem(target.base_row * row_bytes, target.rows * row_bytes)
            metadata = None
            if target.format.nx8:
                metadata = tuple(
                    self.model.read_xmem_metadata((target.base_row + i) * row_bytes)
                    for i in range(target.rows)
                )
            out[name] = unpack(plan.manifest.tensors[name], raw, plan, metadata)
        return out

    def reserve(
        self,
        rows: int,
        *,
        pack: str | None = None,
        fmt: Variant | None = None,
        at: int | None = None,
    ) -> Resident:
        """Hold ``rows`` rows, for steps to write into (``at`` with its
        :meth:`Resident.slice` values), such as one tensor many one-row steps
        fill. Its contents are whatever XMEM held. Release it as any held
        resident.

        Args:
            rows: The rows.
            pack: The pack transform its writers lay it out with.
            fmt: The variant its rows are stored in; the chain's by default.
            at: Its first row (a compiler's placement); ``None``: first fit
                around the live residents.

        Raises:
            ConfigurationError: ``rows`` is under 1, or they do not fit in XMEM,
                or ``fmt`` is of another mode than the chain's, or ``at``
                reaches a held tensor.
        """
        fmt = self._same_mode(fmt, "reserve")
        if not isinstance(rows, int) or isinstance(rows, bool) or rows < 1:
            raise ConfigurationError(f"reserve takes rows >= 1, not {rows!r}")
        if at is None:
            base = self._first_free("reserve", rows)
        elif isinstance(at, int) and not isinstance(at, bool) and at >= 0:
            base = at
            self._check_host_write(Region("reserve", "output", base, rows), None)
        else:
            raise ConfigurationError(f"reserve: at = {at!r}, not a row")
        resident = Resident(base, rows, pack, fmt, self._writer())
        self._live.append(resident)
        self._held.append(resident)
        return resident

    def read(self, resident: Resident) -> Array:
        """A live resident's rows, as the host sees them between steps.

        Returns:
            A ``(rows, 128)`` float64 array: each row's elements decoded in
            the resident's variant (NX8: with the row's metadata).

        Raises:
            ConfigurationError: The resident is stale, or another chain's.
        """
        if not self._is_live(resident):
            raise ConfigurationError(
                f"read: the resident tensor (rows {_rows(resident)}) is no longer in XMEM, "
                "or it is not this chain's"
            )
        row_bytes = self.format.row_bytes
        raw = self.model.read_xmem(resident.base_row * row_bytes, resident.rows * row_bytes)
        metadata = None
        if resident.format.nx8:
            metadata = tuple(
                self.model.read_xmem_metadata((resident.base_row + i) * row_bytes)
                for i in range(resident.rows)
            )
        return decode_rows(raw, resident.format, metadata)

    def write(
        self,
        values: Array,
        *,
        at: int | Resident | None = None,
        pack: str | None = None,
        fmt: Variant | None = None,
    ) -> Resident:
        """Write rows from the host between steps: a copy, a repack, a
        mutation of a tensor in place. The residents the rows cover go stale,
        as after a step.

        Args:
            values: ``(rows, 128)`` finite numbers, held by the variant
                (NX8: quantized row by row; as :meth:`read` gives them).
            at: The first row; or a live ``Resident`` to write over in place
                (it, and the tensor it is part of, stay live), whose pack
                and format the rows take; or ``None``: first fit around the
                live residents.
            pack: The pack transform the rows are laid out as.
            fmt: The variant they are stored in; the chain's by default.

        Returns:
            The rows written, as a live resident (``at`` itself, when a
            ``Resident``).

        Raises:
            ConfigurationError: The values are not finite or not whole rows,
                or ``fmt`` is of another mode than the chain's; ``at`` is stale, of other rows or laid out
                otherwise than ``pack``/``fmt`` say, or the rows reach a held
                tensor ``at`` is not part of; they do not fit; or the model
                faulted (it takes no write then).
        """
        target = at if isinstance(at, Resident) else None
        if target is not None:
            if not self._is_live(target):
                raise ConfigurationError(
                    f"write: the resident tensor (rows {_rows(target)}) is no longer in XMEM, "
                    "or it is not this chain's"
                )
            if (pack is not None and pack != target.pack) or (fmt not in (None, target.format)):
                raise ConfigurationError(
                    f"write: pack={pack!r}, format={None if fmt is None else fmt.value} for "
                    f"a resident tensor laid out as pack={target.pack!r}, "
                    f"format={target.format.value}: leave them out to write it in place"
                )
            pack, fmt = target.pack, target.format
        fmt = self._same_mode(fmt, "write")
        array = _host_values(values, fmt)
        rows = array.shape[0]
        if target is not None and target.rows != rows:
            raise ConfigurationError(
                f"write: {rows} rows over a resident tensor of {target.rows} (rows {_rows(target)})"
            )
        if target is not None:
            base = target.base_row
        elif at is None:
            base = self._first_free("write", rows)
        elif isinstance(at, int) and not isinstance(at, bool) and at >= 0:
            base = at
        else:
            raise ConfigurationError(f"write: at = {at!r}, not a row or a resident tensor")
        region = Region("host write", "output", base, rows)
        self._check_host_write(region, target)
        data, metadata = encode_rows(array, fmt)
        row_bytes = self.format.row_bytes
        self.model.write_xmem(base * row_bytes, data)
        for index, word in enumerate(metadata or ()):
            self.model.write_xmem_metadata((base + index) * row_bytes, word)
        self._forget_written({region.name: target} if target is not None else {}, [region])
        self._host_writes += 1
        if target is not None:
            target.provenance.table_id = None  # the host's rows: no ID to keep
            target.provenance.kernel_written = False
            return target
        resident = Resident(base, rows, pack, fmt, self._writer())
        self._live.append(resident)
        return resident

    def _same_mode(self, fmt: Variant | None, what: str) -> Variant:
        """``fmt``, or the chain's variant; refused when of another mode."""
        if fmt is None:
            return self.format
        if fmt.mode is not self.format.mode:
            raise ConfigurationError(
                f"{what}: {fmt.value} is not a variant of the chain's mode ({self.format.mode.value})"
            )
        return fmt

    def _check_host_write(self, region: Region, target: Resident | None) -> None:
        """Refuse a host write past XMEM, or onto a held tensor ``target`` is not part of."""
        capacity = addressable_rows(self.format.mode)
        if region.end_row > capacity:
            raise ConfigurationError(
                f"write: rows {region.base_row}..{region.end_row - 1} run past XMEM "
                f"({capacity} {self.format.value} rows)"
            )
        for held in self._held:
            if held.overlaps(region) and not (target is not None and _related(held, target)):
                raise ConfigurationError(
                    f"write: rows {region.base_row}..{region.end_row - 1} reach the held "
                    f"tensor (rows {_rows(held)})"
                )

    def _writer(self) -> int:
        """The next ``Resident.step``."""
        self._writers += 1
        return self._writers - 1

    def _first_free(self, what: str, rows: int) -> int:
        """The lowest row where ``rows`` rows hold no live resident."""
        base = 0
        for t in sorted(self._live, key=lambda t: t.base_row):
            if base + rows <= t.base_row:
                break
            base = max(base, t.base_row + t.rows)
        capacity = addressable_rows(self.format.mode)
        if base + rows > capacity:
            raise ConfigurationError(
                f"{what}: {rows} rows do not fit in XMEM ({capacity} "
                f"{self.format.value} rows) around the live residents"
            )
        return base

    def _is_live(self, resident: Resident) -> bool:
        """Whether ``resident`` (or the tensor it is a slice of) is in XMEM."""
        current: Resident | None = resident
        while current is not None:
            if _among(current, self._live):
                return True
            current = current.parent
        return False

    def release(self, resident: Resident) -> None:
        """Let later steps place regions over ``resident`` again.

        Raises:
            ConfigurationError: The chain does not hold it.
        """
        if not _among(resident, self._held):
            raise ConfigurationError(f"rows {_rows(resident)}: the chain does not hold them")
        self._held = [t for t in self._held if t is not resident]
        self._kept_ids = {i: t for i, t in self._kept_ids.items() if t is not resident}

    def _step_options(self) -> RunOptions:
        """The options of the next step: its own trace and output files."""
        step, options = self._steps, self.options
        return replace(
            options,
            trace=None
            if options.trace is None
            else options.trace.with_name(f"{options.trace.stem}.{step}.jsonl"),
            output_dir=None if options.output_dir is None else options.output_dir / str(step),
        )

    def run(
        self,
        kernel: str | KernelManifest,
        params: Mapping[str, object],
        inputs: Mapping[str, Array | Resident],
        *,
        check: bool = False,
        at: Mapping[str, int | Resident] | None = None,
    ) -> ChainStep:
        """Run one kernel on the chain's model.

        Plan the case; place it, each ``Resident`` input pinned at its rows;
        pack and write only the array inputs; write the registers; assemble
        and run to ``HALT``.

        Args:
            kernel: A kernel, or its name in the kernel tree.
            params: Its parameter values.
            inputs: Each input, as values or as an earlier step's output.
            check: Hold the outputs to their goldens (the kernel's reference,
                over the inputs, resident ones read back); an intermediate step
                need not, and its result has no comparisons.
            at: Base rows for regions this step writes (an array input, an
                output, a scratch region), by name, instead of first fit; or,
                for an output, a live ``Resident`` (a slice of a
                :meth:`reserve`'d tensor) to write into, laid out as the
                output is. The step's output is that resident; it, and the
                tensor it is a slice of, stay live, unless the step wrote
                other rows of that tensor: the target then stays on its own.

        Returns:
            The run, and its outputs as ``Resident`` tensors.

        Raises:
            ConfigurationError: An input is missing or names no input; an
                array input is not finite numbers of its shape; a
                ``Resident``'s pack, format or rows differ from what the kernel
                declares, or it moves an input ``kernel.toml`` pins to a row;
                or a ``Resident`` is stale (a later step placed a region over
                it) or another chain's; ``at`` names no tensor of the case (its
                ``when``), a resident input, or one ``kernel.toml`` pins elsewhere.
            PlanError: The case is wrong, a ``Resident`` overlaps another
                region (placement), or a region is pinned on a held resident.
        """
        manifest = default_registry().kernel(kernel) if isinstance(kernel, str) else kernel
        step = self._steps
        decl = CaseDecl(_STEP_CASE, MappingProxyType(dict(params)))
        plan = plan_case(manifest, params, self.format, case=decl)
        targets = self._targets(plan, at or {})
        placed = _checked_at(
            plan,
            {n: v.base_row if isinstance(v, Resident) else v for n, v in (at or {}).items()},
            inputs,
        )
        pinned, arrays = self._split_inputs(plan, inputs)
        _refuse_pinned_handover(plan, inputs)
        case = Case(
            name=_STEP_CASE,
            values=MappingProxyType(dict(params)),
            formats=(self.format,),
            inputs=MappingProxyType({}),
            expected=MappingProxyType({}),
            generator=None,
            tier="default",
            decl=decl,
        )
        if manifest.stages is None:
            assemble(plan, self._cache)  # a program that does not assemble fails here
        reserved = _reserved(self._held, inputs, targets)
        avoid: tuple[tuple[int, int], ...] = ()
        written = _regions_written(plan, pinned, placed, reserved)
        _check_reserved(plan, written, reserved)
        shared = SharedModel(
            self.model,
            MappingProxyType(arrays),
            MappingProxyType(pinned),
            check,
            MappingProxyType(placed),
            MappingProxyType(reserved),
            avoid,
            self._steps,
            MappingProxyType(self._hints({**targets, **_residents(inputs)})),
            frozenset(n for n, v in _residents(inputs).items() if v.kernel_written),
            frozenset(self._kept_ids),
            MappingProxyType(self._contents(plan, targets) if check else {}),
        )
        options = self._step_options()
        self._steps += 1
        writer = self._writer()
        try:
            result = run_kernel(
                manifest, case, self.format, options, cache=self._cache, shared=shared
            )
        finally:
            # Even when the step raised: it may have written its regions first.
            self._forget_written(targets, written)
        resident = {**_resident(result, plan, writer), **targets}
        if result.placement is None or not result.halted:
            resident = {}
        for name, produced in resident.items():
            _written_by_kernel(produced, result.table_ids.get(name))
        retags = tuple(
            Retag(step, manifest.name, name, was, now)
            for name, (was, now) in result.retagged.items()
        )
        self._retags.extend(retags)
        self._live.extend(t for t in resident.values() if not _among(t, targets.values()))
        return ChainStep(result, MappingProxyType(resident), retags)

    def _targets(self, plan: CasePlan, at: Mapping[str, int | Resident]) -> dict[str, Resident]:
        """The ``Resident`` values of ``at``: live, and laid out as the outputs."""
        targets = {n: v for n, v in at.items() if isinstance(v, Resident)}
        for name, target in targets.items():
            _check_layout(name, target, plan, role="output")
            if not self._is_live(target):
                raise ConfigurationError(
                    f"{plan.manifest.name}: at {name}'s resident tensor (rows {_rows(target)}) "
                    "is no longer in XMEM, or it is not this chain's"
                )
        return targets

    def _split_inputs(
        self, plan: CasePlan, inputs: Mapping[str, Array | Resident]
    ) -> tuple[dict[str, int], dict[str, Array]]:
        """The resident inputs' rows (checked live and laid out as declared),
        and the array inputs (checked)."""
        pinned: dict[str, int] = {}
        arrays: dict[str, Array] = {}
        for name, value in inputs.items():
            tensor = plan.manifest.tensors.get(name)
            if tensor is None or tensor.role != "input":
                # No input of the kernel: the runner names every wrong input.
                if isinstance(value, Resident):
                    pinned[name] = value.base_row
                else:
                    arrays[name] = value
            elif isinstance(value, Resident):
                _check_layout(name, value, plan)
                if not self._is_live(value):
                    raise ConfigurationError(
                        f"{plan.manifest.name}: input {name}'s resident tensor (rows "
                        f"{_rows(value)}) is no longer in XMEM: a later step wrote over it, "
                        "or it is not this chain's"
                    )
                pinned[name] = value.base_row
            else:
                arrays[name] = checked_input(plan, name, value)
        return pinned, arrays

    def _forget_written(self, targets: Mapping[str, Resident], written: list[Region]) -> None:
        """Drop the live residents a step wrote over. A target written into,
        and the tensor it is part of, stay, unless the step wrote other rows
        of that tensor; a target is then live in its own right."""

        def kept(t: Resident) -> bool:
            own = {n for n, target in targets.items() if _among(t, _lineage(target))}
            return not any(t.overlaps(r) for r in written if r.name not in own)

        self._live = [t for t in self._live if kept(t)]
        self._live.extend(t for t in targets.values() if not self._is_live(t))


def _residents(inputs: Mapping[str, Array | Resident]) -> dict[str, Resident]:
    return {n: v for n, v in inputs.items() if isinstance(v, Resident)}


def _written_by_kernel(resident: Resident, table_id: int | None) -> None:
    """Record that a kernel wrote ``resident`` with table ID ``table_id``: it,
    and the tensors it is a slice of, are kernel-written; a tensor whose parts
    have different IDs has none."""
    resident.provenance.kernel_written = True
    resident.provenance.table_id = table_id
    parent = resident.parent
    while parent is not None:
        if not parent.provenance.kernel_written:
            parent.provenance.table_id = table_id
        elif parent.provenance.table_id != table_id:
            parent.provenance.table_id = None
        parent.provenance.kernel_written = True
        parent = parent.parent


def _refuse_pinned_handover(plan: CasePlan, inputs: Mapping[str, Array | Resident]) -> None:
    """Refuse, before the step writes anything, a kernel-written resident on a
    pinned table (a tensor bound to ``CR0``)."""
    manifest = plan.manifest
    for name, value in inputs.items():
        if (
            isinstance(value, Resident)
            and value.kernel_written
            and manifest.abi.get(name, "").upper() in PINNED
        ):
            raise ConfigurationError(
                f"{manifest.name}: input {name} (rows {_rows(value)}) was written by a kernel "
                f"and {manifest.abi[name]} is a pinned table: a buffer is never handed over "
                "through a pinned table; copy it with Chain.write"
            )


def _checked_at(
    plan: CasePlan, at: Mapping[str, int], inputs: Mapping[str, Array | Resident]
) -> dict[str, int]:
    """``at``, once each name is a region the step writes and each row is a row."""
    manifest = plan.manifest
    for name, row in at.items():
        if name not in manifest.tensors:
            raise ConfigurationError(
                f"{manifest.name}: at names {name!r}, which is no tensor of this case "
                f"(tensors: {', '.join(manifest.tensors)})"
            )
        if isinstance(inputs.get(name), Resident):
            raise ConfigurationError(
                f"{manifest.name}: at names input {name}, which is resident: it stays where it is"
            )
        if not isinstance(row, int) or isinstance(row, bool) or row < 0:
            raise ConfigurationError(f"{manifest.name}: at {name} = {row!r}, not a row")
        pin = plan.pins.get(name)
        if pin is not None and pin != row:
            raise ConfigurationError(
                f"{manifest.name}: {name} is pinned to row {pin} in kernel.toml; at gives {row}"
            )
    return dict(at)


def _reserved(
    held: list[Resident],
    inputs: Mapping[str, Array | Resident],
    targets: Mapping[str, Resident],
) -> dict[str, tuple[int, int]]:
    """The rows of the held tensors a step may not place a region on: all of
    each, but the parts the step reads (its resident inputs) and writes (its
    ``at`` targets)."""
    used = [v for v in inputs.values() if isinstance(v, Resident)]
    used += list(targets.values())
    out: dict[str, tuple[int, int]] = {}
    for tensor in held:
        parts = [(tensor.base_row, tensor.base_row + tensor.rows)]
        for v in used:
            if not _related(tensor, v):
                continue
            lo, hi = v.base_row, v.base_row + v.rows
            parts = [
                piece
                for a, b in parts
                for piece in ((a, min(b, lo)), (max(a, hi), b))
                if piece[0] < piece[1]
            ]
        for a, b in parts:
            out[f"held tensor (rows {a}..{b - 1})"] = (a, b - a)
    return out


def _check_reserved(
    plan: CasePlan, written: list[Region], reserved: Mapping[str, tuple[int, int]]
) -> None:
    """Refuse a step whose writes reach a held tensor: a pinned region."""
    for region in written:
        for name, (base, rows) in reserved.items():
            if region.base_row < base + rows and base < region.end_row:
                tensor = plan.manifest.tensors[region.name]
                raise PlanError(
                    plan.manifest,
                    f"{tensor.section}.{tensor.name}.row",
                    f"{region.name} (rows {region.base_row}..{region.end_row - 1}) "
                    f"would write the {name}",
                )


def _host_values(values: Array, fmt: Variant) -> Array:
    """``values`` as whole rows of 128 elements, finite."""
    array = np.asarray(values, dtype=np.float64)
    per_row = LANES
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] != per_row:
        raise ConfigurationError(
            f"write: values of shape {array.shape}; rows of {per_row} {fmt.value} elements "
            f"take a (rows, {per_row}) array"
        )
    if not np.isfinite(array).all():
        raise ConfigurationError("write: the values are not all finite")
    return array


def _lineage(resident: Resident) -> list[Resident]:
    """``resident``, the tensor it is a slice of, that one's, and so on."""
    out = []
    current: Resident | None = resident
    while current is not None:
        out.append(current)
        current = current.parent
    return out


def _related(a: Resident, b: Resident) -> bool:
    """Whether ``a`` and ``b`` are parts of one tensor and share a row."""
    return (
        a.root() is b.root()
        and a.base_row < b.base_row + b.rows
        and b.base_row < a.base_row + a.rows
    )


def _among(resident: Resident, residents: Iterable[Resident]) -> bool:
    """Whether ``resident`` is one of ``residents`` (the object, not an equal one)."""
    return any(resident is t for t in residents)


def _rows(resident: Resident) -> str:
    return f"{resident.base_row}..{resident.base_row + resident.rows - 1}"


def _regions_written(
    plan: CasePlan,
    pinned: Mapping[str, int],
    placed: Mapping[str, int],
    reserved: Mapping[str, tuple[int, int]],
) -> list[Region]:
    """The rows a step may write: its regions (placed around the ``reserved``
    rows) but its resident inputs; none when placement refuses the step,
    which then fails before it writes."""
    tensors = plan.manifest.tensors
    try:
        placement = place(
            plan,
            {n: stored_rows(t, plan) for n, t in tensors.items()},
            pins={**pinned, **placed},
            reserved=reserved,
            resident=tuple(pinned),
        )
    except (ValueError, PlanError):
        return []
    return [r for r in placement.regions.values() if r.name not in pinned]


def _check_layout(name: str, value: Resident, plan: CasePlan, role: str = "input") -> None:
    manifest = plan.manifest
    tensor = manifest.tensors.get(name)
    if tensor is None or tensor.role != role:
        raise ConfigurationError(
            f"{manifest.name}: at {name} is a resident tensor, so {name} must be an output "
            "of this case, to write into it"
        )
    want = (tensor.pack, plan.format, stored_rows(tensor, plan))
    have = (value.pack, value.format, value.rows)
    pin = plan.pins.get(name)
    if pin is not None and value.base_row != pin:
        raise ConfigurationError(
            f"{manifest.name}: {role} {name} is pinned to row {pin} in kernel.toml; "
            f"the resident tensor is at row {value.base_row}"
        )
    if have != want:
        raise ConfigurationError(
            f"{manifest.name}: {role} {name} is laid out as pack={want[0]!r}, "
            f"format={want[1].value}, {want[2]} rows; the resident tensor is "
            f"pack={have[0]!r}, format={have[1].value}, {have[2]} rows"
        )


def _resident(result: RunResult, plan: CasePlan, step: int) -> Mapping[str, Resident]:
    """Each output of ``result`` (of its case: ``when``), where its run left it."""
    if result.placement is None or not result.halted:
        return MappingProxyType({})
    out = {}
    for tensor in plan.manifest.tensors.values():
        if tensor.role == "output":
            region = result.placement.region(tensor.name)
            out[tensor.name] = Resident(
                region.base_row,
                region.rows,
                tensor.pack,
                plan.format,
                step,
            )
    return MappingProxyType(out)
