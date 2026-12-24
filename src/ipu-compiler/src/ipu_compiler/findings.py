"""What the report flags about each step beyond its banks: its program's
IMEM words, whether ``assemble --target hardware`` takes it, whether its
kernel has an NX8 port, tables re-streamed from DRAM, a prefetch that does not
fit. The bank budget itself is :mod:`ipu_compiler.memory`'s."""

from __future__ import annotations

from ipu_as.session import AssemblerError, AssemblySession
from ipu_compiler.memory import Hardware, StepTables, bank_scan
from ipu_compiler.units import Plan
from ipu_harness.assembly import AssemblyCache, assemble

__all__ = ["annotate", "map_tables"]


def map_tables(plan: Plan, hw: Hardware | None = None) -> list[StepTables]:
    """:func:`~ipu_compiler.memory.bank_scan` with :func:`annotate`'s findings."""
    hw = hw or Hardware()
    return annotate(bank_scan(plan, hw), hw)


def annotate(tables: list[StepTables], hw: Hardware) -> list[StepTables]:
    """Each step's program assembled for its IMEM words, and the report's
    findings set on ``tables`` (returned)."""
    programs = AssemblyCache()  # one encoding per distinct rendered program
    found: dict[tuple[object, ...], tuple[int, str]] = {}  # by kernel and params
    refused: dict[str, tuple[str, ...]] = {}  # by rendered program
    for st in tables:
        case = st.step.case
        key = (case.manifest.name, case.format, *sorted(case.params.items()))
        if key not in found:
            result = assemble(case, programs)
            found[key] = len(result.words), result.rendered
            if result.rendered not in refused:
                refused[result.rendered] = _hardware_refusal(result.rendered)
        st.words, rendered = found[key]
        st.emulator_only = refused[rendered]
        st.findings = [*st.errors, *_findings(st, hw)]
    return tables


def _hardware_refusal(rendered: str) -> tuple[str, ...]:
    """Why ``assemble --target hardware`` refuses the program (emulator-only
    slots), or nothing."""
    try:
        AssemblySession(rendered).assemble("hardware")
    except AssemblerError as error:
        return (str(error).splitlines()[0],)
    return ()


def _findings(st: StepTables, hw: Hardware) -> list[str]:
    out = []
    if st.words > hw.imem_words:
        out.append(f"program {st.words} words > IMEM {hw.imem_words}")
    if not any(f.nx8 for f in st.step.manifest.formats):
        out.append("declares FP32 only: no NX8 variant yet")
    if st.emulator_only:
        out.append(f"--target hardware refuses it: {st.emulator_only[0]}")
    if st.unfetched:
        out.append(f"no banks for {st.unfetched} of the next step's prefetch: its fetches wait")
    for t in st.tables:
        if t.kind == "read_write" and not t.resident:
            out.append(
                f"{t.tensor} streams a cache in and out in one table: cache-unit.md has no such "
                "table type (the DMA fills or drains one)"
            )
        if t.kind == "read_only" and t.loads > 1:
            out.append(f"{t.tensor} does not fit XMEM: re-streamed from DRAM {t.loads} times")
        if t.kind == "write_only" and t.loads > 1:
            out.append(
                f"{t.tensor} is written in {t.loads} passes and its banks do not hold them: "
                "each one drains it to DRAM"
            )
    return out
