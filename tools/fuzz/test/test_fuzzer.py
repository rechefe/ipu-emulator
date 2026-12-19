"""The fuzzer: its pool is the spec's instructions the Rust backend has ported,
it is deterministic for a seed, and a divergence (faked by a stub backend, as
the real backends agree) is shrunk, reported with its first differing cycle
and field, and saved as a corpus case that replays."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any

import pytest

from ipu_emu.reference import ConfigurationError, ReferenceModel
from ipu_fuzz.campaign import (
    MAX_IDLE_CASES,
    Budget,
    Campaign,
    StalledCampaignError,
    python_backend,
)
from ipu_fuzz.case import FuzzCase, Op, RegisterPreset, draw_case, load_case
from ipu_fuzz.compare import ENDINGS, FuzzModel
from ipu_fuzz.pool import Pool, build_pool
from ipu_fuzz.shrink import shrink
from ipu_gen.rust_tables import parse_handlers, rust_module
from ipu_isa.formats import ElementFormat
from ipu_isa.slots import Slot
from ipu_isa.view import isa

HANDLERS = Path("src/ipu-emu/rust/core/src/slots")


@pytest.fixture(scope="module")
def pool() -> Pool:
    return build_pool()


def _handled() -> set[tuple[str, str]]:
    """(slot, mnemonic) of every spec instruction with a Rust handler, read
    from the handler sources: an independent account of the ported list."""
    handlers = {
        p.stem: parse_handlers(p.read_text(encoding="utf-8")) for p in HANDLERS.glob("*.rs")
    }
    view = isa()
    return {
        (slot.value, i.mnemonic)
        for slot in view.layout.layout_order
        for i in view.instructions(slot)
        if i.execute_fn in handlers.get(rust_module(slot), {}) and i.mnemonic.upper() != "NOP"
    }


#: A handler or fault predicate definition, by a plain line match: not
#: ``parse_handlers``' parser.
_FN_EXECUTE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?fn\s+((?:execute|check)_\w+)", re.MULTILINE)


def test_handler_parser_finds_every_handler() -> None:
    # _handled() trusts parse_handlers; a line-by-line count checks it found them all.
    files = sorted(HANDLERS.glob("*.rs"))
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        plain = _FN_EXECUTE.findall(text)
        assert len(plain) == len(parse_handlers(text)), path
        assert set(plain) == set(parse_handlers(text)), path


def _drawn(pool: Pool) -> set[tuple[str, str]]:
    return {(slot.value, op.mnemonic) for slot, ops in pool.ops.items() for op in ops}


def test_pool_is_the_spec_instructions_with_a_rust_handler(pool: Pool) -> None:
    assert HANDLERS.is_dir()
    assert _drawn(pool) == _handled()
    assert _drawn(pool), "the Rust backend ports at least HALT"


def test_pool_grows_with_the_ported_list() -> None:
    everything = build_pool(lambda _instruction: True)
    view = isa()
    spec = {
        (slot.value, i.mnemonic)
        for slot in view.layout.layout_order
        for i in view.instructions(slot)
        if i.mnemonic.upper() != "NOP"
    }
    assert _drawn(everything) == spec
    assert set(everything.formats) == {ElementFormat.NX8, ElementFormat.FP32}


def test_cases_are_deterministic_for_a_seed(pool: Pool) -> None:
    first = [draw_case(pool, 11, k).dumps() for k in range(40)]
    assert first == [draw_case(pool, 11, k).dumps() for k in range(40)]
    assert first != [draw_case(pool, 12, k).dumps() for k in range(40)]
    one = Campaign(pool).run(11, Budget(cases=25))
    two = Campaign(pool).run(11, Budget(cases=25))
    assert (one.cases, one.cycles, one.failure) == (two.cases, two.cycles, two.failure)


def test_case_file_round_trips(pool: Pool) -> None:
    for k in range(20):
        case = draw_case(pool, 3, k)
        again = load_case(case.dumps())
        assert again == case
        assert again.words() == case.words()


class _HaltLate:
    """A fake backend: the Python model, but a HALT word from cycle 2 on
    reports the wrong next PC."""

    def __init__(self, fmt: ElementFormat) -> None:
        self._model = ReferenceModel(fmt, backend="python")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def step(self) -> Any:
        record = self._model.step()
        if record.outcome == "halt" and record.cycle >= 2:
            return dataclasses.replace(record, pc_after=record.pc_after + 1)
        return record


def _stub(fmt: ElementFormat) -> FuzzModel:
    return _HaltLate(fmt)  # type: ignore[return-value]


def test_a_divergence_is_shrunk_reported_and_saved(pool: Pool, tmp_path: Path) -> None:
    campaign = Campaign(pool, python_backend, _stub)
    report = campaign.run(5, Budget(cases=500))
    failure = report.failure
    assert failure is not None, report.summary()
    assert "MISMATCH" in report.summary()

    # Shrunk to the minimum: two idle words, then a word holding only HALT.
    shrunk = failure.shrunk
    assert [len(word) for word in shrunk.program] == [0, 0, 1]
    assert shrunk.program[2][0].mnemonic == "HALT"
    assert (shrunk.registers, shrunk.xmem) == ((), ())
    assert len(failure.original.program) >= len(shrunk.program)

    # The first differing cycle and field.
    divergence = failure.divergence
    assert (divergence.phase, divergence.cycle, divergence.field) == ("step", 2, "record.pc_after")
    assert divergence.other == divergence.expected + 1
    text = failure.text()
    assert "at cycle 2" in text and "pc_after" in text and "HALT" in text

    # Saved as a corpus case: it replays the divergence, and the real backends agree on it.
    saved = failure.save(tmp_path)
    case = load_case(saved.read_text(encoding="utf-8"))
    assert case == shrunk
    assert "divergence" in case.origin
    assert campaign.compare(case).divergence == divergence
    assert Campaign(pool).compare(case).divergence is None


def test_presets_and_final_state_are_compared_where_both_port_them(pool: Pool) -> None:
    # Python against Python ports everything: presets and final state are compared.
    campaign = Campaign(pool, python_backend, _stub)
    assert campaign.capabilities.presets and campaign.capabilities.final_state
    case = FuzzCase(ElementFormat.NX8, ((), ()))
    assert campaign.compare(case).divergence is None


class _Refusing:
    """A fake backend: the Python model, but every program load is refused."""

    def __init__(self, fmt: ElementFormat) -> None:
        self._model = ReferenceModel(fmt, backend="python")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def load_program(self, words: list[int]) -> None:
        raise ConfigurationError("refused")


class _Broken(_Refusing):
    """A fake backend whose step has a bug: it raises a non-API error."""

    def load_program(self, words: list[int]) -> None:
        self._model.load_program(words)

    def step(self) -> Any:
        raise RuntimeError("harness bug")


class _Overflowing(_Broken):
    """A fake backend whose step raises ``OverflowError``, as ``ACTIVATE.EXACT``
    does for a result outside FP32's range."""

    def step(self) -> Any:
        raise OverflowError("float too large to pack with f format")


class _OverflowingLoad(_Refusing):
    """A fake backend whose ``load_program`` raises ``OverflowError``: a bug."""

    def load_program(self, words: list[int]) -> None:
        raise OverflowError("not from a step")


def _overflowing(fmt: ElementFormat) -> FuzzModel:
    return _Overflowing(fmt)  # type: ignore[return-value]


def _overflowing_load(fmt: ElementFormat) -> FuzzModel:
    return _OverflowingLoad(fmt)  # type: ignore[return-value]


def _refusing(fmt: ElementFormat) -> FuzzModel:
    return _Refusing(fmt)  # type: ignore[return-value]


def _broken(fmt: ElementFormat) -> FuzzModel:
    return _Broken(fmt)  # type: ignore[return-value]


_HALT = FuzzCase(ElementFormat.NX8, ((Op(Slot.COND, 0, "HALT"),),))


def test_the_same_api_error_on_both_ends_the_case_as_raised(pool: Pool) -> None:
    result = Campaign(pool, _refusing, _refusing).compare(_HALT)
    assert (result.cycles, result.divergence, result.ending) == (0, None, "raised")


def test_a_non_api_error_propagates_even_when_both_raise_it(pool: Pool) -> None:
    with pytest.raises(RuntimeError, match="harness bug"):
        Campaign(pool, _broken, _broken).compare(_HALT)


def test_an_overflow_error_is_behaviour_only_in_a_step(pool: Pool) -> None:
    result = Campaign(pool, _overflowing, _overflowing).compare(_HALT)
    assert (result.cycles, result.divergence, result.ending) == (1, None, "raised")
    with pytest.raises(OverflowError, match="not from a step"):
        Campaign(pool, _overflowing_load, _overflowing_load).compare(_HALT)


#: The campaign that pins the draws' reach: a fixed seed and case count.
REACH_SEED, REACH_CASES = 345, 300
#: The AAQ instructions, whose operands draws must make valid to retire them.
AAQ = ("aaq LD.LUT", "aaq ACTIVATE.QUANTIZE", "aaq_exact ACTIVATE.EXACT")


def test_every_pool_instruction_retires_and_most_cases_run(pool: Pool) -> None:
    """The pool is executed, not only drawn: every instruction is in a word
    that retires, the AAQ instructions in many cases, and fewer than half the
    cases end on an error the API raises (a refused load or an invalid CR)."""
    report = Campaign(pool).run(REACH_SEED, Budget(cases=REACH_CASES))
    assert report.failure is None
    assert [name for name in pool.names() if not report.retired_cases.get(name)] == []
    for name in AAQ:
        assert report.retired_cases[name] >= 10, (name, report.retired_cases[name])
    assert report.endings.get("raised", 0) < REACH_CASES // 2, report.endings


def test_a_campaign_that_compares_no_cycles_fails_instead_of_hanging(pool: Pool) -> None:
    campaign = Campaign(pool, _refusing, _refusing)
    with pytest.raises(StalledCampaignError, match="0 cycles"):
        campaign.run(1, Budget(cycles=1000))
    with pytest.raises(StalledCampaignError):
        campaign.run(1, Budget(cases=MAX_IDLE_CASES))


def test_the_summary_counts_how_cases_ended(pool: Pool) -> None:
    report = Campaign(pool).run(11, Budget(cases=25))
    assert set(report.endings) <= set(ENDINGS)
    assert sum(report.endings.values()) == report.cases == 25
    assert report.endings.get("diverged", 0) == 0
    line = next(x for x in report.summary().splitlines() if x.startswith("case endings:"))
    for ending in ENDINGS:
        assert f"{ending} {report.endings.get(ending, 0)}" in line


def test_a_mismatch_is_logged_before_shrinking(pool: Pool) -> None:
    logged: list[str] = []

    def log(text: str) -> None:
        logged.append(text)
        raise KeyboardInterrupt  # stands in for a timeout: the shrinker never runs

    campaign = Campaign(pool, python_backend, _stub, log=log)
    with pytest.raises(KeyboardInterrupt):
        campaign.run(5, Budget(cases=500))
    assert len(logged) == 1
    assert "seed 5, case " in logged[0] and "before shrinking" in logged[0]
    assert "record.pc_after" in logged[0] and "HALT" in logged[0]


def test_the_shrinker_stops_at_its_time_budget_with_the_best_so_far() -> None:
    ticks = iter(range(1_000_000))
    case = FuzzCase(ElementFormat.NX8, ((), (), (), (Op(Slot.COND, 0, "HALT"),)))
    shrunk = shrink(
        case,
        lambda c: len(c.program) >= 1,
        (ElementFormat.NX8,),
        max_seconds=3,
        clock=lambda: next(ticks),
    )
    assert shrunk.cut == "time"
    assert 0 < shrunk.tries < 3
    assert len(shrunk.case.program) < len(case.program)


def test_the_shrinker_tries_the_pools_first_format() -> None:
    case = FuzzCase(ElementFormat.NX8, ((Op(Slot.COND, 0, "HALT"),),))
    formats = (ElementFormat.FP32, ElementFormat.NX8)
    shrunk = shrink(case, lambda c: len(c.program) == 1, formats)
    assert (shrunk.case.fmt, shrunk.cut) == (ElementFormat.FP32, None)


def test_presets_that_are_not_written_are_marked_in_the_listing() -> None:
    case = FuzzCase(ElementFormat.NX8, ((),), (RegisterPreset("cr", 3, 7),))
    assert "(not applied: not ported)" not in case.listing()
    assert "CR3 = 0x00000007  (not applied: not ported)" in case.listing(presets_applied=False)
