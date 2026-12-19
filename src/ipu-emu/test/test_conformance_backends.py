"""The conformance suite on both backends (#352).

Every case runs on each backend by name, and its trace must be the stored
expected trace, record by record. It also runs on a ``LockstepModel``, which
steps the Python and the Rust backend side by side and compares every commit
record, observer report and the state after the run bit for bit (D11): the
state the trace does not show (registers no record wrote, XMEM beyond the
writes) must agree too.

Both backends run the faithful model (D8), so the target sets
``IPU_EMU_PROTOTYPING=0``.
"""

from __future__ import annotations

import conformance
import pytest
from parity_lockstep import LockstepModel

from ipu_emu.reference import ReferenceModel
from ipu_emu.trace import read_trace

CASES = conformance.cases(conformance.SUITE)


def _differs(case, trace) -> str | None:
    return conformance.first_difference(
        read_trace(case / "expected.trace.jsonl"), read_trace(trace)
    )


def test_the_suite_has_its_cases():
    assert len(CASES) > 100


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("case", CASES, ids=[case.name for case in CASES])
def test_each_backend_gives_the_expected_trace(case, backend, tmp_path):
    trace = tmp_path / "trace.jsonl"
    conformance.run_case(case, trace, ReferenceModel(backend=backend))
    assert _differs(case, trace) is None


@pytest.mark.parametrize("case", CASES, ids=[case.name for case in CASES])
def test_both_backends_step_alike(case, tmp_path):
    trace = tmp_path / "trace.jsonl"
    conformance.run_case(case, trace, LockstepModel())
    assert _differs(case, trace) is None
