"""A fuzz campaign on the Python and Rust backends. The target sets its cycle
budget and chunks (``IPU_FUZZ_CYCLES``, ``IPU_FUZZ_CHUNKS``) and its default
seed (``IPU_FUZZ_DEFAULT_SEED``); ``--test_env=IPU_FUZZ_SEED=<n>`` runs another
seed. A short campaign runs in the default tier, the gate's 10M cycles nightly,
in chunks that the target's shards share. Chunk ``k`` runs cases
``k * CHUNK_STRIDE, ...`` of the seed, so the chunks never repeat a case.

Each chunk prints the cycles it measured and writes them, with its seed and
chunk number, to ``fuzz-chunk-<k>.json`` in the test's undeclared outputs
(README.md, "Targets"). A mismatch fails the test with the shrunk case, saved
to the undeclared outputs for the corpus."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from ipu_fuzz.campaign import GATE_CYCLES, Budget, Campaign, failure_dir, failure_message
from ipu_fuzz.pool import build_pool

SEED = int(os.environ.get("IPU_FUZZ_SEED") or os.environ.get("IPU_FUZZ_DEFAULT_SEED", "0"))
CYCLES = int(os.environ.get("IPU_FUZZ_CYCLES", "20000"))
CHUNKS = int(os.environ.get("IPU_FUZZ_CHUNKS", "1"))
#: The case numbers between two chunks' first cases.
CHUNK_STRIDE = 1 << 32


@pytest.fixture(scope="module")
def campaign() -> Campaign:
    return Campaign(build_pool())


def _write_chunk(chunk: int, record: dict[str, object]) -> Path | None:
    outputs = os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR")
    if not outputs:
        return None
    path = Path(outputs) / f"fuzz-chunk-{chunk:03d}.json"
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("chunk", range(CHUNKS))
def test_campaign_finds_no_mismatch(campaign: Campaign, chunk: int) -> None:
    budget = -(-CYCLES // CHUNKS)
    first = chunk * CHUNK_STRIDE
    report = campaign.run(SEED, Budget(cycles=budget), first=first)
    print(report.summary())
    record = {
        "seed": SEED,
        "chunk": chunk,
        "chunks": CHUNKS,
        "first_case": first,
        "cases": report.cases,
        "cycles": report.cycles,
        "budget_cycles": budget,
        "mismatches": 0 if report.failure is None else 1,
        "endings": dict(report.endings),
    }
    saved = _write_chunk(chunk, record)
    print(
        f"chunk {chunk + 1} of {CHUNKS}, seed {SEED}: measured {report.cycles:,} cycles compared "
        f"({100 * report.cycles / GATE_CYCLES:.2f}% of the gate); "
        f"written to {saved or '(no TEST_UNDECLARED_OUTPUTS_DIR)'}"
    )
    if report.failure is not None:
        pytest.fail(failure_message(report.failure, report.failure.save(failure_dir())))
    assert report.cycles >= budget
