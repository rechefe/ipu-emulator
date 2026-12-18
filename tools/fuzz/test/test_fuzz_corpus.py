"""The regression corpus (``tools/fuzz/corpus``): every saved case runs on the
Python and Rust backends and they agree."""

from __future__ import annotations

from pathlib import Path

import pytest

from ipu_fuzz.campaign import CORPUS_DIR, Campaign
from ipu_fuzz.case import load_case
from ipu_fuzz.pool import build_pool

CASES = sorted(Path(CORPUS_DIR).glob("*.json"))


@pytest.fixture(scope="module")
def campaign() -> Campaign:
    return Campaign(build_pool())


def test_corpus_is_not_empty() -> None:
    assert CASES, f"no case files in {CORPUS_DIR}"


@pytest.mark.parametrize("path", CASES, ids=[p.stem for p in CASES])
def test_case_agrees(campaign: Campaign, path: Path) -> None:
    case = load_case(path.read_text(encoding="utf-8"))
    result = campaign.compare(case)
    assert result.divergence is None, (
        f"{path}: {result.divergence}\n{case.listing(campaign.capabilities.presets)}"
    )
