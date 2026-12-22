"""Replay the crm golden vectors as a hardware bench would (issue #327).

The vectors are read back with ``json`` and raw bytes only, and run on
``ReferenceModel`` using what ``docs/content/kernels/golden-vectors.md`` tells a
bench to do: the mode from ``format``, the table set bound, each input's rows
(and metadata words) written at ``first_row``, the ``registers`` written, then
each program run in order. Every output's rows must then equal the
``expected_*`` files byte for byte. Nothing here uses the harness, so a manifest
that needs the harness's own knowledge to run fails here.

The registers a bench does not set (the LRs, the data registers) start at the
model's reset values, not at the harness's seeded garbage: the programs set
every LR they read, so those are don't-care, and this test is one run of that.

The small tar (:golden_vectors_small) holds a staged kernel, a scratchpad one
and a repeated read; if it is missing, collection fails rather than the test
silently checking nothing.
"""

import json
import tarfile
from pathlib import Path

import pytest

from ipu_emu.reference import ReferenceModel, RunState
from ipu_isa.formats import ElementFormat

ROW_BYTES = 128
MODES = {"e4": ElementFormat.NX8}  # the only format the vectors are written in


def _tar_path() -> Path:
    here = Path(__file__)
    for parent in (Path.cwd(), *here.parents):
        candidate = parent / "kernels/crm/golden_vectors_small.tar"
        if candidate.exists():
            return candidate
    raise FileNotFoundError("kernels/crm/golden_vectors_small.tar is not in the runfiles")


def _load() -> tuple[dict[str, bytes], dict[str, dict]]:
    with tarfile.open(_tar_path()) as tar:
        files = {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
    manifests = {
        name.removesuffix("/manifest.json"): json.loads(data)
        for name, data in files.items()
        if name.endswith("/manifest.json")
    }
    return files, manifests


FILES, MANIFESTS = _load()


def _replay(folder: str) -> tuple[ReferenceModel, dict]:
    doc = MANIFESTS[folder]
    model = ReferenceModel(MODES[doc["format"]])
    model.bind_tables({int(i): (t["first_row"], t["rows"]) for i, t in doc["table_set"].items()})
    for region in doc["regions"]:
        if region["role"] != "input":
            continue
        base = region["first_row"] * ROW_BYTES
        model.write_xmem(base, FILES[f"{folder}/{region['data']}"])
        meta = FILES[f"{folder}/{region['metadata']}"]
        for row in range(region["rows"]):
            word = int.from_bytes(meta[2 * row : 2 * row + 2], "little")
            model.write_xmem_metadata(base + row * ROW_BYTES, word)
    for register in doc["registers"]:
        assert register["register"].startswith("CR"), register
        model.write_register("cr", register["value"], int(register["register"][2:]))
    for program in doc["programs"]:
        model.load_program(FILES[f"{folder}/{program['file']}"])
        status = model.run().status
        assert status.state is RunState.HALTED, (folder, program["file"], status)
    return model, doc


def test_the_small_tar_holds_the_three_cases():
    assert set(MANIFESTS) == {"handoff/fits", "scratchpad/fits", "crm_repeat_fits/default"}


@pytest.mark.parametrize("folder", sorted(MANIFESTS))
def test_the_programs_reproduce_every_expected_output_byte_for_byte(folder):
    model, doc = _replay(folder)
    outputs = [r for r in doc["regions"] if r["role"] == "output"]
    assert outputs
    for region in outputs:
        base = region["first_row"] * ROW_BYTES
        want = FILES[f"{folder}/{region['data']}"]
        assert model.read_xmem(base, region["rows"] * ROW_BYTES) == want, (folder, region["name"])
        meta = FILES[f"{folder}/{region['metadata']}"]
        got = [
            model.read_xmem_metadata(base + row * ROW_BYTES).to_bytes(2, "little")
            for row in range(region["rows"])
        ]
        assert b"".join(got) == meta, (folder, region["name"])


@pytest.mark.parametrize("folder", sorted(MANIFESTS))
def test_the_manifest_records_the_case_parameters(folder):
    params = MANIFESTS[folder]["params"]
    assert params and all(isinstance(v, (int, float)) for v in params.values())
