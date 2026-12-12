"""The crm golden vectors (:golden_vectors, issue #327), read as a bench reads them:
the tar, ``json`` and raw bytes, no harness.

This is the nightly tier's: the tar holds every E4 case (40 MB, minutes to
write). The default tier replays three small cases in test_replay_golden_vectors.py.

The tar is data of this target: if it is missing, collection fails rather than
the tests silently checking nothing.
"""

import json
import tarfile
from pathlib import Path

import pytest

#: XMEM's rows in NX8 flat addressing (16 banks x 1024 rows); a table past it must spill.
XMEM_ROWS = 16384
ROW_BYTES = 128
BANK_ROWS = 1024


def _tar_path() -> Path:
    # The runfiles link this file to the source tree, so look from the working
    # directory (the runfiles root under Bazel) and from the unresolved path.
    here = Path(__file__)
    for parent in (Path.cwd(), *here.parents):
        candidate = parent / "kernels/crm/golden_vectors.tar"
        if candidate.exists():
            return candidate
    raise FileNotFoundError("kernels/crm/golden_vectors.tar is not in the runfiles")


@pytest.fixture(scope="module")
def vectors():
    with tarfile.open(_tar_path()) as tar:
        files = {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
    manifests = {
        name.removesuffix("/manifest.json"): json.loads(data)
        for name, data in files.items()
        if name.endswith("/manifest.json")
    }
    return files, manifests


def test_every_kernel_and_registry_entry_has_a_case(vectors):
    _, manifests = vectors
    kernels = {name.split("/")[0] for name in manifests}
    assert kernels >= {
        "handoff",
        "scratchpad",
        "crm_stream_matmul",
        "crm_stream_2x",
        "crm_repeat_fits",
        "crm_repeat_spills",
        "crm_repeat_2x",
        "crm_strided_pages",
    }


def test_every_listed_file_is_there_and_holds_whole_rows(vectors):
    files, manifests = vectors
    for folder, doc in manifests.items():
        assert doc["schema"] == "ipu-golden-vector/1"
        assert doc["format"] == "e4" and doc["row_bytes"] == ROW_BYTES
        for program in doc["programs"]:
            assert files[f"{folder}/{program['file']}"], folder
        for region in doc["regions"]:
            data = files[f"{folder}/{region['data']}"]
            assert len(data) == region["rows"] * ROW_BYTES, (folder, region["name"])
            meta = files[f"{folder}/{region['metadata']}"]
            assert len(meta) == region["rows"] * 2, (folder, region["name"])


def test_the_table_set_holds_every_table(vectors):
    _, manifests = vectors
    for folder, doc in manifests.items():
        for table in doc["tables"]:
            entry = doc["table_set"][str(table["table_id"])]
            assert entry["first_row"] <= table["first_row"], folder
            assert entry["rows"] >= table["rows"], folder
        registers = {r["register"]: r["value"] for r in doc["registers"]}
        for table in doc["tables"]:
            if table["cr"] != 0:  # CR0 is hardwired to table 0 and holds no ID
                assert registers[f"CR{table['cr']}"] == table["table_id"], (folder, table["name"])


@pytest.mark.parametrize(
    ("folder", "table"),
    [
        ("crm_stream_matmul/default", "w"),
        ("crm_stream_2x/default", "w"),
        ("crm_repeat_spills/default", "w"),
        ("crm_repeat_2x/default", "w"),
        ("crm_strided_pages/default", "w"),
        ("handoff/default", "mid"),
        ("handoff/twice", "mid"),
    ],
)
def test_the_big_cases_have_a_table_larger_than_xmem(vectors, folder, table):
    _, manifests = vectors
    big = [t for t in manifests[folder]["tables"] if t["name"] == table]
    assert big and all(t["rows"] > XMEM_ROWS for t in big)


def test_the_scratchpad_default_leaves_banks_for_x_and_y_and_stays_resident(vectors):
    _, manifests = vectors
    (pad,) = (t for t in manifests["scratchpad/default"]["tables"] if t["name"] == "pad")
    assert pad["whole_run"]
    assert pad["rows"] == 14 * BANK_ROWS  # x and y stream through the other two banks


def test_a_streamed_table_declares_its_reach_back(vectors):
    _, manifests = vectors
    (w,) = (t for t in manifests["crm_stream_matmul/default"]["tables"] if t["name"] == "w")
    assert (w["repetitions"], w["jump_back"]) == (1, 32)
