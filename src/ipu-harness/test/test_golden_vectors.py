"""Golden vectors (``ipu_harness.golden_vectors``): a case's files, read back
with numpy and json only, as a bench would read them.

No torch: the scale kernel's cases carry expected files.
"""

from __future__ import annotations

import json
import tarfile

import numpy as np
from scale_kernel import write_scale

from ipu_harness import golden_vectors
from ipu_harness.cases import expand
from ipu_harness.variants import variant


def test_a_case_is_exported_as_json_and_raw_files(tmp_path):
    manifest = write_scale(tmp_path / "k", with_reference=False)
    case = next(c for c in expand(manifest) if c.name == "one_row")
    folder = tmp_path / "out"
    path = golden_vectors.export_case(manifest, case, variant("e4"), folder)

    doc = json.loads(path.read_text())
    assert doc["schema"] == golden_vectors.SCHEMA
    assert (doc["kernel"], doc["case"], doc["format"], doc["row_bytes"]) == (
        "scale",
        "one_row",
        "e4",
        128,
    )
    (program,) = doc["programs"]
    assert (folder / program["file"]).read_bytes()
    regions = {r["name"]: r for r in doc["regions"]}
    assert set(regions) == {"x", "y"}
    x, y = regions["x"], regions["y"]
    assert x["role"] == "input" and y["role"] == "output"
    assert len((folder / x["data"]).read_bytes()) == x["rows"] * 128
    assert len((folder / y["data"]).read_bytes()) == y["rows"] * 128
    assert len((folder / y["metadata"]).read_bytes()) == y["rows"] * 2  # one 16-bit word per row


def test_the_table_set_names_each_tables_rows(tmp_path):
    manifest = write_scale(tmp_path / "k", with_reference=False)
    case = next(c for c in expand(manifest) if c.name == "default")
    path = golden_vectors.export_case(manifest, case, variant("e4"), tmp_path / "out")
    doc = json.loads(path.read_text())
    tables = {t["name"]: t for t in doc["tables"]}
    assert set(tables) == {"x", "y"}
    for table in tables.values():
        entry = doc["table_set"][str(table["table_id"])]
        assert entry["first_row"] == table["first_row"]
        assert entry["rows"] == table["rows"] + table["overhead_rows"]
    registers = {r["register"]: r["value"] for r in doc["registers"]}
    assert registers["CR2"] == tables["x"]["table_id"]  # [abi] x = "CR2" holds the table ID
    assert registers["CR3"] == tables["y"]["table_id"]


def test_the_expected_output_is_not_the_zero_row(tmp_path):
    manifest = write_scale(tmp_path / "k", with_reference=False)
    case = next(c for c in expand(manifest) if c.name == "one_row")
    folder = tmp_path / "out"
    doc = json.loads(golden_vectors.export_case(manifest, case, variant("e4"), folder).read_text())
    y = next(r for r in doc["regions"] if r["name"] == "y")
    rows = np.frombuffer((folder / y["data"]).read_bytes(), dtype=np.uint8).reshape(-1, 128)
    x = next(r for r in doc["regions"] if r["name"] == "x")
    xrows = np.frombuffer((folder / x["data"]).read_bytes(), dtype=np.uint8).reshape(-1, 128)
    assert rows.shape == xrows.shape == (1, 128)
    assert rows.any()  # y = x * -3 is not the zero row


def test_main_writes_a_tar_of_every_default_case(tmp_path):
    write_scale(tmp_path / "k", with_reference=False)
    output = tmp_path / "vectors.tar"
    kernel = tmp_path / "k" / "elementwise" / "scale"
    assert golden_vectors.main([str(output), str(kernel)]) == 0
    with tarfile.open(output) as tar:
        names = tar.getnames()
    for case in ("default", "one_row", "mine"):
        assert f"scale/{case}/manifest.json" in names
