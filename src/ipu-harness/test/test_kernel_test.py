"""The entry of every ipu_kernel() target (E06-13), run as Bazel runs it.

``main(toml, shim, suite, goldens, *args)`` with ``BAZEL_TEST`` set runs the
generated tests (or the folder's own) through the real rules_python_pytest
shim; with ``BUILD_WORKING_DIRECTORY`` set it runs the CLI. Each test works on
a copy of //kernels/elementwise/scale, so it can plant files, and builds its
golden archive as the Bazel actions do (``ipu_harness.goldens``).
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from ipu_harness import kernel_test
from ipu_harness.family import load_kernel
from ipu_harness.golden_evaluate import write_archive
from ipu_harness.goldens import write_request
from ipu_harness.kernel_bin import default_bin

#: Bazel runs the test from the runfiles root of the main repository.
SCALE = Path.cwd() / "kernels" / "elementwise" / "scale"
SHIM = os.path.abspath(os.environ["PYTEST_SHIM"])

#: Bazel's variables of a test run, cleared so each test sets its own.
_BAZEL = ("TESTBRIDGE_TEST_ONLY", "TEST_SHARD_INDEX", "TEST_TOTAL_SHARDS", "XML_OUTPUT_FILE")


@pytest.fixture
def scale(tmp_path, monkeypatch):
    directory = tmp_path / "elementwise" / "scale"
    shutil.copytree(SCALE, directory)
    for name in _BAZEL:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("BAZEL_TEST", "1")
    monkeypatch.delenv("BUILD_WORKING_DIRECTORY", raising=False)
    monkeypatch.delenv("TEST_SHARD_STATUS_FILE", raising=False)
    return directory


RUN = "//kernels/elementwise/scale:run"


def _goldens(kernel: str, tier: str = "default") -> str:
    """The kernel's golden archive of ``tier``, built as its Bazel actions build it."""
    out = Path(tempfile.mkdtemp(dir=os.environ.get("TEST_TMPDIR")))
    write_request(out / "request.zip", load_kernel(kernel), tier, RUN)
    write_archive(out / "request.zip", out / "goldens.zip")
    return str(out / "goldens.zip")


def _test(directory: Path, tier: str = "default", *args: str) -> int:
    toml = str(directory / "kernel.toml")
    goldens = kernel_test.NO_GOLDENS if tier == "own" else _goldens(str(directory), tier)
    return kernel_test.main([toml, SHIM, tier, goldens, "-v", *args])


def test_every_case_in_every_format(scale, capsys):
    # scale is FP32 only (ADR 0007): one run a case.
    assert _test(scale) == 0
    out = capsys.readouterr().out
    for case in ("default", "one_row", "mine"):
        assert f"test_case[{case}-fp32] PASSED" in out
    for rows in (1, 7, 33, 128):
        assert f"test_case[sweep[rows={rows}]-fp32] PASSED" in out
    assert out.count(" PASSED") == 7


def test_a_wrong_program_names_the_case_format_index_and_tier(scale, capsys):
    asm = scale / "scale.asm"
    asm.write_text(asm.read_text().replace("MULT.VE LR0 {{ cr.s }}", "MULT.VE LR0 CR1"))  # y = x
    assert _test(scale) != 0
    out = capsys.readouterr().out
    assert "test_case[default-fp32] FAILED" in out
    assert "scale/default/fp32: FAIL" in out and "y: FAIL at EXACT" in out
    assert "worst at [" in out


def test_the_folders_own_tests_run_in_their_own_target(scale, capsys):
    (scale / "helpers.py").write_text("WANT = ['default', 'one_row']\n")
    (scale / "test_extra.py").write_text(
        "from helpers import WANT\n\n\n"
        "def test_extra(kernel, cases, run_case):\n"
        "    assert kernel.name == 'scale'\n"
        "    assert [c.name for c in cases][:2] == WANT\n"
        "    assert run_case(cases[1], cases[1].formats[0]).passed\n"
    )
    assert _test(scale, "own") == 0
    out = capsys.readouterr().out
    assert "test_extra.py::test_extra PASSED" in out and "test_case[" not in out
    for tier in ("default", "nightly"):  # not in the case targets
        assert _test(scale, tier) == 0
        assert "test_extra" not in capsys.readouterr().out


def test_the_generated_tests_run_without_torch(scale, capsys, monkeypatch):
    goldens = _goldens(str(scale))
    monkeypatch.setitem(sys.modules, "torch", None)  # import torch raises ImportError
    toml = str(scale / "kernel.toml")
    assert kernel_test.main([toml, SHIM, "default", goldens, "-v"]) == 0
    assert capsys.readouterr().out.count(" PASSED") == 7


def test_nightly_cases_run_only_in_the_nightly_target(scale, capsys):
    toml = scale / "kernel.toml"
    toml.write_text(toml.read_text() + '\n[cases.big]\nrows = 64\ns = 2.0\ntier = "nightly"\n')
    assert _test(scale) == 0
    assert "test_case[big-" not in capsys.readouterr().out
    assert _test(scale, "nightly") == 0
    out = capsys.readouterr().out
    assert "test_case[big-fp32] PASSED" in out and "test_case[default-" not in out


def test_shards_split_the_runs(scale, capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("TEST_TOTAL_SHARDS", "3")
    monkeypatch.setenv("TEST_SHARD_STATUS_FILE", str(tmp_path / "shard"))
    passed = 0
    for shard in range(3):
        monkeypatch.setenv("TEST_SHARD_INDEX", str(shard))
        assert _test(scale) == 0
        passed += capsys.readouterr().out.count(" PASSED")
    assert passed == 7


def test_a_test_filter_selects_runs(scale, capsys, monkeypatch):
    monkeypatch.setenv("TESTBRIDGE_TEST_ONLY", "one_row")
    assert _test(scale) == 0
    out = capsys.readouterr().out
    assert out.count(" PASSED") == 1 and "test_case[default-" not in out


def test_bazel_run_runs_the_cli_on_the_archive(scale, capsys, monkeypatch, tmp_path):
    goldens = _goldens(str(scale))
    monkeypatch.setenv("BUILD_WORKING_DIRECTORY", str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch", None)
    toml = str(scale / "kernel.toml")
    case = ["--case", "one_row", "--format", "fp32"]
    assert kernel_test.main([toml, SHIM, "default", goldens, *case]) == 0
    [line] = capsys.readouterr().out.splitlines()
    assert line.startswith("scale/one_row/fp32: PASS  cycles=") and "MAC util=" in line
    # Another input: no golden in the archive, so the error names :run.
    np.save(tmp_path / "x.npy", np.ones((1, 128)))
    assert kernel_test.main([toml, SHIM, "default", goldens, *case, "--input", "x=x.npy"]) == 1
    assert f"bazel run {RUN} -- " in capsys.readouterr().err


def test_bazel_run_of_run_calls_the_reference(scale, capsys, monkeypatch, tmp_path):
    # :run passes no archive: the reference runs in-process, any input.
    monkeypatch.setenv("BUILD_WORKING_DIRECTORY", str(tmp_path))
    np.save(tmp_path / "x.npy", np.ones((1, 128)))
    toml = str(scale / "kernel.toml")
    case = ["--case", "one_row", "--format", "fp32", "--input", "x=x.npy"]
    assert kernel_test.main([toml, "-", "default", kernel_test.NO_GOLDENS, *case]) == 0
    assert capsys.readouterr().out.startswith("scale/one_row/fp32: PASS")


# --- a registry.toml entry (E06-17), on the fixture family test/scales ---------------

SCALES = Path.cwd() / "src" / "ipu-harness" / "test" / "scales" / "registry.toml"


def test_an_entry_runs_the_template_cases_with_its_values(scale, capsys):
    # scale_r8_fp32: rows = 8, formats ["fp32"], cases ["default"].
    entry = f"{SCALES}::scale_r8_fp32"
    assert kernel_test.main([entry, SHIM, "default", _goldens(entry), "-v"]) == 0
    out = capsys.readouterr().out
    assert "test_case[default-fp32] PASSED" in out and out.count(" PASSED") == 1


def test_bazel_run_of_an_entry_runs_the_cli(scale, capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("BUILD_WORKING_DIRECTORY", str(tmp_path))
    entry = f"{SCALES}::scale_r2"
    assert kernel_test.main([entry, SHIM, "default", _goldens(entry), "--case", "negative"]) == 0
    [line] = capsys.readouterr().out.splitlines()
    assert line.startswith("scale_r2/negative/fp32: PASS")


@pytest.mark.parametrize(
    ("target", "kernel"),
    [
        (SCALE / "scale.bin", str(SCALE)),
        (SCALES.parent / "scale_r2.bin", f"{SCALES}::scale_r2"),
    ],
)
def test_the_assemble_targets_write_the_default_case_program(target, kernel):
    # The genrules' outputs sit beside the sources in the runfiles tree.
    assert target.read_bytes() == default_bin(kernel)
    assert target.read_bytes()  # a program, not an empty file
