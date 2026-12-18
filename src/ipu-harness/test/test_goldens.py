"""Golden archives (#341): the request, the archive, and a run held to it.

The archive must give every run the golden that running the reference
in-process gives, bit for bit; the request's bytes must change with what the
reference is given and with nothing else, since Bazel reruns PyTorch on them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scale_kernel import write_scale

from ipu_emu.errors import ConfigurationError
from ipu_harness import goldens
from ipu_harness.cases import expand, inputs_for
from ipu_harness.golden_evaluate import write_archive
from ipu_harness.goldens import GoldenArchive, GoldenMiss, ReferenceFailed, write_request
from ipu_harness.manifest import load_manifest
from ipu_harness.packing import held
from ipu_harness.params import plan_case
from ipu_harness.reference import evaluate, load_reference
from ipu_harness.runner import RunOptions, run_kernel

RUN = "//kernels/elementwise/scale:run"


def _archive(manifest, tmp_path: Path, tier: str = "default") -> GoldenArchive:
    request, archive = tmp_path / "scale.request.zip", tmp_path / "scale.goldens.zip"
    write_request(request, manifest, tier, RUN)
    write_archive(request, archive)
    return GoldenArchive(archive)


def test_every_run_gets_the_in_process_golden_bit_for_bit(tmp_path):
    manifest = write_scale(tmp_path)
    archive = _archive(manifest, tmp_path)
    reference = load_reference(manifest)
    assert reference is not None
    calls = 0
    for case in expand(manifest):
        for fmt in case.formats:
            assert run_kernel(manifest, case, fmt, RunOptions(goldens=archive)).passed
            if case.expected:
                continue  # mine: an expected file for its only output, no reference call
            plan = plan_case(manifest, case.values, fmt, case=case.decl)
            x = held(manifest.tensors["x"], inputs_for(case, plan).tensors["x"], plan)
            got = archive.reference_outputs(case.name, fmt, {"x": x}, plan.params)
            want = evaluate(reference, {"x": x}, plan.params)
            assert got is not None and got.keys() == want.keys()
            assert got["y"].dtype == want["y"].dtype == np.float64
            assert got["y"].tobytes() == want["y"].tobytes()
            calls += 1
    assert calls == len(archive) == 4  # default and one_row, in fp32 and e4


def test_the_request_bytes_change_with_the_parameters_only(tmp_path):
    manifest = write_scale(tmp_path)
    first, again = tmp_path / "a.zip", tmp_path / "b.zip"
    write_request(first, manifest, "default", RUN)
    write_request(again, manifest, "default", RUN)
    assert first.read_bytes() == again.read_bytes()
    # The program and the ABI are no input of the reference.
    directory = manifest.directory
    asm = directory / "scale.asm"
    asm.write_text("; a comment\n" + asm.read_text())
    toml = directory / "kernel.toml"
    toml.write_text(toml.read_text().replace('s    = "CR5"', 's    = "CR7"'))
    write_request(again, load_manifest(directory), "default", RUN)
    assert first.read_bytes() == again.read_bytes()
    # A case's parameter is.
    toml.write_text(toml.read_text().replace("s = -3.0", "s = -4.0"))
    write_request(again, load_manifest(directory), "default", RUN)
    assert first.read_bytes() != again.read_bytes()


def test_a_run_that_cannot_be_planned_leaves_no_per_run_text_in_the_request(tmp_path, monkeypatch):
    manifest = write_scale(tmp_path)
    first, again = tmp_path / "a.zip", tmp_path / "b.zip"
    write_request(first, manifest, "default", RUN)

    def fail(manifest, case, fmt):
        raise ConfigurationError(f"{tmp_path}/sandbox/{id(case)}: cannot plan {case.name}")

    monkeypatch.setattr(goldens, "_call", fail)
    calls, skipped = goldens.requests_for(manifest, "default")
    assert calls == ()
    assert skipped == [
        f"{c.name}/{f.value}: ConfigurationError"
        for c in expand(manifest)
        if c.tier == "default" and not c.expected
        for f in c.formats
    ]
    write_request(first, manifest, "default", RUN)
    write_request(again, manifest, "default", RUN)
    assert first.read_bytes() == again.read_bytes()
    assert str(tmp_path).encode() not in first.read_bytes()


def test_a_run_the_archive_does_not_hold_names_the_run_target(tmp_path):
    manifest = write_scale(tmp_path)
    archive = _archive(manifest, tmp_path)
    case = next(c for c in expand(manifest) if c.name == "default")
    other = tmp_path / "x.npy"
    np.save(other, np.ones((4, 128)))
    options = RunOptions(goldens=archive, inputs={"x": other})
    with pytest.raises(GoldenMiss, match=f"bazel run {RUN} -- "):
        run_kernel(manifest, case, case.formats[0], options)


def test_a_tier_holds_its_own_cases(tmp_path):
    manifest = write_scale(tmp_path)
    nightly = _archive(manifest, tmp_path, "nightly")
    assert len(nightly) == 0
    case = next(c for c in expand(manifest) if c.name == "one_row")
    with pytest.raises(GoldenMiss, match="nightly tier's cases"):
        run_kernel(manifest, case, case.formats[0], RunOptions(goldens=nightly))


def test_a_reference_that_raises_fails_the_runs_that_need_it(tmp_path):
    manifest = write_scale(tmp_path)
    (manifest.directory / "reference.py").write_text(
        "def reference(x, *, rows, s):\n    raise ValueError('no such op')\n"
    )
    archive = _archive(manifest, tmp_path)
    case = next(c for c in expand(manifest) if c.name == "default")
    with pytest.raises(ReferenceFailed, match="ValueError: no such op"):
        run_kernel(manifest, case, case.formats[0], RunOptions(goldens=archive))
    mine = next(c for c in expand(manifest) if c.name == "mine")  # its expected file
    assert run_kernel(manifest, mine, mine.formats[0], RunOptions(goldens=archive)).passed


def test_a_kernel_without_a_reference_builds_its_archive_without_torch(tmp_path, monkeypatch):
    manifest = write_scale(tmp_path, with_reference=False)
    monkeypatch.setitem(sys.modules, "torch", None)  # import torch raises
    archive = _archive(manifest, tmp_path)
    assert len(archive) == 0
    for case in expand(manifest):
        assert run_kernel(manifest, case, case.formats[0], RunOptions(goldens=archive)).passed
