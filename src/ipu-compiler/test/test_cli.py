"""The command line on a graph file: what ``--run`` compares, and when it
refuses to run."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from torch import nn

from ipu_compiler import archive
from ipu_compiler import execute as execute_module
from ipu_compiler.cli import _compare, main
from ipu_compiler.execute import Run

warnings.filterwarnings("ignore")


class WritesItsInput(nn.Module):
    """Two outputs, and an input written in place by a kernel's result."""

    def __init__(self) -> None:
        super().__init__()
        self.a, self.b = nn.Linear(128, 128), nn.Linear(128, 128)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x.add_(torch.relu(self.a(x)))
        return self.b(x), self.a(x)


@pytest.fixture
def graph_file(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "writes.pt2"
    archive.save(WritesItsInput(), (torch.randn(4, 128),), path)
    return str(path)


def test_run_compares_every_output_and_every_written_input(graph_file, capsys):
    assert main([graph_file, "--run"]) == 0
    out = capsys.readouterr().out
    error = float(out.split("max |error| ")[1].split()[0])
    assert error < 1e-5


class ReturnsAMask(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.a(x), x > 0


def _changed(change):
    """The reference, its outputs passed through ``change``."""
    reference = archive.reference
    return lambda *args: change(reference(*args))


@pytest.fixture
def mask_file(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "mask.pt2"
    archive.save(ReturnsAMask(), (torch.randn(4, 8),), path)
    return str(path)


def test_run_compares_a_bool_output(mask_file, capsys, monkeypatch):
    assert main([mask_file, "--run"]) == 0
    error = float(capsys.readouterr().out.split("max |error| ")[1].split()[0])
    assert error < 1e-5
    monkeypatch.setattr(archive, "reference", _changed(lambda out: [out[0], ~out[1]]))
    assert main([mask_file, "--run"]) == 1
    assert "max |error| 1 " in capsys.readouterr().out


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (lambda out: [out[0] + 1000, out[1]], "max |error| 1e+03"),
        (lambda out: [out[0], torch.full_like(out[1], float("nan"))], "max |error| nan"),
        (lambda out: [out[0], out[1][:2]], "max |error| inf"),
    ],
    ids=["shifted", "NaN in the second output", "another shape"],
)
def test_run_fails_when_the_output_is_not_torchs(graph_file, capsys, monkeypatch, change, said):
    monkeypatch.setattr(archive, "reference", _changed(lambda out: [*change(out[:2]), *out[2:]]))
    assert main([graph_file, "--run"]) == 1
    captured = capsys.readouterr()
    assert said in captured.out
    assert "--run: the output is not torch's" in captured.err


def test_equal_nans_and_infinities_are_no_error():
    run = Run([])
    run.outputs = [np.array([np.nan, np.inf, 1.0]), np.zeros(0)]
    _compare(run, [], [np.array([np.nan, np.inf, 1.0]), np.zeros(0)])
    assert run.error == 0 and run.scale == 1


def test_a_run_a_step_stops_is_reported_without_a_comparison(graph_file, capsys, monkeypatch):
    monkeypatch.setattr(execute_module, "cycle_limit", lambda step: 5)
    assert main([graph_file, "--run"]) == 1
    out = capsys.readouterr().out
    assert "FAILED" in out and "max |error|" not in out


def test_the_reference_has_every_output_then_every_written_input(graph_file):
    loaded = archive.load(graph_file)
    outputs = archive.reference(loaded)
    written = archive.reference(loaded, [0])
    assert len(outputs) == 2 and len(written) == 3
    x = loaded.inputs[0].double()
    module = WritesItsInput().double()
    module.load_state_dict({k: v.double() for k, v in loaded.program.state_dict.items()})
    with torch.no_grad():
        torch.testing.assert_close(written[2], x + torch.relu(module.a(x)))
    assert torch.equal(loaded.inputs[0], archive.load(graph_file).inputs[0])  # not written


def test_a_plan_that_does_not_fit_is_reported_and_not_run(graph_file, capsys):
    assert main([graph_file, "--run", "--banks", "1"]) == 2
    captured = capsys.readouterr()
    assert "does not fit XMEM" in captured.err
    assert "Emulator run" not in captured.out


def test_without_run_a_plan_that_does_not_fit_reports_why(graph_file, capsys):
    assert main([graph_file, "--banks", "1"]) == 0
    assert "does not fit -- step 0" in capsys.readouterr().out
