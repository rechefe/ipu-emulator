"""The parity replay of every emulator test (planning/rust-port, #343).

Each test is recorded by a :class:`~parity_session.ReplaySession`: every
program it runs (``run_until_complete``, ``run_with_debug``,
``emu_support.run_both``) is replayed through ``ReferenceModel`` on the Python
and the Rust backend, and a difference fails the test. The test log ends with the coverage report, and
``$TEST_UNDECLARED_OUTPUTS_DIR/parity_replay.json`` holds it as JSON.

A prototyping build (``--config=proto``) replays nothing: the Python backend
would run the prototyping model, and the Rust backend runs the faithful model
only (D8). Its report says so.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from parity_session import ReplaySession

from ipu_emu.prototyping import build_enabled

#: The session of this pytest run; ``None`` in a prototyping build.
_SESSION = None if build_enabled() else ReplaySession()

#: The JSON summary's name in the test's undeclared outputs.
SUMMARY_FILE = "parity_replay.json"


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    if _SESSION is not None:
        _SESSION.start(item.nodeid, patched="monkeypatch" in getattr(item, "fixturenames", ()))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Any:
    if _SESSION is None:
        return (yield)
    try:
        result = yield
    finally:
        failures = _SESSION.finish()
    if failures:
        pytest.fail("\n".join(failures), pytrace=False)
    return result


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item) -> None:
    """Finish a recording the call phase did not: a setup that skipped or
    raised never reaches :func:`pytest_runtest_call`. Its runs are replayed
    still, and a failure fails the teardown."""
    if _SESSION is None or not _SESSION.is_recording:
        return
    failures = _SESSION.finish()
    if failures:
        pytest.fail("\n".join(failures), pytrace=False)


def pytest_terminal_summary(terminalreporter: Any) -> None:
    terminalreporter.section("parity replay")
    if _SESSION is None:
        terminalreporter.write_line("off: a prototyping build is not replayed on Rust (D8)")
        return
    terminalreporter.write_line(_SESSION.report())


def pytest_sessionfinish(session: pytest.Session) -> None:
    outputs = os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR")
    if outputs and _SESSION is not None:
        summary = _SESSION.summary()
        Path(outputs, SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n")
