"""A kernel's test target runs without PyTorch (#341): //kernels/elementwise/scale:scale,
the real target, run as ``bazel test`` runs it, with one more test file that
fails if its interpreter can import torch. Its goldens come from its archive,
:scale_goldens, which a Bazel action built with PyTorch."""

from __future__ import annotations

import os
import subprocess

#: Bazel's variables of a test run that belong to this test, not the target's.
_OURS = (
    "BUILD_WORKING_DIRECTORY",
    "TESTBRIDGE_TEST_ONLY",
    "TEST_SHARD_INDEX",
    "TEST_SHARD_STATUS_FILE",
    "TEST_TOTAL_SHARDS",
    "XML_OUTPUT_FILE",
)


def test_the_scale_target_passes_with_torch_not_importable():
    env = {k: v for k, v in os.environ.items() if k not in _OURS}
    env["BAZEL_TEST"] = "1"
    done = subprocess.run(
        [
            os.environ["SCALE_TARGET"],
            os.environ["SCALE_TOML"],
            os.environ["PYTEST_SHIM"],
            "default",
            os.environ["SCALE_GOLDENS"],
            "-v",
            os.path.abspath(os.environ["TORCH_PROBE"]),
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "test_torch_is_not_importable PASSED" in done.stdout
    assert "test_case[default-fp32] PASSED" in done.stdout
