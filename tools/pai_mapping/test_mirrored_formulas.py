"""The mirrored header formula of ``core.py`` against the kernel it stands for.

``rope_tm`` checks its cycles inline in its own test and exposes no
``expected_cycles`` for the mapping to load, so ``core.py`` mirrors its header formula. This test runs every default-tier case of each kernel on the emulator and
holds the mirror to the measured cycles: a kernel whose program changes breaks it here, not
silently in a model total. (Delete a mirror, and its check, once its kernel pins a formula.)
"""

from __future__ import annotations

import pytest
from pai_mapping.core import KERNELS, rope_tm_cycles

from ipu_harness.cases import expand
from ipu_harness.family import load_kernel
from ipu_harness.runner import run_kernel
from ipu_isa.formats import ElementFormat

MIRRORS = {
    "elementwise/rope_tm": lambda v: rope_tm_cycles(v["tokens"], v["features"], v["head_dim"]),
}


@pytest.mark.parametrize("kernel_path", sorted(MIRRORS))
def test_the_mirror_equals_the_kernels_measured_cycles(kernel_path):
    manifest = load_kernel(KERNELS / kernel_path)
    cases = [case for case in expand(manifest) if case.tier == "default"]
    assert cases, kernel_path
    for case in cases:
        result = run_kernel(manifest, case, ElementFormat.FP32)
        assert result.passed, result.describe()
        assert result.cycles == MIRRORS[kernel_path](case.values), (case.name, result.cycles)
