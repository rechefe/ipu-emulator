"""The activations, Python against Rust, over a large part of FP32 (#344, D11).

``NUMERICS_SWEEP_STRIDE`` picks the inputs: every ``stride``-th FP32 bit
pattern, from a seeded offset in each of the 64 slices of the 2^32 patterns.
The heavy tier (``:test_rust_numerics_sweep``) uses stride 64, 2^26 inputs per
function; ``:test_rust_numerics_exhaustive`` (manual) uses stride 1, every
FP32 value. The default tier's ``test_rust_numerics`` runs a sample.

The Python side costs 0.2-1 us an input (``apply_activation`` is a Python
function), so the exhaustive sweep takes about 14 CPU-hours: too long for the
nightly job, hence manual.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from numerics_sweep import all_functions, compare, widen

from ipu_emu.rust_model import _native_widen

STRIDE = int(os.environ.get("NUMERICS_SWEEP_STRIDE", "64"))
SLICES = 64
_SLICE_BITS = 32 - 6
_BLOCK = 1 << 20
SEED = 344


def _slice_bits(index: int):
    """The patterns of slice ``index`` the stride keeps, a block at a time."""
    start = index << _SLICE_BITS
    end = start + (1 << _SLICE_BITS)
    offset = int(np.random.default_rng([SEED, index]).integers(0, STRIDE))
    # Each block is built alone: a whole slice at stride 1 would be 2^26 uint64.
    for lo in range(start + offset, end, _BLOCK * STRIDE):
        hi = min(lo + _BLOCK * STRIDE, end)
        yield np.arange(lo, hi, STRIDE, dtype=np.uint64).astype(np.uint32)


@pytest.mark.parametrize("index", range(SLICES))
@pytest.mark.parametrize("function", all_functions(), ids=str)
def test_activation_matches_python(function, index):
    total = 0
    for bits in _slice_bits(index):
        count, mismatches = compare(function, widen(bits))
        total += count
        assert not mismatches, "\n".join(map(str, mismatches))
    assert total == (1 << _SLICE_BITS) // STRIDE


@pytest.mark.parametrize("index", range(SLICES))
def test_widening_matches_numpy(index):
    # Every pattern of the slice, whatever the stride: the widening is cheap.
    start = index << _SLICE_BITS
    for block in range(start, start + (1 << _SLICE_BITS), 1 << 22):
        bits = np.arange(block, block + (1 << 22), dtype=np.uint64).astype(np.uint32)
        assert np.array_equal(_native_widen(bits).view(np.uint64), widen(bits).view(np.uint64))
