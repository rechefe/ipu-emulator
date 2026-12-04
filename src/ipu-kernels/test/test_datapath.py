"""The datapath mirrors (``ipu_kernels.reference.datapath``): each rounds where
its datapath rounds, and nowhere else."""

from __future__ import annotations

import numpy as np
import pytest

from ipu_isa.geometry import LANES
from ipu_kernels.reference.datapath import acc_fold, agg_fold


def _cancelling(steps: int) -> tuple[np.ndarray, np.ndarray]:
    """One lane, one output: products 1, 2**-30 (repeated), -1, in that order."""
    products = np.array([1.0, *([2.0**-30] * steps), -1.0], dtype=np.float32)
    return products[None, None, :], np.ones((1, 1, products.size), dtype=np.float32)


def test_both_folds_are_the_matmul_when_nothing_rounds():
    rng = np.random.default_rng(0)
    P = rng.integers(-8, 8, size=(2, 5, 300)).astype(np.float32)
    V = rng.integers(-8, 8, size=(2, 3, 300)).astype(np.float32)
    exact = np.einsum("bis,bts->bti", P, V)
    np.testing.assert_array_equal(acc_fold(P, V), exact)
    np.testing.assert_array_equal(agg_fold(P, V), exact)


def _lanes(*products: float) -> tuple[np.ndarray, np.ndarray]:
    """One lane, one output, these products in lane order."""
    p = np.array(products, dtype=np.float32)[None, None, :]
    return p, np.ones_like(p)


def test_acc_rounds_every_step():
    """1 + 2**-30 is 1 in float32, so a float32 running sum loses each small product."""
    P, V = _cancelling(steps=4)
    assert acc_fold(P, V)[0, 0, 0] == 0.0


def test_agg_adds_lane_pairs_first():
    """The tree adds (0, 1) and (2, 3) before it adds the two sums (ADR 0008):
    2**-30 + 2**-30 is exact and 1 - 1 is 0, so the small products survive."""
    assert agg_fold(*_lanes(2.0**-30, 2.0**-30, 1.0, -1.0))[0, 0, 0] == np.float32(2.0**-29)


def test_agg_rounds_every_tree_node():
    """(1 + 2**-30) and (2**-30 - 1) round to 1 and -1 at level 1, so the root
    is 0, where a float64 fold of the four lanes keeps 2**-29."""
    P, V = _lanes(1.0, 2.0**-30, 2.0**-30, -1.0)
    assert agg_fold(P, V)[0, 0, 0] == 0.0
    assert P.astype(np.float64).sum() == 2.0**-29  # a single fold differs


def test_agg_writes_plus_zero_for_an_all_negative_zero_chunk():
    assert np.signbit(agg_fold(*_lanes(-0.0, -0.0, -0.0))[0, 0, 0]) == np.False_


def test_agg_rounds_the_partial_on_each_r_acc_write():
    """Chunk 0's tree is 1 in float32 (127 * 2**-40 is lost against 1);
    chunk 1 takes it back off."""
    products = np.array([1.0, *([2.0**-40] * 127), -1.0], dtype=np.float32)
    P = products[None, None, :]
    V = np.ones_like(P)
    assert agg_fold(P, V)[0, 0, 0] == 0.0
    assert np.float32(products.astype(np.float64).sum()) != 0.0  # a single fold differs


def test_agg_adds_a_later_chunk_rounded_to_the_partial():
    """Chunk 0 stores 1. Chunk 1's tree is 2**-24 + 2**-50, rounded to 2**-24
    in float32, and 1 + 2**-24 is a tie that rounds to 1 (even)."""
    products = np.zeros(LANES + 2, dtype=np.float32)
    products[0], products[LANES], products[LANES + 1] = 1.0, 2.0**-24, 2.0**-50
    P = products[None, None, :]
    V = np.ones_like(P)
    assert agg_fold(P, V)[0, 0, 0] == np.float32(1.0)


def test_an_empty_contraction_is_refused():
    empty = np.zeros((1, 1, 0), dtype=np.float32)
    with pytest.raises(ValueError, match="empty contraction"):
        acc_fold(empty, empty)
    with pytest.raises(ValueError, match="empty contraction"):
        agg_fold(empty, empty)
