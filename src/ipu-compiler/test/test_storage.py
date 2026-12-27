"""Which index-only ops move data, decided on index tensors (ipu_compiler.storage).

The storages here are the time-major rows the DP3 kernels use: ``[1, C, T]``
stored as row ``t * ceil(C / 128) + c // 128``, lane ``c % 128``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from ipu_compiler import storage

aten = torch.ops.aten
LANES = 128


def time_major(channels: int, steps: int) -> np.ndarray:
    """The ids of a ``[1, C, T]`` tensor in time-major rows (0 = padding)."""
    tiles = math.ceil(channels / LANES)
    rows = np.zeros((steps * tiles, LANES), dtype=np.int64)
    ids = storage.index((1, channels, steps)).astype(np.int64)[0]  # [C, T]
    for t in range(steps):
        for c in range(channels):
            rows[t * tiles + c // LANES, c % LANES] = ids[c, t]
    return rows


def vector(n: int) -> np.ndarray:
    rows = np.zeros((math.ceil(n / LANES), LANES), dtype=np.int64)
    rows.ravel()[:n] = np.arange(1, n + 1)
    return rows


def test_a_view_of_a_vector_is_its_rows():
    found = storage.alias_rows(aten.view.default, [[1, 2, 256, 1]], {}, (1, 512), vector(512))
    assert found is not None
    first, rows = found
    assert first == 0 and storage.same(rows, vector(512))


@pytest.mark.parametrize(("index", "first"), [(0, 0), (1, 2)])
def test_selecting_a_whole_tile_half_is_a_row_slice(index, first):
    """FiLM: ``embed[:, i]`` of ``[1, 2, C, 1]`` is rows ``i * C/128 ..`` in place."""
    source = vector(512)
    found = storage.alias_rows(aten.select.int, [1, index], {}, (1, 2, 256, 1), source)
    assert found is not None
    assert found[0] == first
    assert storage.same(found[1], vector(256))


def test_selecting_inside_a_row_moves_data():
    """Half of a 64-element tile is no block of rows: not an alias."""
    found = storage.alias_rows(aten.select.int, [1, 0], {}, (1, 2, 32, 1), vector(64))
    assert found is None


def test_unsqueeze_and_squeeze_are_free():
    source = time_major(256, 4)
    found = storage.alias_rows(aten.unsqueeze.default, [3], {}, (1, 256, 4), source)
    assert found is not None and found[0] == 0


def test_a_reshape_that_regroups_lanes_moves_data():
    """``[1, 256, 4] -> [1, 128, 8]``: same elements, another time-major order."""
    found = storage.alias_rows(
        aten.view.default, [[1, 128, 8]], {}, (1, 256, 4), time_major(256, 4)
    )
    assert found is not None  # the rows are the same block, but not in the order
    assert not storage.same(found[1], time_major(128, 8))  # a reader of [1, 128, 8] takes


def test_expand_duplicates_elements_so_it_is_no_view():
    found = storage.alias_rows(aten.expand.default, [[1, 128, 4]], {}, (1, 128, 1), vector(128))
    assert found is None


def test_a_channel_concat_in_time_major_interleaves():
    """The UNet's skip concat: each step's rows alternate between the inputs."""
    wanted = time_major(512, 4)
    ids = np.split(storage.index((1, 512, 4)), [256], axis=1)
    found = storage.blocks(wanted, ids)
    assert found is not None
    groups, parts = found
    assert (groups, [first for first, _ in parts]) == (4, [0, 2])
    assert all(storage.same(rows, time_major(256, 4)) for _, rows in parts)


def test_a_time_major_concat_inside_a_row_is_no_copy_of_rows():
    ids = np.split(storage.index((1, 512, 4)), [200], axis=1)
    assert storage.blocks(time_major(512, 4), ids) is None


def test_a_vector_concat_on_whole_rows_is_placement():
    """The condition: step embedding (128) then the observation feature (256)."""
    wanted = vector(384)
    ids = np.split(storage.index((1, 384)), [128], axis=1)
    found = storage.blocks(wanted, ids)
    assert found is not None
    groups, parts = found
    assert (groups, [first for first, _ in parts]) == (1, [0, 1])
    assert storage.same(parts[1][1], vector(256))


def test_a_vector_concat_off_a_row_boundary_is_not():
    ids = np.split(storage.index((1, 300)), [100], axis=1)
    assert storage.blocks(vector(300), ids) is None


def test_rows_round_trip():
    values = np.random.default_rng(0).normal(size=(1, 200, 3))
    layout = time_major(200, 3)
    rows = storage.to_rows(values, layout)
    assert rows.shape == (6, LANES)
    np.testing.assert_array_equal(storage.to_tensor(rows, layout, values.shape), values)
