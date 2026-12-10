"""Tests of to_time_grid. Each runs on the CPU, and also on the GPU when one is available."""

import numpy as np
import pytest

from irs2 import to_cpu, to_time_grid


def test_places_samples_in_order(xp):
    tmask = np.array([True, False, True, True, False, False, True])
    seq = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    grid = to_cpu(to_time_grid(xp.asarray(seq), xp.asarray(tmask)))
    assert grid.shape == (2, 3, 7) and grid.dtype == np.float32
    np.testing.assert_array_equal(grid[..., tmask], seq)
    assert np.isnan(grid[..., ~tmask]).all()


def test_keeps_existing_nans(xp):
    seq = np.array([1, np.nan, 3], dtype=np.float32)
    grid = to_cpu(to_time_grid(xp.asarray(seq), xp.asarray(np.array([True, True, False, True]))))
    np.testing.assert_array_equal(np.isnan(grid), [False, True, True, False])


def test_length_mismatch(xp):
    with pytest.raises(ValueError):
        to_time_grid(xp.zeros(3, dtype=xp.float32), xp.asarray(np.array([True, False, True])))
