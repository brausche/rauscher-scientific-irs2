"""CPU vs GPU agreement. Skipped automatically when no CUDA GPU is available.

Add one test per public function: run it on a NumPy array and on the same data
moved to the GPU with ``to_gpu``, then compare with float32-appropriate tolerances.
"""

import numpy as np
import pytest

import rsirs2
from rsirs2 import to_cpu, to_gpu

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]


def test_to_gpu_round_trip():
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    g = to_gpu(x)
    assert rsirs2.is_gpu_array(g)
    np.testing.assert_array_equal(to_cpu(g), x)
