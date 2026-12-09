"""Package-level tests. Each test using the ``xp`` fixture runs on the CPU, and also on
the GPU when one is available."""

import os
import subprocess
import sys

import numpy as np

import rsirs2
from rsirs2 import to_cpu


def test_all_exports_exist():
    missing = [name for name in rsirs2.__all__ if not hasattr(rsirs2, name)]
    assert missing == []


def test_star_import():
    namespace = {}
    exec("from rsirs2 import *", namespace)
    assert "get_backend" in namespace


def test_backend_follows_input(xp):
    x = xp.zeros(3)
    assert rsirs2.get_backend(x) is xp
    assert isinstance(to_cpu(x), np.ndarray)


def test_force_cpu_env_var():
    env = dict(os.environ, RSTOOLS_FORCE_CPU="1")
    out = subprocess.run(
        [sys.executable, "-c", "import rsirs2; print(rsirs2.HAS_GPU, rsirs2.FORCE_CPU)"],
        env=env, capture_output=True, text=True, check=True,
    )
    assert out.stdout.split() == ["False", "True"]
