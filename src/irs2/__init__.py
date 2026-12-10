"""
irs2: High-performance Improved Reference Sampling and Subtraction (IRS²) for
Teledyne HxRG near-infrared detectors.
Developed by Bernard J. Rauscher, Rauscher Scientific LLC.

Implements the IRS² algorithm described in Rauscher, Arendt, Fixsen, et al. 2017,
PASP, 129, 105003 (https://doi.org/10.1088/1538-3873/aa83fd). See the README for the
history of IRS² and its contributors.

GPU/CPU handling comes from rauscher-scientific-tools (rstools): every function
runs on the device that holds its input array, CuPy on the GPU and NumPy on the
CPU. The backend helpers are re-exported here for convenience.
"""

from rstools import (FORCE_CPU, HAS_GPU, get_backend, get_ndimage, is_gpu_array,
    to_cpu, to_gpu, to_timeseries, from_timeseries)

from .time_grid import to_time_grid
from .train import Train

__version__ = "0.1.0"

__all__ = [
    # Core Algorithms
    "Train",
    "to_time_grid",
    # (add public functions here as they are written)
    # Device / Backend Utilities (from rstools)
    "FORCE_CPU",
    "HAS_GPU",
    "get_backend",
    "get_ndimage",
    "is_gpu_array",
    "to_cpu",
    "to_gpu",
    "to_timeseries",
    "from_timeseries",
]
