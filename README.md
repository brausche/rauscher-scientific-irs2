# rauscher-scientific-irs2

**Bernard J. Rauscher**
*Rauscher Scientific LLC*

High-performance Improved Reference Sampling and Subtraction (IRS²) core functions.

## Overview

`irs2` is a GPU implementation of Improved Reference Sampling and Subtraction
(IRS², pronounced "IRS-square") for Teledyne HxRG near-infrared detectors. IRS² uses
the reference pixels and reference output optimally, in a least-squares sense, to
remove correlated read noise. The algorithm is the one used in the JWST NIRSpec
pipeline and is described in:

> Rauscher, Bernard J., Richard G. Arendt, D. J. Fixsen, et al. "Improved Reference
> Sampling and Subtraction: A Technique for Reducing the Read Noise of Near-Infrared
> Detector Systems." *PASP* 129, no. 980 (2017): 105003.
> https://doi.org/10.1088/1538-3873/aa83fd

If you use this software, please cite that paper.

## History and contributions

IRS² was invented for JWST NIRSpec. Its development was a team effort:

- **Harvey Moseley** first realized that the horizontal banding was probably stationary noise, and that a Wiener filter should be used.
- **Dale Fixsen** first derived the IRS² equations.
- **Rick Arendt** wrote the first prototype, in IDL.
- **Bernard J. Rauscher** led the overall effort for JWST NIRSpec.

This package is a new, GPU-accelerated implementation by Bernard J. Rauscher,
Rauscher Scientific LLC.

## Installation

This package builds on
[rauscher-scientific-tools](https://github.com/brausche/rauscher-scientific-tools).
Install that first, then this package:

```bash
git clone https://github.com/brausche/rauscher-scientific-irs2.git
cd rauscher-scientific-irs2
pip install -e .                 # CPU only
pip install -e ".[gpu-cuda12]"   # with GPU support, CUDA 12
pip install -e ".[gpu-cuda13]"   # with GPU support, CUDA 13
```

## GPU / CPU convention

Every function runs on the device that holds its input: CuPy arrays are processed on
the GPU, NumPy arrays on the CPU. Move data with `irs2.to_gpu` and `irs2.to_cpu`;
`irs2.HAS_GPU` reports whether a GPU was found. These helpers come from
rauscher-scientific-tools.

Set `RSTOOLS_FORCE_CPU=1` before importing to disable the GPU even when one is
available.

## Testing

```bash
pip install -e ".[test]"
pytest
```

GPU tests, including CPU/GPU agreement checks, run only on machines with a CUDA GPU.
