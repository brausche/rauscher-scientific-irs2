# rauscher-scientific-irs2 (irs2)

GPU implementation of Improved Reference Sampling and Subtraction (IRS²) for Teledyne
HxRG detectors, as described in Rauscher, Arendt, Fixsen, et al. 2017, PASP, 129, 105003
(https://doi.org/10.1088/1538-3873/aa83fd). The algorithm is the same as in the JWST
NIRSpec pipeline. Package source is in `src/irs2/`, tests in `tests/`.

MIT licensed and public. Rauscher Scientific LLC keeps ownership.

## Package dependencies

Rauscher Scientific packages are layered:

1. **rauscher-scientific-tools** (`rstools`, https://github.com/brausche/rauscher-scientific-tools):
   general HxRG tools and the GPU/CPU backend. Reuse its functions (`mad`, `rmean`,
   `rowcor`, `Legendre`, `to_timeseries`, `xslice`, robust filters, ...) instead of
   reimplementing them.
2. **rauscher-scientific-irs2** (this package): the core IRS² algorithm, general to any
   HxRG system and clocking pattern.
3. Instrument-specific packages (e.g. rauscher-scientific-lazuli-irs2) build on this one.

Put code at the lowest layer where it is general: HxRG tools that are not IRS²-specific
belong in rstools. Nothing specific to one instrument or client belongs here: no
instrument constants, clocking patterns, data, or client information. Clocking
parameters (e.g. the numbers of science and reference pixels per block) are function
arguments, not module constants.

## Adding methods

- Group related functions in a module, e.g. `src/irs2/weights.py`. Each module
  imports what it needs directly (`from rstools import get_backend, mad`), never from
  `irs2`'s own `__init__.py`, to avoid circular imports.
- Make a function public by importing it in `__init__.py`
  (`from .weights import fit_weights`) and adding its name to `__all__`.
- When porting existing code, keep the author's variable names and the paper's
  notation, and adapt it to the GPU/CPU convention below.

## GPU / CPU convention (applies to every Rauscher Scientific package)

- **Work follows the data.** A function runs on the GPU when given a CuPy array and on
  the CPU when given a NumPy array, and returns its result on the same device.
  Never move data between devices inside a function unless that is its purpose.
- **Get the array module from the input:** `xp = get_backend(x)`. For `ndimage`
  routines use `get_ndimage(x)`. These come from `rstools`; do not `import cupy` in
  feature modules and do not copy rstools' `_backend.py` into this package.
- **CuPy is optional.** GPU support is an install extra (`gpu-cuda12` / `gpu-cuda13`)
  that pulls in rstools' matching extra. Code must import and run on a machine
  without CuPy or a GPU, e.g. an Apple laptop.
- **Objects that hold arrays** take `like=D` to place their arrays on the data's
  device, and offer `match(D)` to move them (see `rstools.Legendre`).
- `RSTOOLS_FORCE_CPU=1` disables the GPU at import time.
- The CPU path is what laptop users run: keep it vectorized and memory-aware (process
  frame by frame or output by output rather than loading whole ramps), and use
  `scipy.fft` with `workers=-1` for FFTs on the CPU.

## Numerical conventions

- Pipelines run in **float32**. Avoid accidental float64 upcasts: cast constants to the
  input dtype (`xp.array(c, dtype=dtype)`) before mixing them with arrays.
- Integer input is promoted to float32 before filtering or fitting.
- Robust statistics: use `rstools.mad` / `rstools.rmean`. Exclude bad or masked
  samples by setting them to NaN and passing `ignore_nan=True`; never fill them with
  zeros before computing a median or MAD.
- `mad` subsamples above `max_samples` (default 10000), and NumPy and CuPy random
  generators differ. Use `max_samples=None` when exact or CPU/GPU-identical results
  are needed.

## Detector data conventions

- Ramp cubes have shape `(nz, ny, nx)`; readout time series have shape
  `(nz, n_out, npix)` (see `rstools.to_timeseries` / `from_timeseries`).
- Name the number of readout outputs `n_out`, and output width `wout`.
- With alternating readout, odd-numbered outputs read right to left (`rstools.xslice`).

## Code style

- NumPy-style docstrings with Parameters / Returns, and Notes where useful.
- Credit line for the Notes section of functions that implement IRS² itself: "IRS²
  algorithm: Rauscher, Arendt, Fixsen, et al. 2017, PASP, 129, 105003. GPU
  implementation by Bernard J. Rauscher, Principal Scientist, Rauscher Scientific LLC,
  assisted by AI (Claude and Gemini)." IRS² was a team effort (Moseley: stationary 1/f
  noise and the Wiener filter; Fixsen: the equations; Arendt: the first IDL prototype;
  Rauscher: led the effort for JWST NIRSpec), so never credit the IRS² algorithm to
  one person. The README records the history.
- For helper functions that are Bernard's own new work rather than IRS² itself, use:
  "Algorithm designed by Bernard J. Rauscher, Principal Scientist, Rauscher Scientific
  LLC. Implementation and documentation assisted by AI (Claude and Gemini)."
- Where a function implements an equation from the paper, cite it in the docstring
  (e.g. "Eq. 5 of Rauscher et al. 2017").
- New public functions are imported in `__init__.py` and listed in `__all__`.
- The version lives only in `src/irs2/__init__.py` (`__version__`).
- Prefer adding a parameter with a deprecated alias over renaming a public argument
  outright.

## Testing

```bash
pip install -e ".[gpu-cuda12,test]"   # or ".[test]" on a machine without a GPU
pytest
```

- Every new function gets a correctness test using the `xp` fixture from
  `tests/conftest.py`, so it runs on the CPU and, when present, the GPU.
- Add a CPU/GPU agreement test in `tests/test_gpu_parity.py`.
- Use tolerances suited to float32 (`rtol` around 1e-6 or looser), not exact equality.
- Bug fixes get a regression test that fails on the old code.
- The strongest check of the core algorithm is agreement with the JWST pipeline's IRS²
  step on the same NIRSpec data; add such a test when the core is in place.
- GPU tests run only on a machine with a CUDA GPU; say so when tests have only been
  run on the CPU.

## Development environment and workflow

- GPU testing happens on an AWS instance (Ubuntu, conda env `rsc-lab`, Python 3.12,
  CUDA driver 13.2, `cupy-cuda12x`).
- Make changes on a branch and open a pull request; do not push to `main`.
- Before adding commits to an existing pull request, check that it is still open.
- When git steps are needed on the author's side, give the exact commands to type.
