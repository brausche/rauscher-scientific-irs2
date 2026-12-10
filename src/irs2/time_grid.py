import rstools as rs


def to_time_grid(seq, tmask):
    """
    Place a time-ordered sequence of samples onto a uniform time grid, with NaN in
    every gap.

    Parameters
    ----------
    seq : ndarray
        Samples of one kind (e.g. science or reference), shape ``(..., n)``, in time
        order along the last axis. NumPy or CuPy.
    tmask : ndarray of bool
        1-D mask over the uniform time grid, True where a sample of this kind was
        taken. Must have exactly ``n`` True values. On the same device as ``seq``.

    Returns
    -------
    grid : ndarray
        Shape ``(..., tmask.size)``, same dtype and backend as ``seq``: the samples
        in order at the True positions of ``tmask``, NaN everywhere else.

    Notes
    -----
    Algorithm designed by Bernard J. Rauscher, Principal Scientist, Rauscher
    Scientific LLC. Implementation and documentation assisted by AI
    (Claude and Gemini).

    Examples
    --------
    >>> import numpy as np
    >>> to_time_grid(np.array([1., 2., 3.]), np.array([True, False, True, True, False]))
    array([ 1., nan,  2.,  3., nan])
    """
    xp = rs.get_backend(seq)
    n_true = int(tmask.sum())
    if seq.shape[-1] != n_true:
        raise ValueError(
            f"Sequence length {seq.shape[-1]} does not match the {n_true} samples "
            f"marked in the time-grid mask."
        )
    grid = xp.full(seq.shape[:-1] + (tmask.size,), xp.nan, dtype=seq.dtype)
    grid[..., tmask] = seq
    return grid
