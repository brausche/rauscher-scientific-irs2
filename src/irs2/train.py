import rstools as rs

from .time_grid import to_time_grid

class Train:

    def __init__(self, n_sutr, n_out, s_mask, r_mask, s_tmask, r_tmask, fill_window=20.0):

        self.nz = n_sutr                 # Number of frames sampling up-the-ramp
        self.n_out = n_out               # Number of HxRG outputs.
        self.s_mask = s_mask # A boolean mask indicating the locations of science pixels
                             #     in time-ordered pixel data. Moved to the data's
                             #     device on the first call to co_add.
        self.r_mask = r_mask # A boolean mask giving the locations of interleaved
                             #     reference pixels in time-ordered pixel data.
        self.s_tmask = s_tmask # Boolean masks giving the locations of science and
        self.r_tmask = r_tmask #     reference pixels on the uniform time grid of a
                               #     frame, including all clocking overheads.

        # Gaussian fill for the NaNs in the time series. fill_window is the sigma of
        # the Gaussian, in pixel times; it should reach across the longest routine
        # gaps (the science pixels between reference bursts, plus overheads).
        self.gauss_fill = rs.GaussFill(window=fill_window)

        # Instantiate A Legendre object for up-the-ramp
        # line fitting. By default, this is created on the GPU if present.
        self.Λ = rs.Legendre(self.nz+1, 1) # Unweighted first degree line fitting
                                           # Note: There are nz+1 frames clocked
                                           # including the RESET frame, even though
                                           # it is not digitized and saved.

        # Declare IRS² sums (see pages 7–8 of the IRS² paper).
        self.N = [] # Real valued, Fourier domaine
        self.R = [] # Real valued, Fourier domaine
        self.P = [] # Real valued, Fourier domaine
        self.X = [] # Complex valued, Fourier domaine
        self.Y = [] # Complex valued, Fourier domaine
        self.Z = [] # Complex valued, Fourier domaine

        # Declare IRS² frequency dependent weights
        self.α = [] # Complex valued, Fourier domaine
        self.β = [] # Complex valued, Fourier domaine

        # Declare the IRS² apodizing filter
        self.f = [] # Real valued, Fourier domaine

    def co_add(self, data_cube):

        # Are we using GPU or CPU
        xp = rs.get_backend(data_cube)

        # Work in float32 (raw frames are often integers)
        data_cube = xp.asarray(data_cube, dtype=xp.float32)

        # Put the Legendre matrices on the same device as the data. This only
        # moves them on the first call, or if the data change device.
        if self.Λ.backend is not xp:
            self.Λ.match(data_cube)

        # Likewise for the science and reference masks
        if rs.get_backend(self.s_mask) is not xp:
            self.s_mask = xp.asarray(self.s_mask, dtype=bool)
            self.r_mask = xp.asarray(self.r_mask, dtype=bool)
            self.s_tmask = xp.asarray(self.s_tmask, dtype=bool)
            self.r_tmask = xp.asarray(self.r_tmask, dtype=bool)

        # Number of rows, needed later to find each sample's row neighbors
        ny = data_cube.shape[1]

        # Compute deviations from line fits sampling up-the-ramp. This functionality is
        # built into Λ. It contains a linear modeling matrix that operates directly
        # on the data. 
        Δ = data_cube - xp.einsum('ij,jkl->ikl', self.Λ.M, data_cube)

        # Convert from data cube to timeseries.
        Δ = rs.to_timeseries(Δ, n_out=self.n_out) # Format is (nz, n_out, n_pixels)
        if Δ.shape[-1] != self.s_mask.size:
            raise ValueError(f"Time series length {Δ.shape[-1]} does not match "
                             f"mask length {self.s_mask.size}.")

        # Separate science pixels and reference pixels into ordered sequences, with
        # no gaps. The 1-D masks select along the last (time) axis for every frame
        # and output: Δ_s is (nz, n_out, n_science), Δ_r is (nz, n_out, n_reference).
        Δ_s = Δ[..., self.s_mask]
        Δ_r = Δ[..., self.r_mask]

        # Both Δ_s and Δ_r have strong 1/f noise in the last axis. We want to find
        # outliers in data that have had the 1/f filtered out. Then, mark these outliers by
        # setting them equal to NaN in the input arrays. We also want to flag one pixel before
        # and after each outlier and one pixel one row above and one row below each outlier.
        Δ_s[rs.flag_outliers(Δ_s, row_len=Δ_s.shape[-1] // ny)] = xp.nan
        Δ_r[rs.flag_outliers(Δ_r, row_len=Δ_r.shape[-1] // ny)] = xp.nan

        # Turn Δ_s and Δ_r into real time series on the uniform time grid, with NaN
        # in every gap: the other kind of pixel, the clocking overheads, and the
        # flagged outliers. These gaps are filled later by Fourier interpolation.
        Δ_s = to_time_grid(Δ_s, self.s_tmask)  # (nz, n_out, grid length)
        Δ_r = to_time_grid(Δ_r, self.r_tmask)

        # Fill all the NaNs with a Gaussian-weighted average of the nearby valid
        # samples, as a starting point for iterative Fourier interpolation.
        Δ_s = self.gauss_fill.fill(Δ_s)
        Δ_r = self.gauss_fill.fill(Δ_r)

        self.Δ_s = Δ_s
        self.Δ_r = Δ_r
