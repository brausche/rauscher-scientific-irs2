import rstools as rs

class Train:

    def __init__(self, n_sutr, n_out, s_mask, r_mask):

        self.nz = n_sutr                 # Number of frames sampling up-the-ramp
        self.n_out = n_out               # Number of HxRG outputs.
        self.s_mask = xp.asarray(s_mask) # A boolean mask indicating the locations of science pixels
                                         #     in time-ordered pixel data
        self.r_mask = xp.asarray(r_mask) # A boolean mask giving the locations of interleaved
                                         #     reference pixels in time-ordered pixel data.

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

        # Compute deviations from line fits sampling up-the-ramp. This functionality is
        # built into Λ. It contains a linear modeling matrix that operates directly
        # on the data. 
        self.Δ = data_cube - xp.einsum('ij,jkl->ikl', self.Λ.M, data_cube)

        # Convert from data cube to timeseries.
        self.Δ = rs.to_timeseries(self.Δ, n_out=self.n_out) # Format is (nz, n_out, n_pixels)

        # Separate science pixels and referenc pixels.
        # How do I best do that?
        Δ_s = xp.where(self.s_mask, Δ, 0)
        Δ_r = xp.where(self.r_mask, Δ, 0)