"""Step 4: azimuth compression.

After RCMC each target sits in a single range column, but is still spread over
the whole synthetic aperture with the phase  exp(-j 4 pi R(eta) / lambda).
In the Doppler domain that phase is  exp(-j 4 pi R0 D(f_eta) / lambda), so the
matched filter is simply its conjugate, one per range column (R0).
"""

import numpy as np

from .params import RadarParams
from .rcmc import migration_factor


def azimuth_matched_filter(p: RadarParams) -> np.ndarray:
    R0 = p.range_axis()[None, :]
    D = migration_factor(p)[:, None]
    return np.exp(4j * np.pi * R0 * D / p.wavelength)


def azimuth_compress(rd_rcmc: np.ndarray, p: RadarParams) -> np.ndarray:
    """Multiply by the azimuth matched filter and go back to azimuth time."""
    return np.fft.ifft(rd_rcmc * azimuth_matched_filter(p), axis=0)
