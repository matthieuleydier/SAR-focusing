"""The full Range-Doppler Algorithm (RDA), keeping every intermediate step
so that each one can be plotted."""

import numpy as np

from .params import RadarParams
from .range_compression import range_compress
from .rcmc import rcmc
from .azimuth_compression import azimuth_compress


def range_doppler_algorithm(raw: np.ndarray, p: RadarParams, window: str | None = None) -> dict:
    steps = {"raw": raw}
    steps["range_compressed"] = rc = range_compress(raw, p, window)
    steps["range_doppler"] = rd = np.fft.fft(rc, axis=0)          # azimuth FFT
    steps["rcmc"] = rd_c = rcmc(rd, p)
    steps["slc"] = azimuth_compress(rd_c, p)
    return steps
