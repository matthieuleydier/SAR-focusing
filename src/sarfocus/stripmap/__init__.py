"""Focusing real Sentinel-1 Stripmap data, step by step.

    orbit.py    step 1: orbit from the packet headers -> effective velocity Vr(range)
    rda.py      steps 2, 4, 5, 6: range compression, azimuth FFT, RCMC, azimuth compression
    doppler.py  step 3: Doppler centroid estimation
    viz.py      plots of every step
    simulate.py squinted point targets with real-data conventions (tests, demo)
"""

from .rda import FocusGeometry, range_compress, azimuth_fft, rcmc, azimuth_compress

__all__ = ["FocusGeometry", "range_compress", "azimuth_fft", "rcmc", "azimuth_compress"]
