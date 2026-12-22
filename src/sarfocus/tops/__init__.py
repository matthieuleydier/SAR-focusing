"""Focusing the burst modes, IW and EW (TOPS: Terrain Observation by Progressive Scans).

    steering.py   step 3: the rotating beam and its Doppler ramp, nominal and measured
    focus.py      steps 4-7: unfold the Doppler, RCMC, azimuth compression, unfold the time
    process.py    the chain: product -> bursts -> one SLC per sub-swath -> merged view
    viz.py        plots of every step

Read focus.py first: it explains the idea.
"""

from .focus import BurstGeometry, focus_burst
from .steering import choose_ks, deramp, measure_steering, steering_doppler_rate

__all__ = ["BurstGeometry", "focus_burst", "choose_ks", "deramp", "measure_steering", "steering_doppler_rate"]
