"""The four Sentinel-1 acquisition modes, side by side.

A radar cannot have both a wide swath and a fine azimuth resolution: each mode
is one way to trade them.

    SM  Stripmap              one beam, always on            ->  80 km,  ~5 m in azimuth
    IW  Interferometric Wide  3 sub-swaths, bursts (TOPS)    -> 250 km, ~20 m
    EW  Extra Wide            5 sub-swaths, bursts (TOPS)    -> 400 km, ~40 m
    WV  Wave                  small Stripmap "stamps"        ->  20 km x 20 km every 100 km, ~5 m

What it means for the focusing:

    SM, WV   the beam looks sideways all the time -> `sarfocus.stripmap`
    IW, EW   the beam *rotates* during each burst -> `sarfocus.tops`

Where the numbers come from: ESA product annotations for IW1, IW2, EW1 and S3; the
product definition for swath widths and incidences. The sub-swaths marked `approx`
are typical values, only used to simulate products. When focusing a real product,
everything except the steering rate is read in the packets, and the steering rate
is checked against the data (see tops/steering.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SubSwath:
    name: str
    prf: float                        # [Hz]
    pulse_us: float                   # chirp length [us]
    bandwidth_mhz: float
    rgdec: int                        # range decimation code (-> sampling frequency)
    near_range_km: float              # slant range of the first sample
    burst_s: float                    # raw duration of one burst / vignette [s] (0 = continuous)
    steering_deg_s: float = 0.0       # antenna rotation rate during a burst
    approx: bool = False


@dataclass(frozen=True)
class Mode:
    key: str
    name: str
    technique: str                    # "stripmap" or "tops"
    swath_km: int
    azimuth_res_m: float
    cycle_s: float                    # time between two bursts of the same sub-swath
    summary: str                      # what the radar does
    focusing: str                     # what it changes for the focusing
    swaths: tuple = field(default_factory=tuple)
    azimuth_step_s: float | None = None   # line spacing of the TOPS SLC grid (same as ESA's)

    def swath(self, name: str) -> SubSwath | None:
        return next((s for s in self.swaths if s.name == name), None)


MODES = {
    "SM": Mode(
        "SM", "Stripmap", "stripmap", 80, 5, 0.0,
        "One beam, looking sideways, always on: a continuous strip.",
        "One long synthetic aperture: range compression, Doppler centroid, RCMC, azimuth compression.",
        (SubSwath("S3", 1924.96, 44.2, 59.4, 4, 790, 0),)),
    "IW": Mode(
        "IW", "Interferometric Wide swath", "tops", 250, 20, 2.7565,
        "The beam jumps between 3 sub-swaths. In each burst (~1 s) it also rotates from backward to "
        "forward, so that every burst covers ~20 km and the strips have no gaps.",
        "The rotation sweeps the Doppler over several PRFs: deramp, unfold, focus each burst, then "
        "stitch the bursts and the 3 sub-swaths.",
        (SubSwath("IW1", 1717.13, 52.40, 56.50, 8, 801, 0.83, 1.590368784),
         SubSwath("IW2", 1451.63, 62.00, 48.31, 11, 847, 1.06, 0.979863325),
         SubSwath("IW3", 1685.82, 53.4, 42.8, 9, 902, 0.85, 1.397440818, True)),
        2.0555563e-3),
    "EW": Mode(
        "EW", "Extra Wide swath", "tops", 400, 40, 3.0380,
        "Same idea as IW with 5 sub-swaths: wider, shorter bursts, a faster rotation, coarser pixels. "
        "Used over sea ice and oceans.",
        "Same TOPS focusing as IW, with a stronger Doppler sweep (more folding to undo) and 5 sub-swaths.",
        (SubSwath("EW1", 1647.92, 30.29, 22.20, 7, 745, 0.645, 2.390895448),
         SubSwath("EW2", 2059.0, 40.0, 16.0, 10, 790, 0.56, 2.811502724, True),
         SubSwath("EW3", 1812.0, 42.0, 14.0, 10, 832, 0.61, 2.366195855, True),
         SubSwath("EW4", 1662.0, 46.0, 12.0, 10, 880, 0.57, 2.512694636, True),
         SubSwath("EW5", 1580.0, 49.0, 10.5, 10, 925, 0.625, 2.122855427, True)),
        2.919194958e-3),
    "WV": Mode(
        "WV", "Wave", "stripmap", 20, 5, 29.3,
        "Small 20 x 20 km Stripmap images (vignettes), one every 100 km, alternating between a steep "
        "beam (WV1) and a shallow one (WV2): 'leapfrog'. Used over the open ocean to measure swell.",
        "Each vignette is a tiny Stripmap acquisition: the same algorithm, once per vignette.",
        (SubSwath("WV1", 1650.0, 45.0, 74.0, 3, 765, 2.9, approx=True),
         SubSwath("WV2", 1650.0, 53.0, 48.0, 11, 855, 2.9, approx=True))),
}

# ECC number in the packet headers -> mode (S1-IF-ASD-PL-0007, table 3.2-4).
# Every other imaging ECC is a Stripmap variant.
ECC_MODES = {8: "IW", 9: "WV", 32: "EW"}


def mode_of(headers: dict) -> str:
    """Acquisition mode of a set of packets: 'SM', 'IW', 'EW' or 'WV'."""
    import numpy as np
    vals, counts = np.unique(headers["ecc"], return_counts=True)
    return ECC_MODES.get(int(vals[np.argmax(counts)]), "SM")


def describe_modes() -> list[dict]:
    """The table above as plain dicts (for the app)."""
    return [{"key": m.key, "name": m.name, "technique": m.technique, "swath_km": m.swath_km,
             "azimuth_res_m": m.azimuth_res_m, "cycle_s": m.cycle_s, "summary": m.summary,
             "focusing": m.focusing, "swaths": [s.name for s in m.swaths]} for m in MODES.values()]
