"""How far apart were the two satellites? The baselines of a pair.

Two images make an interferogram when the satellite came back (almost) to the same place. "Almost" is described
by two numbers:

    Bt   temporal baseline: the days between the two passes. The longer, the more the ground changed
         (plants, ploughing, rain): the phase becomes noise. This is seen in the coherence.
    Bn   normal (or perpendicular) baseline: the distance between the two satellites, measured across the
         line of sight. With Bn = 0 both see the relief in the same way and it disappears from the
         interferogram; the larger it is, the more the relief shows, like two eyes further apart.

At zero Doppler of a point P, B goes from the first satellite S1 to the second S2:

                 n                los   from S1 to P, the line of sight
        S1 *---/                  n     across it, upwards and away from the track
            \\ / B                 Bpar = B . los     changes the distance:  R2 - R1 ~ -Bpar
             *  S2                Bn   = B . n       changes the point of view
              \\ los

Height of ambiguity: the height that makes one fringe (one full colour cycle),

    Ha = lambda R sin(incidence) / (2 |Bn|)          Bn = 150 m: ~90 m    Bn = 30 m: ~450 m

Critical baseline: the two passes see the same ground cell under angles so different that their speckle has nothing
in common any more. Several km in Stripmap, while Sentinel-1 stays within ~100-200 m: not a worry here.

Precision: these numbers come from the on-board orbit in the raw data (1.6 m from ESA's on the product
that was checked), so Bn is right to a few metres at best.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..geocode import geodetic_to_ecef, ground_to_radar, radar_to_ground
from ..level0.constants import C_LIGHT
from ..mapping import RadarGrid

DAY = 86400.0


@dataclass
class Baseline:
    """Baselines in the middle of the image. All lengths in metres."""
    bn: float                     # normal; > 0: the second satellite is above / beyond the line of sight of the first
    bpar: float                   # along the line of sight; > 0: the second one is closer to the ground
    bt_days: float                # > 0: the second image is the later one
    bn_near: float                # Bn is not the same across the swath
    bn_far: float
    range_m: float
    incidence_deg: float
    height_of_ambiguity: float    # inf when Bn ~ 0
    critical: float | None        # None: bandwidth not known

    def to_dict(self) -> dict:
        d = asdict(self)
        if not np.isfinite(self.height_of_ambiguity):
            d["height_of_ambiguity"] = None               # JSON has no infinity
        return d


def baseline_at(orbit1, orbit2, lon: float, lat: float, height: float = 0.0):
    """(Bn, Bpar, R1) for one point of the ground."""
    p = geodetic_to_ecef(lon, lat, height)[0]
    t1, r1, _ = ground_to_radar(orbit1, lon, lat, height)
    t2, _, _ = ground_to_radar(orbit2, lon, lat, height)
    if np.isnan(t1[0]) or np.isnan(t2[0]):
        raise ValueError("the two images do not show the same ground: they need the same relative orbit and the same area")
    s1, s2, v = orbit1.position(t1)[0], orbit2.position(t2)[0], orbit1.velocity(t1)[0]
    los, v = (p - s1) / r1[0], v / np.linalg.norm(v)
    n = np.cross(v, los)
    n *= np.sign(n @ s1) / np.linalg.norm(n)              # upwards
    b = s2 - s1
    return float(b @ n), float(b @ los), float(r1[0])


def pair_baseline(ref: RadarGrid, sec: RadarGrid, height: float = 0.0, wavelength: float = 0.05546576,
                  bandwidth_hz: float | None = None) -> Baseline:
    """Baselines of two images, from their orbits. `height`: of the ground, above the ellipsoid."""
    ny, nx = ref.shape
    bn, bpar, r, look = [], [], [], None
    for col in (0, nx / 2, nx - 1):
        t, rg = ref.time_range(ny / 2, col)
        lon, lat = radar_to_ground(ref.orbit, float(t), float(rg), height)
        a, b, c = baseline_at(ref.orbit, sec.orbit, lon, lat, height)
        bn.append(a)
        bpar.append(b)
        r.append(c)
        if len(bn) == 2:
            look = ref.look(lon, lat, height)[0]
    ha = wavelength * r[1] * np.sin(look) / (2 * abs(bn[1])) if abs(bn[1]) > 0.5 else float("inf")
    crit = wavelength * r[1] * np.tan(look) * bandwidth_hz / C_LIGHT if bandwidth_hz else None
    crit = None if crit is None else float(crit)
    days = (float(sec.time_range(sec.shape[0] / 2, 0)[0]) - float(ref.time_range(ny / 2, 0)[0])) / DAY
    return Baseline(bn[1], bpar[1], days, bn[0], bn[2], r[1], float(np.degrees(look)), float(ha), crit)


def overlap(ref: RadarGrid, sec: RadarGrid, height: float = 0.0) -> float:
    """Part of the first image that the second one also shows (0 to 1). Costs nothing: only orbits."""
    corners = ref.outline(height, 3)
    t, r, right = ground_to_radar(sec.orbit, corners[:, 0], corners[:, 1], height)
    if np.isnan(t).any() or not right.all():
        return 0.0
    out = 1.0
    for mine, n1, n2 in zip(sec.pixel(t, r), ref.shape, sec.shape):
        a, b = max(0.0, mine.min()), min(n2 - 1.0, mine.max())
        out *= max(0.0, b - a) / max(np.ptp(mine), 1.0)
    return float(min(1.0, out))
