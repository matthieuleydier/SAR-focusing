"""Where is the land in the radar image, and where are the ships on the map?

**Masking the land.** The terrain model says which places are above the sea. But the radar image is not a map: a pixel is a
distance, and the top of a cliff is *closer* to the satellite than its foot. It is drawn over the sea, in front of the coast:

    shift on the ground, towards the radar = height / tan(incidence)        200 m of cliff, 35 deg -> 290 m of false sea

So the mask of the map can't be used as it is. Every piece of land is sent to its place in the image with its height
(geocode.ground_to_radar), and what it covers is masked, plus a margin (`MARGIN_M`): the terrain model has pixels of 20 to 40 m, piers and
rocks are not in it, and the tide moves the line.

**Placing the ships.** The other way round: line and column -> time and distance -> the point of the *sea surface* seen at that
time and distance. The height of the sea is that of the geoid, up to 50 m from the ellipsoid: forgetting it would move the
ships by 70 m.

What is NOT solved:
- Ships in a harbour or within the margin are lost with the land.
- Land below 0.5 m (polders, salt marshes, sandbanks) is not known as land by the terrain model. Groups longer than `MAX_SHIP_M` are
  thrown away for this reason, but small bright pieces stay. `to_land_m` tells which ships are close to the mask: doubt them first.
- A moving ship is shifted along the track by (R / V) x its speed towards the radar: 10 knots -> up to ~600 m. Not corrected: one image does
  not give this speed.
- Bright land can come back as ghosts on the sea, like the ships below. Not flagged.

**Ghosts of ships.** The radar measures the Doppler only modulo the pulse rate (PRF). The weak echoes from the side of the beam are taken for
another Doppler, so a very bright ship appears a second time, about 25 dB weaker, before and after its place along the track:

    shift = PRF / ka   (ka = 2 V^2 / (lambda R), the Doppler rate)          IW: ~0.8 s = ~5 km

`find_ghosts` looks for these copies. They are flagged, not removed: a small boat can really be there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

from ..catalog.geoid import geoid_height
from ..catalog.terrain import TILE as TERRAIN_TILE
from ..catalog.terrain import Terrain
from ..geocode import ground_to_radar, radar_to_ground
from ..mapping import RadarGrid, ground_pixel

LAND_M = 0.5               # above this, it is land (the sea is 0 in the terrain model)
MARGIN_M = 100.0
MAX_SHIP_M = 600.0         # the longest ships are 400 m; their side lobes make them look a little longer
BLOCK_M = 30.0             # the mask is computed with pixels of about this size, like the terrain


@dataclass
class LandMask:
    """Coarse images: one pixel = `step` lines x columns of the SLC."""
    land: np.ndarray           # what the land covers in the radar image, height included
    flat: np.ndarray           # the same if the land had no height: what a map would say
    distance: np.ndarray       # to the nearest land [m]; inf without land
    step: tuple[int, int]
    margin_m: float

    @property
    def water(self) -> np.ndarray:
        return self.distance > self.margin_m

    def water_for(self, shape, looks) -> np.ndarray:
        """For ships.detect_ships: the same, on an image averaged by `looks`."""
        i = np.minimum((np.arange(shape[0]) * looks[0] + looks[0] // 2) // self.step[0], self.land.shape[0] - 1)
        j = np.minimum((np.arange(shape[1]) * looks[1] + looks[1] // 2) // self.step[1], self.land.shape[1] - 1)
        return self.water[np.ix_(i, j)]

    def distance_at(self, row: float, col: float) -> float:
        i, j = (min(int(v // s), n - 1) for v, s, n in zip((row, col), self.step, self.land.shape))
        return float(self.distance[i, j])


def land_mask(slc, terrain: Terrain, radar: RadarGrid | None = None, margin_m: float = MARGIN_M) -> LandMask:
    if terrain.height.size == 1:
        raise ValueError("the land can't be masked without the terrain (no internet?)")
    radar = radar or RadarGrid.from_slc(slc)
    # a very large image has a coarser terrain: the margin can't be thinner than its pixels
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (terrain.y0 + terrain.height.shape[0] / 2) / (TERRAIN_TILE * 2**terrain.zoom)))))
    margin_m = max(margin_m, 40_075_017 * np.cos(np.radians(lat)) / (TERRAIN_TILE * 2**terrain.zoom))
    pixel = ground_pixel(slc)
    step = tuple(max(1, round(BLOCK_M / p)) for p in pixel)
    shape = tuple(-(-n // s) for n, s in zip(slc.shape, step))
    land, flat = np.zeros(shape, bool), np.zeros(shape, bool)
    # four points per terrain pixel: stretched slopes leave no hole
    n = TERRAIN_TILE * 2**terrain.zoom
    for first in range(0, terrain.height.shape[0], 256):
        i, j = np.nonzero(terrain.height[first:first + 256] > LAND_M)
        if i.size == 0:
            continue
        y = (i[:, None] + first + np.array([0.25, 0.25, 0.75, 0.75])).ravel()
        x = (j[:, None] + np.array([0.25, 0.75, 0.25, 0.75])).ravel()
        lon = (x + terrain.x0) / n * 360 - 180
        lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (y + terrain.y0) / n))))
        sea = geoid_height(lon, lat)
        for out, h in ((land, terrain.smooth_at(lon, lat)), (flat, 0.0)):
            t, r, right = ground_to_radar(radar.orbit, lon, lat, sea + h)
            a, b = radar.pixel(t, r)
            ok = right & np.isfinite(a) & (a > -0.5) & (a < slc.shape[0] - 0.5) & (b > -0.5) & (b < slc.shape[1] - 0.5)
            out[(np.rint(a[ok]) // step[0]).astype(int), (np.rint(b[ok]) // step[1]).astype(int)] = True
    land |= flat
    size = [s * p for s, p in zip(step, pixel)]
    distance = distance_transform_edt(~land, sampling=size).astype(np.float32) if land.any() else np.full(shape, np.inf, np.float32)
    return LandMask(land, flat, distance, step, margin_m)


def locate(radar: RadarGrid, row: float, col: float) -> tuple[float, float]:
    """(lon, lat) of something floating on the sea, seen at this line and column."""
    t, r = radar.time_range(row, col)
    lon, lat = radar_to_ground(radar.orbit, float(t), float(r), 0.0)
    return radar_to_ground(radar.orbit, float(t), float(r), float(geoid_height(lon, lat)))


def split_too_large(ships):
    """(what can be a ship, what is too long to be one: land that the terrain model does not know)"""
    return [s for s in ships if s.length_m <= MAX_SHIP_M], [s for s in ships if s.length_m > MAX_SHIP_M]


def find_ghosts(ships, meta: dict, along_m: float = 200.0, across_m: float = 300.0, weaker_db: float = 15.0) -> list[int | None]:
    """For each ship: the index of the much brighter one of which it may be the ghost, or None. The tolerance is wide, above all
    across the track: the copy is focused with the curve of another Doppler, so it is smeared and a little displaced."""
    if not ships:
        return []
    row, col, db = (np.array([getattr(s, k) for s in ships]) for k in ("row", "col", "contrast_db"))
    v, r = float(np.mean(meta["v_eff_m_s"])), meta["r_first_m"] + col * meta["range_pixel_m"]
    prf = meta.get("pulse_prf_hz", meta["prf_hz"])                             # IW, EW: prf_hz is the rate of the lines, not of the pulses
    shift = prf * meta["wavelength_m"] * r / (2 * v**2) * meta["prf_hz"]       # in lines
    across = meta["range_pixel_m"] / np.sin(np.radians(np.mean(meta["incidence_deg"])))
    out = []
    for k in range(len(ships)):
        far = np.abs(np.abs(row - row[k]) - shift) * meta["azimuth_pixel_m"]
        ok = np.flatnonzero((far < along_m) & (np.abs(col - col[k]) * across < across_m) & (db > db[k] + weaker_db))
        out.append(int(ok[np.argmax(db[ok])]) if ok.size else None)
    return out


def seen_twice(ships, positions) -> list[bool]:
    """Two sub-swaths overlap by ~2 km: True for the weaker copy of a ship seen in both. ships: one list with those of all the sub-swaths."""
    out = [False] * len(ships)
    for i in sorted(range(len(ships)), key=lambda k: -ships[k].contrast_db):
        if out[i]:
            continue
        lon, lat = positions[i]
        for j in range(len(ships)):
            if j != i and not out[j] and ships[j].contrast_db <= ships[i].contrast_db:
                x, y = (positions[j][0] - lon) * 111_300 * np.cos(np.radians(lat)), (positions[j][1] - lat) * 111_200
                out[j] = bool(np.hypot(x, y) < 50 + ships[i].length_m / 2)
    return out
