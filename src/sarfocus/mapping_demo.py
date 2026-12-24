"""A radar image of a real place, simulated from its terrain: to see `sarfocus map` without any product.

    slc, terrain, aoi = simulate_place()        # Ischia, an island near Naples: 788 m high

The ground is covered with small random reflectors. Each one is placed in the image with its
distance and its time, so everything the relief does to a real image is there: slopes facing the
radar are compressed and bright (foreshortening), the steepest ones fold over (layover), some
places are hidden (shadow). The terrain is real; the satellite pass, the fields and the speckle are not.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .catalog.aoi import AOI
from .catalog.geoid import geoid_height
from .catalog.terrain import Terrain
from .geocode import ground_to_radar, radar_to_ground
from .level0.constants import C_LIGHT, FC
from .mapping import RadarGrid, terrain_for_map
from .slc import SLC
from .stripmap.orbit import Orbit, pvt_to_meta
from .stripmap.simulate import circular_orbit

ISCHIA = AOI.from_bbox(13.845, 40.690, 13.975, 40.770, "Ischia (simulated image)")
PRF, DR, TX_DELAY = 1700.0, 2.3, 5.2e-3


def island_terrain(aoi, top: float = 780.0) -> Terrain:
    """An invented volcano, when the real terrain can't be downloaded."""
    from .catalog.terrain import _mercator
    w, s, e, n = aoi.bounds
    z = 13
    (x0, x1), (y1, y0) = _mercator(np.array([w, e]), np.array([s, n]), z)
    y, x = np.mgrid[int(y0) - 30:int(y1) + 30, int(x0) - 30:int(x1) + 30]
    u, v = (x - (x0 + x1) / 2) / (x1 - x0), (y - (y0 + y1) / 2) / (y1 - y0)
    r, a = np.hypot(u, v), np.arctan2(v, u)
    h = top * np.clip(1 - r / (0.36 + 0.04 * np.sin(3 * a)), 0, None) ** 1.2 * (1 + 0.15 * np.sin(5 * a))
    # ridges and valleys, ~300 m apart
    from scipy.ndimage import gaussian_filter
    bumps = gaussian_filter(np.random.default_rng(0).standard_normal(h.shape), 7)
    h = np.maximum(0, h * (1 + 0.22 * bumps / bumps.std()))
    return Terrain(h, z, int(x0) - 30, int(y0) - 30, "invented island")


def pass_over(lon: float, lat: float, incidence_deg: float = 35.0) -> tuple[dict, float, float]:
    """An ascending pass that sees this point with about this incidence angle.
    Returns its orbit records, and the time and distance of the point."""
    t = np.arange(980.0, 1021.0)
    r = {20: 740e3, 25: 762e3, 30: 793e3, 35: 834e3, 40: 886e3, 45: 953e3}
    dist = float(np.interp(incidence_deg, list(r), list(r.values())))

    def orbit_at(start):                                      # `start`: seconds since the equator
        pos, vel = circular_orbit(t - 1000 + start)
        return {"t": t, "pos": pos, "vel": vel}
    lo, hi = 0.0, 1400.0
    for _ in range(40):                                       # when is this latitude in view?
        mid = (lo + hi) / 2
        la = radar_to_ground(Orbit.from_pvt(orbit_at(mid)), 1000.0, dist)[1]
        lo, hi = (mid, hi) if la < lat else (lo, mid)
    pvt = orbit_at((lo + hi) / 2)
    turn = np.radians(lon - radar_to_ground(Orbit.from_pvt(pvt), 1000.0, dist)[0])           # turn the Earth
    rot = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
    return {"t": t, "pos": pvt["pos"] @ rot.T, "vel": pvt["vel"] @ rot.T}, 1000.0, dist


def simulate_place(aoi: AOI = ISCHIA, incidence_deg: float = 35.0, terrain: Terrain | None = None, spacing_m: float = 3.0,
                   seed: int = 0) -> tuple[SLC, Terrain, AOI]:
    if terrain is None:
        w, s, e, n = aoi.bounds
        terrain = terrain_for_map((w - 0.03, s - 0.03, e + 0.03, n + 0.03))
        if terrain.height.size == 1:
            terrain = island_terrain(aoi)
    lon0, lat0 = aoi.centre
    pvt, *_ = pass_over(lon0, lat0, incidence_deg)
    orb = Orbit.from_pvt(pvt)
    # ---- the image: large enough for the area at every height
    w, s, e, n = aoi.bounds
    sea = float(geoid_height(lon0, lat0))
    c_lon, c_lat = np.array([w, e, e, w] * 2), np.array([s, s, n, n] * 2)
    t, r, _ = ground_to_radar(orb, c_lon, c_lat, np.repeat([sea, sea + 100], 4))
    speed = 6800.0
    shape = (int(np.ptp(t) * PRF), int(np.ptp(r) / DR))
    radar = RadarGrid(orb, 0.0, PRF, float(r.min()), DR, shape, TX_DELAY)
    radar.t0 = float(t.min() + radar._late(r.mean()))
    # ---- the ground, strip by strip: reflectors every `spacing_m`, slightly displaced
    m_lat, m_lon = 111_200.0, 111_300.0 * np.cos(np.radians(lat0))
    margin = 0.01
    lats = np.arange(s - margin, n + margin, spacing_m / m_lat)
    lons = np.arange(w - margin, e + margin, spacing_m / m_lon)
    fields = np.random.default_rng(seed).uniform(0.5, 1.6, (97, 89))
    img = np.zeros(shape[0] * shape[1], np.complex128)
    d = 15.0
    inc, ue, un = radar.look(lon0, lat0, 0.0)

    def strip(k):
        rng = np.random.default_rng([seed, k])
        la, lo = (g.ravel() for g in np.meshgrid(lats[k:k + 100], lons, indexing="ij"))
        la = la + rng.uniform(-0.5, 0.5, la.size) * spacing_m / m_lat
        lo = lo + rng.uniform(-0.5, 0.5, lo.size) * spacing_m / m_lon
        h = terrain.smooth_at(lo, la)
        t, r, _ = ground_to_radar(orb, lo, la, h + sea)
        rise = (terrain.smooth_at(lo + d * ue / m_lon, la + d * un / m_lat)
                - terrain.smooth_at(lo - d * ue / m_lon, la - d * un / m_lat)) / (2 * d)
        local = inc - np.arctan(rise)                         # incidence on the slope
        # brightness of the ground: fields of ~200 m; the sea is dark
        f = fields[(la * m_lat / 210).astype(int) % 97, (lo * m_lon / 260).astype(int) % 89]
        sigma = np.where(h > 0.5, f * np.clip(np.cos(local), 0, 1) ** 2, 0.02) * (np.abs(local) < np.pi / 2)
        amp = np.sqrt(sigma * np.sqrt(1 + rise**2) / 2) * (rng.standard_normal(la.size) + 1j * rng.standard_normal(la.size))
        i, j = (np.rint(v).astype(int) for v in radar.pixel(t, r))
        ok = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
        return i[ok] * shape[1] + j[ok], amp[ok]
    with ThreadPoolExecutor() as pool:
        for at, amp in pool.map(strip, range(0, lats.size, 100)):
            np.add.at(img, at, amp)
    rng = np.random.default_rng(seed + 1)
    noise = 0.05 * (rng.standard_normal(img.size) + 1j * rng.standard_normal(img.size))
    data = (img + noise).reshape(shape).astype(np.complex64)
    meta = {"product": "S1X_DEMO_MAP", "mode": "SM", "polarisation": "hh", "wavelength_m": C_LIGHT / FC, "prf_hz": PRF,
            "r_first_m": radar.r0, "range_pixel_m": DR, "azimuth_pixel_m": speed / PRF, "azimuth_time_s": radar.t0,
            "incidence_deg": [incidence_deg] * 2, "looks": [1, 1], "orbit": pvt_to_meta(pvt), "tx_delay_s": TX_DELAY}
    meta["aoi"] = {"name": aoi.name, "ring": [list(p) for p in aoi.ring]}
    return SLC(data, meta), terrain, aoi
