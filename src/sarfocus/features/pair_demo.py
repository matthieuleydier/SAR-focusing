"""Two passes over a real island, simulated: an interferogram whose right answer is known.

    ref, sec, terrain, truth = simulate_pair(bn=150, days=12)

The ground is made of small reflectors, the same for both passes. Each is drawn where a perfect processor
would put it, with the phase of its true distance, exp(-j 4 pi R / lambda): the fringes are *not* painted, they
come out of the distances. What is in the second pass:

    - another orbit, `bn` metres across the line of sight, not perfectly parallel      -> flat earth + relief
    - the summit rose by `uplift` metres (invented!)                                   -> the movement to find
    - some fields changed: the longer `days`, the more they did; the sea always does   -> coherence

    ref, sec, terrain, truth = simulate_pair(mode="IW", aoi=BRIANCON)

In IW, three bursts of IW1 over the mountains around Briancon. Each burst is drawn on its own with its running Doppler
(strips.py), and the two passes do not start their bursts at exactly the same place.

With dn: the air of the second day has another refractive index (atmosphere.py), `dn` millionths more at sea level, fading with height
(as water vapour does), plus some turbulence. By default there is none, and the only phase left is the movement.

Real: the relief (if it can be downloaded). Invented: the orbits, the fields, the movement, the air. The images are drawn directly, without raw
data; the path through our own focusing is checked in tests/test_interferogram.py.
"""

from __future__ import annotations

import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from scipy import fft as sfft
from scipy.ndimage import map_coordinates

from ..catalog.aoi import AOI
from ..catalog.geoid import geoid_height
from ..catalog.terrain import Terrain
from ..geocode import geodetic_to_ecef, ground_to_radar
from ..level0.constants import C_LIGHT, FC
from ..mapping import RadarGrid, terrain_for_map
from ..modes import MODES
from ..mapping_demo import DR, ISCHIA, PRF, TX_DELAY, island_terrain, pass_over
from ..slc import SLC
from ..stripmap.orbit import Orbit, pvt_to_meta
from ..tops.steering import fm_rate, steering_doppler_rate
from .strips import Strip

LAM = C_LIGHT / FC
OVER = 3                                                  # finer grid on which the reflectors are dropped
BAND_AZ, BAND_RG = 1300.0, 42e6                           # bandwidths of the images [Hz]
FIRST_DAY = dt.datetime(2026, 1, 1, 17, 5, 0)
INVENTED = "invented island"
INCIDENCE = 35.0
VAPOUR_M = 2000.0                                         # height over which the water vapour is divided by e
BRIANCON = AOI.from_bbox(6.56, 44.79, 6.72, 45.01, "Briancon")


@dataclass(frozen=True)
class Radar:
    """What changes from one mode to the other."""
    prf: float                    # lines per second
    dr: float
    band_az: float                # bandwidths of the images [Hz]
    band_rg: float
    tx_delay: float
    pol: str
    spacing_m: float              # distance between two reflectors


# IW1: ~320 Hz of Doppler per target, as our focusing keeps (tops/focus.py)
RADARS = {"SM": Radar(PRF, DR, BAND_AZ, BAND_RG, TX_DELAY, "hh", 3.0),
          "IW": Radar(1 / MODES["IW"].azimuth_step_s, C_LIGHT / 2 / 64.345e6, 320.0, 50e6, TX_DELAY, "vv", 6.0)}
LATE_S = 0.0031                                           # the bursts of the second pass start this late


def demo_terrain(aoi=ISCHIA) -> Terrain:
    w, s, e, n = aoi.bounds
    t = terrain_for_map((w - 0.03, s - 0.03, e + 0.03, n + 0.03))
    return island_terrain(aoi) if t.height.size == 1 else t


def second_pass(pvt: dict, t0: float, lon: float, lat: float, bn: float, bpar: float, days: float,
                drift: float = 0.03) -> dict:
    """The orbit of the second pass: the first one moved by (bn, bpar) as seen from (lon, lat), `days` later.
    drift [m/s]: the two tracks are not perfectly parallel."""
    orb = Orbit.from_pvt(pvt)
    s, v, p = orb.position(t0)[0], orb.velocity(t0)[0], geodetic_to_ecef(lon, lat, 0.0)[0]
    los, v = (p - s) / np.linalg.norm(p - s), v / np.linalg.norm(v)
    n = np.cross(v, los)
    n *= np.sign(n @ s) / np.linalg.norm(n)
    since = (pvt["t"] - t0)[:, None]
    return {"t": pvt["t"] + round(days * 86400) + 0.2137,                 # never at the same fraction of a second
            "pos": pvt["pos"] + bn * n + bpar * los + drift * n * since, "vel": pvt["vel"] + drift * n}


class Ground:
    """The reflectors, strip by strip, always the same for a given seed."""

    def __init__(self, terrain, aoi, spacing_m, uplift, seed, dn=0.0, turbulence=0.0):
        self.terrain, self.seed, self.uplift, self.spacing = terrain, seed, uplift, spacing_m
        w, s, e, n = aoi.bounds
        self.lon0, self.lat0 = aoi.centre
        self.m_lat, self.m_lon = 111_200.0, 111_300.0 * np.cos(np.radians(self.lat0))
        self.lats = np.arange(s - 0.01, n + 0.01, spacing_m / self.m_lat)
        self.lons = np.arange(w - 0.01, e + 0.01, spacing_m / self.m_lon)
        rng = np.random.default_rng(seed)
        self.bright = rng.uniform(0.5, 1.6, (97, 89))
        # how many days before a field no longer looks like itself: rock and houses, meadows, crops
        self.memory = rng.choice([400.0, 60.0, 12.0], (97, 89), p=[0.45, 0.35, 0.2])
        self.sea = float(geoid_height(self.lon0, self.lat0))
        # the uplift is centred on the highest point, away from the edges
        y, x = np.meshgrid(np.linspace(s + (n - s) / 4, n - (n - s) / 4, 200), np.linspace(w + (e - w) / 4, e - (e - w) / 4, 200), indexing="ij")
        h = terrain.smooth_at(x, y)
        k = np.unravel_index(np.argmax(h), h.shape)
        self.top = float(x[k]), float(y[k])
        # turbulence: smooth, stronger at large scale (power of the spectrum ~ frequency^-8/3), on a grid of 100 m
        self.dn, self.box = dn, (w - 0.02, s - 0.02)
        shape = (int((n - s + 0.04) * self.m_lat / 100) + 2, int((e - w + 0.04) * self.m_lon / 100) + 2)
        big = [2 * v for v in shape]                       # twice too large: a Fourier transform makes the edges look alike
        f = np.hypot(sfft.fftfreq(big[0])[:, None], sfft.fftfreq(big[1])[None])
        f[0, 0] = np.inf
        noise = sfft.ifft2(sfft.fft2(np.random.default_rng([seed, 11]).standard_normal(big)) * f ** (-4 / 3)).real[:shape[0], :shape[1]]
        self.turbulence = turbulence * (noise - noise.mean()) / noise.std()

    def air(self, lon, lat, h):
        """Extra path in the air of the second day [m], one way, along the line of sight."""
        layers = 1e-6 * self.dn * VAPOUR_M * np.exp(-h / VAPOUR_M) / np.cos(np.radians(INCIDENCE))
        at = [(lat - self.box[1]) * self.m_lat / 100, (lon - self.box[0]) * self.m_lon / 100]
        return layers + map_coordinates(self.turbulence, at, order=1, mode="nearest")

    def movement(self, lon, lat):
        """What the ground rose between the two passes [m]: a bump ~2 km wide."""
        d2 = ((lon - self.top[0]) * self.m_lon) ** 2 + ((lat - self.top[1]) * self.m_lat) ** 2
        return self.uplift * np.exp(-d2 / (2 * 1100.0**2))

    def field(self, lon, lat):
        return (lat * self.m_lat / 210).astype(int) % 97, (lon * self.m_lon / 260).astype(int) % 89

    def coherence(self, lon, lat, days):
        """Of the ground alone, without the thermal noise."""
        return np.where(self.terrain.smooth_at(lon, lat) > 0.5, np.exp(-abs(days) / self.memory[self.field(lon, lat)]), 0.0)

    def strip(self, k, days):
        """Reflectors of 100 rows: lon, lat, height, amplitude. days = 0: the first pass."""
        rng = np.random.default_rng([self.seed, k])
        la, lo = (g.ravel() for g in np.meshgrid(self.lats[k:k + 100], self.lons, indexing="ij"))
        la = la + rng.uniform(-0.5, 0.5, la.size) * self.spacing / self.m_lat
        lo = lo + rng.uniform(-0.5, 0.5, lo.size) * self.spacing / self.m_lon
        h = self.terrain.smooth_at(lo, la)

        def draw(r):
            return (r.standard_normal(la.size) + 1j * r.standard_normal(la.size)) / np.sqrt(2)
        a = draw(rng)
        if days:
            g = self.coherence(lo, la, days)
            a = g * a + np.sqrt(1 - g**2) * draw(np.random.default_rng([self.seed, k, round(days * 100) & 0xFFFFFFFF]))
        amp = np.sqrt(np.where(h > 0.5, self.bright[self.field(lo, la)], 0.03)) * a
        if days and (self.dn or self.turbulence.any()):
            amp = amp * np.exp(-4j * np.pi / LAM * self.air(lo, la, h))      # only the phase: a few cm do not move a pixel
        return lo, la, h + self.sea + (self.movement(lo, la) if days else 0.0), amp


def draw_image(radar: RadarGrid, ground: Ground, days: float, noise: float, seed: int, kind: Radar = RADARS["SM"], carrier=None) -> np.ndarray:
    """Every reflector -> its place in the image, then the bandwidth of the radar gives it its width.
    carrier(line, column): phase of a running Doppler (strips.py). It is removed from each reflector at its true place and put back on
    each pixel: in between the spectrum stands still, and is filtered as in Stripmap."""
    ny, nx = (sfft.next_fast_len(n + 32) for n in radar.shape)
    fine = np.zeros((ny * OVER, nx * OVER), np.complex64)

    def strip(k):
        lo, la, h, amp = ground.strip(k, days)
        t, r, _ = ground_to_radar(radar.orbit, lo, la, h)
        i, j = (OVER * (v + 16) for v in radar.pixel(t, r))
        ok = (i >= 0) & (i < fine.shape[0] - 1) & (j >= 0) & (j < fine.shape[1] - 1)
        if not ok.any():
            return None
        i, j, a = i[ok], j[ok], (amp * np.exp(-4j * np.pi / LAM * r))[ok]
        if carrier is not None:
            a = a * np.exp(-1j * carrier(i / OVER - 16, j / OVER - 16))
        a0, b0 = i.astype(int), j.astype(int)
        u, v = i - a0, j - b0
        top, n, m = a0.min(), np.ptp(a0) + 2, fine.shape[1]
        box = np.zeros((n, m), np.complex128).ravel()
        for di, dj, w in ((0, 0, (1 - u) * (1 - v)), (1, 0, u * (1 - v)), (0, 1, (1 - u) * v), (1, 1, u * v)):
            at = (a0 - top + di) * m + b0 + dj                            # shared between the 4 nearest cells
            box += np.bincount(at, (a * w).real, box.size) + 1j * np.bincount(at, (a * w).imag, box.size)
        return top, box.reshape(n, m)
    with ThreadPoolExecutor(4) as pool:
        for got in pool.map(strip, range(0, ground.lats.size, 100)):
            if got:
                fine[got[0]:got[0] + got[1].shape[0]] += got[1]
    spec = sfft.fft(fine, axis=0, workers=-1, overwrite_x=True)
    fi, fj = np.rint(sfft.fftfreq(ny, 1 / ny)).astype(int), np.rint(sfft.fftfreq(nx, 1 / nx)).astype(int)
    spec = sfft.fft(spec[fi], axis=1, workers=-1)[:, fj]                 # frequencies of the image only

    def window(f, fs, band):                                              # Hamming, as in our focusing
        w = np.where(np.abs(f * fs) < band / 2, 0.54 + 0.46 * np.cos(2 * np.pi * f * fs / band), 0)
        return w / np.sinc(f / OVER) ** 2                                 # and undo the sharing between cells
    spec *= window(sfft.fftfreq(ny), kind.prf, kind.band_az)[:, None].astype(np.float32)
    spec *= window(sfft.fftfreq(nx), C_LIGHT / 2 / kind.dr, kind.band_rg)[None].astype(np.float32)
    img = sfft.ifft2(spec, workers=-1)[16:16 + radar.shape[0], 16:16 + radar.shape[1]]
    if carrier is not None:
        img = img * np.exp(1j * carrier(np.arange(img.shape[0])[:, None], np.arange(img.shape[1])[None])).astype(np.complex64)
    img /= np.sqrt(np.mean(np.abs(img) ** 2))
    rng = np.random.default_rng([seed, 7])
    img += noise / np.sqrt(2) * (rng.standard_normal(img.shape, np.float32) + 1j * rng.standard_normal(img.shape, np.float32))
    return img.astype(np.complex64)


def draw_bursts(radar: RadarGrid, ground: Ground, days: float, noise: float, seed: int, kind: Radar, centre: float):
    """The same in IW. centre: line at the middle of the central burst. Returns (image, extra, bursts), as tops/process.py makes them."""
    sub, cycle = MODES["IW"].swath("IW1"), MODES["IW"].cycle_s * radar.prf
    v_sat, v_eff = 7590.0, 7090.0                         # typical velocities (stripmap/orbit.py)
    ks = steering_doppler_rate(sub.steering_deg_s, v_sat, LAM)
    r = radar.r0 + np.arange(radar.shape[1]) * radar.dr
    kt = np.polyfit(np.arange(r.size), ks / (1 - ks / fm_rate(r, v_eff, LAM)), 3)
    n = radar.shape[0]
    half, shared = cycle / 2, 60                          # lines seen by both bursts on each side of the seam
    img, extra, bursts = np.zeros(radar.shape, np.complex64), {}, []
    for b in range(-9, 10):
        mid = centre + b * cycle
        first, last = max(0, round(mid - half)), min(n, round(mid + half))
        if last - first < 2:
            continue
        a, z = max(0, first - shared), min(n, last + shared)
        s = Strip(img, a, first, last, radar.prf, np.array([0.0]), kt, mid)
        part = draw_image(replace(radar, t0=radar.t0 + a / radar.prf, shape=(z - a, radar.shape[1])), ground, days, noise, seed + 10 * len(bursts), kind,
                          lambda i, j, s=s, a=a: s.carrier(i + a, j))
        img[first:last] = part[first - a:last - a]
        for side, x in (("before", part[:first - a]), ("after", part[last - a:])):
            if x.shape[0]:
                extra[f"burst_{len(bursts)}_{side}"] = x.copy()
        at = np.linspace(0, r.size - 1, 5)
        bursts.append({"first_line": first, "last_line": last - 1, "mid_line": mid, "fdc_hz": 0.0, "doppler_mid_hz": [0.0] * 5,
                       "doppler_slope_hz_per_s": np.polyval(kt, at).tolist()})
    return img, extra, bursts


def demo_name(mode: str = "SM", bn: float | None = None, days: float = 0) -> str:
    """Product name of a simulated image. bn = None: the first pass."""
    return f"S1X_DEMO_IFG_{'' if mode == 'SM' else mode + '_'}" + ("REF" if bn is None else f"{days:g}D_BN{bn:g}")


def simulate_pair(bn: float = 150.0, days: float = 12.0, bpar: float = 40.0, uplift: float = 0.05, terrain: Terrain | None = None,
                  aoi=None, spacing_m: float | None = None, noise: float = 0.15, seed: int = 0, first: SLC | None = None, mode: str = "SM",
                  dn: float = 0.0, turbulence: float = 0.0):
    """Returns (first image, second image, terrain, truth). `first`: the first image of an earlier call with the
    same options, to not draw it again. dn: change of refractivity at sea level; turbulence [m rms]. truth: the Ground object, which knows the movement and the coherence."""
    if days == 0:
        raise ValueError("the two passes need at least a fraction of a day between them")
    if abs(bn) > 5000:
        raise ValueError(f"with Bn = {bn:.0f} m the two images would have (almost) nothing in common: stay under 5000 m")
    aoi = aoi or (ISCHIA if mode == "SM" else BRIANCON)
    kind = RADARS[mode]
    terrain = terrain or demo_terrain(aoi)
    lon0, lat0 = aoi.centre
    pvt, t_mid, _ = pass_over(lon0, lat0, INCIDENCE)
    gps = (FIRST_DAY - dt.datetime(1980, 1, 6)).total_seconds()
    pvt = dict(pvt, t=pvt["t"] - t_mid + gps)
    ground = Ground(terrain, aoi, spacing_m or kind.spacing_m, uplift, seed, dn, turbulence)
    w, s, e, n = aoi.bounds
    c_lon, c_lat = np.array([w, e, e, w] * 2), np.array([s, s, n, n] * 2)
    level = ground.sea + (0.0 if mode == "SM" else float(terrain.height.mean()))
    slcs = []
    for k, records in enumerate((pvt, second_pass(pvt, gps, lon0, lat0, bn, bpar, days))):
        if k == 0 and first is not None:
            slcs.append(first)
            continue
        orb = Orbit.from_pvt(records)
        t, r, _ = ground_to_radar(orb, c_lon, c_lat, np.repeat([level, level + 100], 4))
        shape = (int(np.ptp(t) * kind.prf), int(np.ptp(r) / kind.dr))
        radar = RadarGrid(orb, 0.0, kind.prf, float(r.min()) + 11.3 * k, kind.dr, shape, kind.tx_delay)
        radar.t0 = float(t.min() + radar._late(r.mean()))
        d = days if k else 0.0
        extra, more = {}, {}
        if mode == "SM":
            img = draw_image(radar, ground, d, noise, seed + k)
        else:
            t_mid, r_mid, _ = ground_to_radar(orb, lon0, lat0, level)
            centre = float(radar.pixel(t_mid, r_mid)[0][0]) + k * LATE_S * kind.prf
            img, extra, bursts = draw_bursts(radar, ground, d, noise, seed + 100 * k, kind, centre)
            more = {"swath": "IW1", "bursts": bursts}
        when = FIRST_DAY + dt.timedelta(days=round(d * 86400) / 86400)
        name = demo_name(mode) if k == 0 else demo_name(mode, bn, d)
        slcs.append(SLC(img, {
            "product": name, "mode": mode, "polarisation": kind.pol, "wavelength_m": LAM, "prf_hz": kind.prf, "r_first_m": radar.r0,
            "range_pixel_m": kind.dr, "azimuth_pixel_m": 6800.0 / kind.prf, "azimuth_time_s": radar.t0, "incidence_deg": [35.0, 35.0],
            "doppler_centroid_hz": [0.0, 0.0], "range_bandwidth_hz": kind.band_rg, "looks": [1, 1], "orbit": pvt_to_meta(records),
            "tx_delay_s": kind.tx_delay, "start_time": when.isoformat(), "orbit_direction": "ASCENDING", "relative_orbit": None,
            "demo_terrain": terrain.source, "aoi": {"name": aoi.name, "ring": [list(p) for p in aoi.ring], "mean_height_m": level},
            "demo_air": {"dn_sea_level": dn, "scale_m": VAPOUR_M} if k and dn else None, **more}, extra))
    return slcs[0], slcs[1], terrain, ground
