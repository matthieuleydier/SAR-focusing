"""SAR-coding: where does a point of the map fall in the radar image?

A radar image has no latitude or longitude. Its two axes are

    azimuth time t   when the satellite passed closest to the target (zero Doppler)
    slant range  R   the distance at that moment

To find an area of the map (AOI) in the image, each of its points goes through:

    1. (longitude, latitude, height) -> P, a point in space (Earth-fixed X, Y, Z)
    2. find t such that  (P - S(t)) . V(t) = 0     S, V: position and speed of the satellite
       "the line of sight is perpendicular to the flight": that is what zero Doppler means
    3. R = |P - S(t)|

The AOI, a rectangle on the map, becomes a rotated and slightly bent shape in (t, R).
We focus the smallest (t, R) rectangle around it, plus a buffer (5 % on each side):

    aoi  ->  aoi_window(...)  ->  RadarWindow(t0, t1, r0, r1)  ->  focus only that

This is "backward" geocoding. The other way round (t, R) -> (lon, lat) is
`stripmap.orbit.locate_target`; `geolocation_grid` uses it to tell, for a coarse grid of
pixels of the image, where they are on the map.

Precision: to find an area, the packet time is used as the azimuth time, without correcting
for the few milliseconds between the pulse and its echo (~20 m along track). To put the image
on the map, mapping.py does correct it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

import numpy as np

from .level0.constants import C_LIGHT, FC
from .modes import MODES
from .stripmap.orbit import WGS84_A, WGS84_E2, Orbit, ecef_to_geodetic, locate_target

log = logging.getLogger("sarfocus")
LAM = C_LIGHT / FC
TOPS_MIGRATION_M = 150.0       # lost at far range in IW / EW: these targets migrate out of the window
POINT_RADIUS_KM = 5.0          # what "a point" means when no radius is given


# ----------------------------------------------------------------------------- one point
def geodetic_to_ecef(lon, lat, h=0.0) -> np.ndarray:
    """Step 1: longitude, latitude [deg], height [m] -> (n, 3) X, Y, Z on the WGS84 ellipsoid."""
    lon, lat, h = np.broadcast_arrays(np.radians(np.atleast_1d(lon)), np.radians(np.atleast_1d(lat)),
                                      np.asarray(h, float))
    n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
    return np.column_stack([(n + h) * np.cos(lat) * np.cos(lon), (n + h) * np.cos(lat) * np.sin(lon),
                            (n * (1 - WGS84_E2) + h) * np.sin(lat)])


def ground_to_radar(orbit: Orbit, lon, lat, h=0.0, max_outside_s: float = 20.0):
    """Steps 2 and 3, for many points at once (Newton's method on t).

    Returns (t, R, right): azimuth time [s], slant range [m], and whether the point is on
    the right of the track, where Sentinel-1 looks. t is NaN for the points passed more
    than `max_outside_s` before or after the orbit records."""
    P = geodetic_to_ecef(lon, lat, h)
    lo, hi = orbit.samples["t"][0] - max_outside_s, orbit.samples["t"][-1] + max_outside_s
    t = np.full(P.shape[0], (lo + hi) / 2)
    for _ in range(20):
        S, V, A = orbit.position(t), orbit.velocity(t), orbit.acceleration(t)
        d = P - S
        f = np.sum(d * V, axis=1)                                  # what must be zero
        slope = np.sum(d * A, axis=1) - np.sum(V * V, axis=1)      # its derivative in t
        new = np.clip(t - f / slope, lo, hi)
        done = np.abs(new - t).max() < 1e-9
        t = new
        if done:
            break
    S, V = orbit.position(t), orbit.velocity(t)
    d = P - S
    right = np.sum(d * np.cross(V, S), axis=1) > 0
    outside = (t <= lo) | (t >= hi)
    return np.where(outside, np.nan, t), np.linalg.norm(d, axis=1), right


def tx_delay(headers: dict, packets) -> float:
    """How long before the time written in a packet its pulse was transmitted [s].

    The echo of a pulse comes back ~5 ms later; meanwhile the radar has sent about ten others
    ("rank"). A packet is dated at the start of the listening interval: rank x PRI too late."""
    return float(np.median(headers["rank"][packets] * headers["pri_s"][packets]))


def doppler_history(orbit: Orbit, lon, lat, h, t) -> np.ndarray:
    """Doppler frequency of one ground point at the times t (for the figure): zero when
    the satellite is the closest."""
    d = geodetic_to_ecef(lon, lat, h) - orbit.position(t)
    return 2 / LAM * np.sum(d * orbit.velocity(t), axis=1) / np.linalg.norm(d, axis=1)


# ----------------------------------------------------------------------------- the AOI
@dataclass
class RadarWindow:
    """A rectangle of the radar image, and the AOI it was made for."""
    t0: float                     # azimuth time [s]
    t1: float
    r0: float                     # slant range [m]
    r1: float
    name: str = "AOI"
    ring: list = field(default_factory=list)           # the AOI on the map: (lon, lat)
    outline_t: np.ndarray = field(default_factory=lambda: np.zeros(0))     # the AOI in the image
    outline_r: np.ndarray = field(default_factory=lambda: np.zeros(0))
    corners: list = field(default_factory=list)        # a few vertices: (lon, lat, height, t, R)
    buffer: float = 0.05
    height: float = 0.0           # mean height of the terrain [m]
    covered: float = 1.0          # part of the wanted rectangle that this product contains

    def meta(self) -> dict:
        """What is kept in the SLC file. Times and ranges, not pixels: still right after a crop."""
        return {"name": self.name, "ring": [list(p) for p in self.ring], "buffer": self.buffer,
                "mean_height_m": self.height, "covered": self.covered,
                "outline_time_s": self.outline_t.tolist(), "outline_range_m": self.outline_r.tolist(),
                "corners": [list(c) for c in self.corners]}


def _densify(ring, step: int = 12):
    p = np.asarray(ring, float)
    w = np.arange(step) / step
    return np.vstack([p[:-1, None] * (1 - w[None, :, None]) + p[1:, None] * w[None, :, None]]).reshape(-1, 2)


def _main_vertices(ring) -> list:
    """The vertices to number in the figures: all of them for a box, 4 for a circle."""
    p = [tuple(v) for v in (ring[:-1] if ring[0] == ring[-1] else ring)]
    if len(p) > 6:
        p = [max(p, key=lambda v: v[1]), max(p, key=lambda v: v[0]), min(p, key=lambda v: v[1]), min(p, key=lambda v: v[0])]
    return p


def aoi_window(aoi, orbit: Orbit, terrain=None, buffer: float = 0.05) -> RadarWindow:
    """SAR-code an AOI (catalog.aoi.AOI). `terrain`: heights, see catalog/terrain.py (default: 0 m)."""
    from matplotlib.path import Path as Outline

    from .catalog.aoi import AOI
    from .catalog.terrain import Terrain
    if not 0 <= buffer <= 1:
        raise ValueError(f"the buffer is a fraction between 0 and 1, not {buffer}")
    terrain = terrain or Terrain.constant(0)
    if aoi.is_point:
        lon, lat = aoi.ring[0]
        aoi = AOI.from_point(lat, lon, POINT_RADIUS_KM, aoi.name)
    edge = _densify(aoi.ring)
    # The inside too: a summit in the middle can come closer to the radar than all the edges.
    w, s, e, n = aoi.bounds
    lon, lat = (g.ravel() for g in np.meshgrid(np.linspace(w, e, 60), np.linspace(s, n, 60)))
    inside = Outline(aoi.ring).contains_points(np.column_stack([lon, lat]))
    lon, lat = np.concatenate([edge[:, 0], lon[inside]]), np.concatenate([edge[:, 1], lat[inside]])
    h = terrain.at(lon, lat)
    t, r, right = ground_to_radar(orbit, lon, lat, h)
    if np.isnan(t).all():
        raise ValueError(f"{aoi.name!r} is not in this acquisition: the satellite did not pass beside it "
                         "during these echoes")
    if not right.any():
        raise ValueError(f"{aoi.name!r} is on the left of the satellite track: Sentinel-1 looks to the right")
    ok = right & ~np.isnan(t)
    if not ok.all():
        log.warning("  a part of the area is far outside the acquisition: ignored")
    v = np.array(_main_vertices(aoi.ring))
    hv = terrain.at(v[:, 0], v[:, 1])
    tv, rv, _ = ground_to_radar(orbit, v[:, 0], v[:, 1], hv)
    t0, t1, r0, r1 = t[ok].min(), t[ok].max(), r[ok].min(), r[ok].max()
    dt, dr = buffer * (t1 - t0), buffer * (r1 - r0)
    k = len(edge)
    return RadarWindow(float(t0 - dt), float(t1 + dt), float(r0 - dr), float(r1 + dr), aoi.name, list(aoi.ring),
                       np.append(t[:k], t[0]), np.append(r[:k], r[0]),
                       [tuple(map(float, c)) for c in zip(v[:, 0], v[:, 1], hv, tv, rv)], buffer, float(np.mean(h)))


# ----------------------------------------------------------------------------- the product
@dataclass
class Box:
    """What a piece of the acquisition (the strip, a burst, a vignette) can show."""
    name: str                     # "SM", "IW2"...
    number: int
    t0: float
    t1: float
    r0: float
    r1: float

    def overlap(self, w: RadarWindow) -> float:
        dt = min(self.t1, w.t1) - max(self.t0, w.t0)
        dr = min(self.r1, w.r1) - max(self.r0, w.r0)
        return dt * dr if dt > 0 and dr > 0 else 0.0


def half_aperture_s(r: float, antenna_length: float = 12.3, v_ground: float = 6800.0) -> float:
    """Half the time a target stays in the beam."""
    return LAM * r / antenna_length / v_ground / 2


def acquisition_boxes(l0) -> list[Box]:
    """Zero-Doppler times and slant ranges that can be focused, piece by piece."""
    h, mode = l0.headers, MODES[l0.mode]
    pieces = [("SM", 0, l0.echo_index())] if mode.key == "SM" else [(b.swath, b.number, b.packets) for b in l0.bursts()]
    out = []
    for name, number, idx in pieces:
        t, first = h["time_s"][idx], h["first_sample_time_s"][idx]
        r0 = C_LIGHT / 2 * float(first.min())
        # an echo must be received entirely: the last pulse length is lost
        r1 = C_LIGHT / 2 * float((first + 2 * h["nq"][idx] / h["fs_hz"][idx] - h["txpl_s"][idx]).max())
        if mode.technique == "tops":                       # the beam rotates: a burst sees about one cycle
            half = mode.cycle_s / 2 + 0.15
            mid = (t[0] + t[-1]) / 2
            t0, t1 = mid - half, mid + half
            r1 -= TOPS_MIGRATION_M
        else:
            half = half_aperture_s((r0 + r1) / 2)
            t0, t1 = t[0] + half, t[-1] - half
        if t1 > t0 and r1 > r0:
            out.append(Box(name, number, float(t0), float(t1), r0, r1))
    return out


def clip_to_product(w: RadarWindow, boxes: list[Box]) -> RadarWindow:
    """The part of the window that the product contains, or a clear error if there is none."""
    if not boxes:
        raise ValueError("no complete echo block in this product")
    touched = [b for b in boxes if b.overlap(w) > 0]
    if not touched:
        km = []
        t0, t1 = min(b.t0 for b in boxes), max(b.t1 for b in boxes)
        r0, r1 = min(b.r0 for b in boxes), max(b.r1 for b in boxes)
        for gap, unit, text in ((t0 - w.t1, 6.8, "before the first image line"), (w.t0 - t1, 6.8, "after the last image line"),
                                (r0 - w.r1, 1e-3, "nearer than the swath"), (w.r0 - r1, 1e-3, "beyond the swath")):
            if gap > 0:
                km.append(f"{gap * unit:.0f} km {text}")
        raise ValueError(f"{w.name!r} is not in this acquisition: " + (", ".join(km) or "it falls between two images"))
    c = replace(w, t0=max(w.t0, min(b.t0 for b in touched)), t1=min(w.t1, max(b.t1 for b in touched)),
                r0=max(w.r0, min(b.r0 for b in touched)), r1=min(w.r1, max(b.r1 for b in touched)))
    c.covered = (c.t1 - c.t0) * (c.r1 - c.r0) / ((w.t1 - w.t0) * (w.r1 - w.r0))
    return c


def check_with_manifest(orbit: Orbit, boxes: list[Box], footprint) -> float | None:
    """Distance [km] between the middle of the acquisition computed from the orbit and from the
    footprint in manifest.safe: two independent sources. More than a few tens of km = do not
    trust the position of the AOI."""
    if not footprint or not boxes:
        return None
    t = (min(b.t0 for b in boxes) + max(b.t1 for b in boxes)) / 2
    ends = [locate_target(orbit.position(t)[0], orbit.velocity(t)[0], r)
            for r in (min(b.r0 for b in boxes), max(b.r1 for b in boxes))]
    ring = np.array(footprint[:-1] if footprint[0] == footprint[-1] else footprint, float)
    corners = geodetic_to_ecef(ring[:, 0], ring[:, 1])
    return float(np.linalg.norm(np.mean(ends, axis=0) - corners.mean(axis=0)) / 1e3)


# ----------------------------------------------------------------------------- the image -> the map
def radar_to_ground(orbit: Orbit, t: float, r: float, height: float = 0.0) -> tuple[float, float]:
    """(azimuth time, slant range) -> (lon, lat), for terrain at `height`."""
    p = locate_target(orbit.position(t)[0], orbit.velocity(t)[0], r, height=height)
    lat, lon, _ = ecef_to_geodetic(p[None])
    return float(lon[0]), float(lat[0])


def geolocation_grid(orbit: Orbit, meta: dict, shape, height: float = 0.0, n: int = 9) -> dict:
    """Longitude and latitude of n x n points of an image (like ESA's annotations)."""
    t = meta["azimuth_time_s"] + np.linspace(0, shape[0] - 1, n) / meta["prf_hz"]
    r = meta["r_first_m"] + np.linspace(0, shape[1] - 1, n) * meta["range_pixel_m"]
    pts = np.array([[radar_to_ground(orbit, a, b, height) for b in r] for a in t])
    return {"time_s": t.tolist(), "range_m": r.tolist(), "height_m": height,
            "lon": pts[..., 0].tolist(), "lat": pts[..., 1].tolist()}
