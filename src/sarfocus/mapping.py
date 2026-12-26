"""Putting the image on the map (geocoding, or "terrain correction").

The SLC is in radar geometry: lines = time, columns = distance. On a map it looks rotated,
mirrored, and the mountains lean towards the satellite. To fix it, we don't push the pixels of
the image onto the map (that leaves holes): we start from the map, and for each of its pixels
we ask *where is this place in the radar image?*

    1. the map pixel (x, y)                     -> longitude, latitude
    2. the terrain                              -> height above the sea, + geoid = above the ellipsoid
    3. (lon, lat, height), a point in space     -> zero Doppler: time t, distance R   (geocode.py)
    4. (t, R)                                   -> line, column of the SLC            (RadarGrid)
    5. read the image there                     (averaged first: one map pixel = several samples)

        geo = geocode_slc(slc, terrain)
        geo.power            # on the map grid, north up, NaN outside of the image
        geo.project(x)       # any other image in the geometry of this SLC, e.g. an interferogram

The map grid is the one of web maps (Web Mercator, cut in 256-pixel tiles), always the same for a
given zoom. So two dates fall on exactly the same pixels: they can be compared directly.

About the phase: it is not put on the map here. The phase of a single image is random from one
pixel to the next (speckle), averaging it means nothing. An interferogram must be computed first,
in radar geometry with every pixel, and *then* projected with the same line / column table.

Two pixel sizes. The whole map is kept in memory (figures, GeoTIFF, interferograms), so its pixels are
at least as big as those of the image, sometimes twice more. To zoom in without losing anything, the
same reading is done again on a finer grid, one small tile at a time (`detail_zoom`, `read_detail`).

What the position depends on: orbit (metres), terrain (its height error / tan(incidence)),
and the air, which slows the wave down by ~2.5 m: not corrected.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .catalog.geoid import geoid_height
from .catalog.terrain import Terrain, _mercator, download_terrain
from .geocode import ground_to_radar, radar_to_ground, tx_delay
from .level0.constants import C_LIGHT
from .stripmap.orbit import Orbit, decode_pvt, ecef_to_geodetic

log = logging.getLogger("sarfocus")
TILE = 256
EARTH_M = 2 * math.pi * 6378137.0          # width of the Web Mercator world [m]
MAX_MAP_PIXELS = 70e6                      # ~1.5 GB of memory; beyond, the next coarser zoom is used
MAX_DETAIL_PIXELS = 1e9                    # for the finer tiles, made piece by piece: a matter of time and disk
LAYOVER, SHADOW = 1, 2


# ----------------------------------------------------------------------------- step 4: the radar image
@dataclass
class RadarGrid:
    """Which (time, distance) is each pixel of an SLC?"""
    orbit: Orbit
    t0: float                     # packet time of line 0 [s]
    prf: float                    # lines per second
    r0: float                     # slant range of column 0 [m]
    dr: float
    shape: tuple[int, int]
    tx_delay: float               # see geocode.tx_delay

    @classmethod
    def from_slc(cls, slc, safe=None) -> "RadarGrid":
        """`safe`: the Level-0 product, only needed for the SLCs focused before the orbit was
        saved with them."""
        m = slc.meta
        if "azimuth_time_s" not in m:
            raise ValueError("this SLC was made by an old version: run `sarfocus focus` again")
        if m.get("looks", [1, 1]) != [1, 1]:
            raise ValueError("this image was averaged: use the full resolution SLC")
        if "orbit" in m and "tx_delay_s" in m:
            pvt, delay = {k: np.array(v) for k, v in m["orbit"].items()}, m["tx_delay_s"]
        elif safe is not None:
            from .level0 import Level0Product
            l0 = Level0Product(safe).open(m["polarisation"])
            echoes = l0.echo_index() if m.get("mode", "SM") == "SM" else \
                next(b.packets for b in l0.bursts() if b.swath == m["swath"])
            pvt, delay = decode_pvt(l0.headers), tx_delay(l0.headers, echoes)
        else:
            raise ValueError("this SLC does not contain its orbit: the Level-0 product is needed too")
        return cls(Orbit.from_pvt(pvt), m["azimuth_time_s"], m["prf_hz"], m["r_first_m"], m["range_pixel_m"],
                   tuple(slc.shape), delay)

    def same_as(self, other: "RadarGrid") -> bool:
        """The same lines and columns? (the other polarisation of the same product)"""
        return self.shape == other.shape and np.allclose([self.t0, self.prf, self.r0, self.dr],
                                                         [other.t0, other.prf, other.r0, other.dr], rtol=0, atol=1e-6)

    def _late(self, r):
        """Packet time minus the moment the image shows [s].

        The pulse leaves `tx_delay` before the packet time and comes back 2R/c after it left. The
        distance measured is that of the middle of the trip: tx + R/c. The satellite flies ~20 m
        between this moment and the packet time."""
        return self.tx_delay - np.asarray(r) / C_LIGHT

    def pixel(self, t, r):
        """(zero-Doppler time, slant range) -> (line, column), with decimals."""
        return (t + self._late(r) - self.t0) * self.prf, (r - self.r0) / self.dr

    def time_range(self, row, col):
        """The other way round."""
        r = self.r0 + np.asarray(col) * self.dr
        return self.t0 + np.asarray(row) / self.prf - self._late(r), r

    def outline(self, height: float, n: int = 9) -> np.ndarray:
        """The edge of the image on the map, for a ground at `height` (above the ellipsoid)."""
        a, b, (ny, nx) = np.linspace(0, 1, n), np.linspace(1, 0, n), self.shape
        row = np.concatenate([np.zeros(n), a, np.ones(n), b]) * (ny - 1)
        col = np.concatenate([a, np.ones(n), b, np.zeros(n)]) * (nx - 1)
        return np.array([radar_to_ground(self.orbit, t, r, height) for t, r in zip(*self.time_range(row, col))])

    def look(self, lon: float, lat: float, height: float) -> tuple[float, float, float]:
        """Seen from the ground: the incidence angle [rad], and the horizontal direction in which
        the wave travels (east, north)."""
        from .geocode import geodetic_to_ecef
        t, _, _ = ground_to_radar(self.orbit, lon, lat, height, max_outside_s=1e4)
        p = geodetic_to_ecef(lon, lat, height)[0]
        d = p - self.orbit.position(t)[0]
        d /= np.linalg.norm(d)
        lo, la = np.radians(lon), np.radians(lat)
        east = np.array([-np.sin(lo), np.cos(lo), 0])
        north = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
        e, n = d @ east, d @ north
        h = np.hypot(e, n)
        return float(np.arcsin(min(1.0, h))), float(e / h), float(n / h)


# ----------------------------------------------------------------------------- step 1: the map
@dataclass
class MapGrid:
    """A rectangle of the web map, made of whole tiles."""
    zoom: int
    tx: int                       # first tile
    ty: int
    ntx: int                      # number of tiles
    nty: int

    @classmethod
    def around(cls, bounds, zoom: int) -> "MapGrid":
        w, s, e, n = bounds
        x0, y0 = (int(v // TILE) for v in _mercator(w, n, zoom))
        x1, y1 = (int(v // TILE) for v in _mercator(e, s, zoom))
        return cls(zoom, x0, y0, x1 - x0 + 1, y1 - y0 + 1)

    @property
    def shape(self) -> tuple[int, int]:
        return self.nty * TILE, self.ntx * TILE

    @property
    def mercator_step(self) -> float:
        """Size of a pixel in map units (EPSG:3857)."""
        return EARTH_M / (TILE * 2**self.zoom)

    def lonlat(self, rows, cols):
        """Longitude and latitude of pixel centres."""
        n = TILE * 2**self.zoom
        x, y = np.asarray(cols) + self.tx * TILE + 0.5, np.asarray(rows) + self.ty * TILE + 0.5
        return x / n * 360 - 180, np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * y / n))))

    def pixel(self, lon, lat):
        """Longitude, latitude -> (row, column), with decimals."""
        x, y = _mercator(np.asarray(lon, float), np.asarray(lat, float), self.zoom)
        return y - self.ty * TILE - 0.5, x - self.tx * TILE - 0.5

    def ground_step(self, lat: float) -> float:
        """Size of a pixel on the ground [m]: the web map stretches everything by 1 / cos(latitude)."""
        return self.mercator_step * math.cos(math.radians(lat))

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        w, n = self.lonlat(-0.5, -0.5)[0], self.lonlat(-0.5, -0.5)[1]
        e, s = self.lonlat(self.shape[0] - 0.5, self.shape[1] - 0.5)
        return float(w), float(s), float(e), float(n)


def ground_pixel(slc) -> tuple[float, float]:
    """Size of an SLC sample on the ground [m]: along the flight, across."""
    inc = np.radians(np.mean(slc.meta.get("incidence_deg", [35.0])))
    return slc.meta["azimuth_pixel_m"], slc.meta["range_pixel_m"] / np.sin(inc)


def choose_grid(slc, bounds, zoom: int | None = None, max_pixels: float = MAX_MAP_PIXELS) -> MapGrid:
    """The finest zoom whose pixels are not smaller than those of the SLC, and that fits in memory."""
    if zoom is not None:
        if not 1 <= zoom <= 17:
            raise ValueError(f"the zoom of the map is between 1 and 17, not {zoom}")
        g = MapGrid.around(bounds, zoom)
        if g.shape[0] * g.shape[1] > 8 * max_pixels:
            raise ValueError(f"zoom {zoom} would need {g.shape[0]} x {g.shape[1]} pixels: choose a smaller one")
        return g
    lat = (bounds[1] + bounds[3]) / 2
    for z in range(17, 0, -1):
        g = MapGrid.around(bounds, z)
        if g.ground_step(lat) >= 0.95 * max(ground_pixel(slc)) and g.shape[0] * g.shape[1] <= max_pixels:
            return g
    return g


def detail_zoom(g: "Geocoded", slc, max_pixels: float = MAX_DETAIL_PIXELS) -> int:
    """The zoom that loses nothing: the first one whose pixels are not bigger than the *smallest* side of an
    SLC sample. In Stripmap both sides are ~4 m; in IW a sample is ~4 m x 14 m, and the 4 m must survive.
    One zoom more = 4 times more pixels, so a very large image stops before."""
    lat = (g.grid.bounds[1] + g.grid.bounds[3]) / 2
    n, zoom, step = np.count_nonzero(g.inside), g.grid.zoom, g.grid.ground_step(lat)
    while step > 1.05 * min(ground_pixel(slc)) and 4 * n <= max_pixels:
        n, zoom, step = 4 * n, zoom + 1, step / 2
    return zoom


# ----------------------------------------------------------------------------- the terrain
def map_bounds(radar: RadarGrid, terrain: Terrain | None = None) -> tuple[float, float, float, float]:
    """The part of the map that the image can cover. A mountain is drawn too close to the
    radar: the higher the ground, the further away from the radar its true place."""
    def box(heights):
        p = np.vstack([radar.outline(h) for h in heights])
        return (*p.min(axis=0), *p.max(axis=0))
    w, s, e, n = box([0])
    sea = float(geoid_height((w + e) / 2, (s + n) / 2))
    top = 0.0
    try:
        t = terrain or download_terrain((w - 0.1, s - 0.1, e + 0.1, n + 0.1), max_zoom=9)
        top = float(t.height.max())
    except (OSError, ValueError, SyntaxError):
        pass                                                   # terrain_for_map will say it
    return box([sea, sea + top])


def terrain_for_map(bounds, height: float | None = None) -> Terrain:
    """The heights of the whole image, at ~20 to 40 m (up to 150 small tiles)."""
    if height is not None:
        return Terrain.constant(height)
    try:
        return download_terrain(bounds, max_tiles=150)
    except (OSError, ValueError, SyntaxError) as e:
        log.warning(f"  terrain heights not available ({e}): the image is put on the map as if everything was at "
                    "sea level. Mountains will be misplaced, by more than their height")
        return Terrain.constant(0)


# ----------------------------------------------------------------------------- steps 2 to 5
@dataclass
class Geocoded:
    """An SLC on the map, and the table used to put it there."""
    grid: MapGrid
    radar: RadarGrid
    height: np.ndarray            # above the sea [m]
    row: np.ndarray               # where each map pixel is in the SLC (NaN: not in the image)
    col: np.ndarray
    mask: np.ndarray              # LAYOVER, SHADOW or 0
    incidence_deg: float          # in the middle
    away: tuple[float, float]     # direction of the wave on the map (east, north)
    looks: tuple[int, int] = (1, 1)
    power: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    @property
    def inside(self) -> np.ndarray:
        return np.isfinite(self.row)

    def project(self, image, looks: tuple[int, int] | None = None) -> np.ndarray:
        """Step 5: read `image` (same lines and columns as the SLC) at each map pixel. Real or
        complex; averaged over `looks` (lines, columns) first."""
        if tuple(image.shape) != self.radar.shape:
            raise ValueError(f"an image of {self.radar.shape} pixels is expected, not {tuple(image.shape)}")
        la, lr = looks or self.looks
        return self.read(_average(image, la, lr), la, lr)

    def read(self, small, la: int, lr: int) -> np.ndarray:
        """The same, for an image already averaged over la x lr samples."""
        from scipy.ndimage import map_coordinates
        parts = [small.real, small.imag] if np.iscomplexobj(small) else [small]
        out = np.empty((len(parts), *self.row.shape), np.float32)

        def strip(k):
            s = slice(k, k + TILE)
            at = [(np.nan_to_num(self.row[s]) - (la - 1) / 2) / la, (np.nan_to_num(self.col[s]) - (lr - 1) / 2) / lr]
            for o, p in zip(out, parts):
                o[s] = map_coordinates(p, at, order=1, mode="nearest", output=np.float32)
        with ThreadPoolExecutor() as pool:
            list(pool.map(strip, range(0, self.row.shape[0], TILE)))
        res = out[0] if len(parts) == 1 else out[0] + 1j * out[1]
        res[~self.inside] = np.nan
        return res


def _average(x, la: int, lr: int):
    if la == lr == 1:
        return x
    n0, n1 = max(1, x.shape[0] // la), max(1, x.shape[1] // lr)
    return x[:n0 * la, :n1 * lr].reshape(n0, la, n1, lr).mean(axis=(1, 3))


def _mean_power(slc, la: int, lr: int) -> np.ndarray:
    """|SLC|^2 averaged, by blocks of lines to keep the memory low."""
    step = la * max(1, 1024 // la)
    n = slc.shape[0] // la * la
    return np.vstack([_average(np.abs(slc.data[a:min(n, a + step)]) ** 2, la, lr) for a in range(0, n, step)])


def build_table(radar: RadarGrid, grid: MapGrid, terrain: Terrain) -> Geocoded:
    """Steps 1 to 4 for every pixel of the map, tile by tile."""
    ny, nx = grid.shape
    height, row, col = (np.empty((ny, nx), np.float32) for _ in range(3))
    mask = np.zeros((ny, nx), np.uint8)

    def one_tile(ij):
        i, j = ij
        s = np.s_[i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE]
        # one more pixel on each side, for the slopes
        y, x = np.mgrid[i * TILE - 1:(i + 1) * TILE + 1, j * TILE - 1:(j + 1) * TILE + 1]
        lon, lat = grid.lonlat(y, x)                                                    # step 1
        h = terrain.smooth_at(lon, lat)                                                 # step 2
        inner = np.s_[1:-1, 1:-1]
        ell = (h + geoid_height(lon, lat))[inner]
        lo, la = lon[inner], lat[inner]
        t, r, right = ground_to_radar(radar.orbit, lo.ravel(), la.ravel(), ell.ravel())  # step 3
        a, b = radar.pixel(t, r)                                                        # step 4
        out = ~(right & (a > -0.5) & (a < radar.shape[0] - 0.5) & (b > -0.5) & (b < radar.shape[1] - 0.5))
        a[out] = b[out] = np.nan
        height[s], row[s], col[s] = h[inner], a.reshape(TILE, TILE), b.reshape(TILE, TILE)
        # does the ground rise faster than the wave front, or fall behind the mountain?
        mid = TILE // 2
        inc, e, n = radar.look(lo[mid, mid], la[mid, mid], ell[mid, mid])
        step = grid.ground_step(la[mid, mid])
        south, east = np.gradient(h, step)
        rise = (east * e - south * n)[inner]                  # slope along the wave
        mask[s] = np.where(rise > np.tan(inc), LAYOVER, np.where(rise < -1 / np.tan(inc), SHADOW, 0))

    with ThreadPoolExecutor() as pool:
        list(pool.map(one_tile, [(i, j) for i in range(grid.nty) for j in range(grid.ntx)]))
    mask[np.isnan(row)] = 0
    lon, lat = grid.lonlat(ny / 2, nx / 2)
    inc, e, n = radar.look(float(lon), float(lat), 0.0)
    return Geocoded(grid, radar, height, row, col, mask, float(np.degrees(inc)), (e, n))


def _finer(x: np.ndarray, rows: slice, cols: slice, f: int) -> np.ndarray:
    """Pixels rows x cols of `x`, cut in f x f by linear interpolation. NaN stays NaN."""
    def weights(s, n):
        # centre of the small pixel k, in big pixels: (k + 1/2) / f - 1/2
        at = np.clip((np.arange(s.start * f, s.stop * f) + 0.5) / f - 0.5, 0, n - 1)
        k = np.minimum(at.astype(int), max(0, n - 2))
        return k, np.minimum(k + 1, n - 1), (at - k).astype(np.float32)
    i0, i1, u = weights(rows, x.shape[0])
    j0, j1, v = weights(cols, x.shape[1])
    a, b = j0[0], j1[-1] + 1
    y = x[i0, a:b] * (1 - u[:, None]) + x[i1, a:b] * u[:, None]
    return y[:, j0 - a] * (1 - v) + y[:, j1 - a] * v


def read_detail(g: Geocoded, slc, zoom: int, rows: slice, cols: slice) -> np.ndarray:
    """The power of `slc` in the pixels rows x cols of the map `g`, but drawn with the smaller pixels of `zoom`.

    The table of `g` is interpolated: between two of its pixels, a few metres apart, line and column
    vary smoothly (the terrain itself has a pixel every 20 to 40 m). Only the part of the SLC that is needed
    is read, so the memory stays small whatever the size of the image."""
    from scipy.ndimage import map_coordinates
    f = 2 ** (zoom - g.grid.zoom)
    row, col = _finer(g.row, rows, cols, f), _finer(g.col, rows, cols, f)
    out = np.full(row.shape, np.nan, np.float32)
    ok = np.isfinite(row)
    if not ok.any():
        return out
    lat = (g.grid.bounds[1] + g.grid.bounds[3]) / 2
    looks = [max(1, round(g.grid.ground_step(lat) / f / p)) for p in ground_pixel(slc)]
    cut, at = [], []
    for v, n, look in zip((row[ok], col[ok]), slc.shape, looks):
        first = max(0, int(v.min()) // look - 1) * look
        last = min(n, max(first + look, (int(v.max()) // look + 2) * look))
        cut.append(slice(first, last))
        at.append((v - first - (look - 1) / 2) / look)
    power = _average(np.abs(slc.data[tuple(cut)]) ** 2, *looks)
    out[ok] = map_coordinates(power, at, order=1, mode="nearest", output=np.float32)
    return out


def geocode_slc(slc, terrain: Terrain | None = None, zoom: int | None = None, safe=None, grid: MapGrid | None = None,
                like: Geocoded | None = None) -> Geocoded:
    """An SLC -> its amplitude on the map. `terrain` None: downloaded. `like`: the result for another
    polarisation of the same product, to reuse its table."""
    radar = RadarGrid.from_slc(slc, safe)
    if like is not None and like.radar.same_as(radar):
        g = Geocoded(like.grid, radar, like.height, like.row, like.col, like.mask, like.incidence_deg, like.away)
    else:
        if grid is None:
            bounds = map_bounds(radar, terrain)
            grid = choose_grid(slc, bounds, zoom)
        g = build_table(radar, grid, terrain or terrain_for_map(grid.bounds))
    lat = (g.grid.bounds[1] + g.grid.bounds[3]) / 2
    az, rg = ground_pixel(slc)
    step = g.grid.ground_step(lat)
    g.looks = max(1, round(step / az)), max(1, round(step / rg))
    g.power = g.read(_mean_power(slc, *g.looks), *g.looks)
    g.meta = dict(slc.meta)
    if not g.inside.any():
        raise ValueError("no pixel of the map falls in this image")
    return g



# ----------------------------------------------------------------------------- is it in the right place?
@dataclass
class ReliefCheck:
    """Shift between the image and what its terrain should look like, in metres."""
    east: float
    north: float
    contrast: float               # height of the correlation peak, in standard deviations of the rest
    expected: np.ndarray          # the brightness that the relief alone would give [dB]
    correlation: np.ndarray       # around zero shift
    step: float                   # its pixel [m]

    @property
    def reliable(self) -> bool:
        return self.contrast > 10


def check_with_relief(g: Geocoded, search_m: float = 600.0) -> ReliefCheck | None:
    """Slopes facing the radar are bright, the others are dark. This can be predicted from the terrain,
    without the image: if both agree best when shifted by d, the image is misplaced by d.

    Independent of the orbit check. Needs relief: None, or `reliable` False, on a plain."""
    from scipy.fft import irfft2, next_fast_len, rfft2
    from scipy.ndimage import gaussian_filter
    f = max(1, math.ceil(math.sqrt(g.height.size / 6e6)))      # a big map is averaged, to stay fast
    cut = np.s_[:g.height.shape[0] // f * f, :g.height.shape[1] // f * f]
    with np.errstate(invalid="ignore"):
        p, h = _average(g.power[cut], f, f), _average(g.height[cut], f, f)
    lat = (g.grid.bounds[1] + g.grid.bounds[3]) / 2
    step = g.grid.ground_step(lat) * f
    inc, (e, n) = math.radians(g.incidence_deg), g.away
    south, east = np.gradient(h, step)
    slope = np.arctan(east * e - south * n)
    expected = -10 * np.log10(np.clip(np.sin(inc - slope), 0.1, 1)) + 10 * np.log10(np.clip(np.cos(inc - slope), 0.03, 1))
    land = np.isfinite(p) & (p > 0) & (h > 0.5)                # the sea has no relief
    if land.sum() < 2000 or np.std(slope[land]) < np.radians(0.5):
        return None

    def details(x):
        """Keep what is between ~2 and ~25 pixels wide, on land only."""
        w = land.astype(np.float32)
        x = np.where(land, x, 0).astype(np.float32)
        blur = [gaussian_filter(x, s) / np.maximum(gaussian_filter(w, s), 1e-3) for s in (1.5, 20)]
        return np.where(land, np.clip(blur[0] - blur[1], -6, 6), 0)
    a, b = details(10 * np.log10(np.where(land, p, 1))), details(expected)
    m = max(4, int(search_m / step))
    size = [next_fast_len(k + 4 * m, real=True) for k in a.shape]
    c = irfft2(rfft2(a, size, workers=-1) * np.conj(rfft2(b, size, workers=-1)), size, workers=-1)
    c /= np.linalg.norm(a) * np.linalg.norm(b)
    c = np.roll(c, (2 * m, 2 * m), (0, 1))[:4 * m + 1, :4 * m + 1]
    near = c[m:3 * m + 1, m:3 * m + 1]
    i, j = np.unravel_index(np.argmax(near), near.shape)
    y, x = np.ogrid[:c.shape[0], :c.shape[1]]
    rest = c[np.hypot(y - i - m, x - j - m) > m / 2]

    def top(v, k):                                             # parabola through 3 points
        if not 0 < k < v.size - 1:
            return float(k)
        d = v[k - 1] - 2 * v[k] + v[k + 1]
        return k + (0.5 * (v[k - 1] - v[k + 1]) / d if d else 0.0)
    return ReliefCheck((top(near[i], j) - m) * step, -(top(near[:, j], i) - m) * step,
                       float((near[i, j] - rest.mean()) / rest.std()), expected, near, step)
