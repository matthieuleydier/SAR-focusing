"""The interferogram: from two images to the shape of the ground, and how it moved.

The phase of one radar image looks like noise, and it is: in each pixel, hundreds of small reflectors add up at
random (speckle). But it hides something useful, the distance: phase = -4 pi R / lambda + random. If the satellite
comes back to the same place and the ground did not change, the *random part is the same*. Subtract the phases:

    s1 x conj(s2)      phase = 4 pi / lambda (R2 - R1)       the noise is gone, a difference of distances is left

One full turn (a "fringe") = lambda / 2 = 2.8 cm, measured from 700 km away. The steps, for each pixel of the first image:

    1. geometry      where is this pixel on the ground? we follow its arc of constant distance down until it
                     touches the terrain (`radar_heights`), then ask where the second satellite saw it (`PairGeometry`)
    2. coregister    the orbits are right to a few metres, we need ~1/10 pixel: measure the remaining shift on small
                     patches (`measure_shifts`), then resample the second image on the first one
       2b. bursts    in IW and EW the beam rotates, and ~1/1000 line is needed (why: strips.py). Two bursts saw
                     the ground around their seam, with Doppler centroids ~5000 Hz apart: comparing the two
                     interferograms there gives the last thousandths of a line (`align_bursts`)
    3. multiply      s1 x conj(s2), averaged over a few pixels                                        -> `raw()`
    4. flat earth    even a flat sea makes fringes, because the distance to both satellites changes
                     across the swath: computed from the orbits, removed                              -> `flattened()`
    5. relief        what is left draws the relief, one fringe every Ha metres (baseline.py). Computed
                     from the terrain model and removed too                                           -> `z`
    6. coherence     how alike are the two images? 1 = the phase is reliable, 0 = noise               -> `coherence`
    7. filter        smooth the fringes, more where they are clean (Goldstein)                        -> `filtered`

What is left at the end: movements of the ground, the atmosphere, errors of the terrain and of the orbits, noise. With one pair
they cannot be told apart for certain.

A detail of the implementation: steps 4 and 5 are done *before* averaging, otherwise steep slopes, where the phase turns
within the average, would look incoherent. `raw()` and `flattened()` put the fringes back afterwards.

The part of the atmosphere that follows the altitude is estimated afterwards, in atmosphere.py.

Simplified: no common-band filter (a few % of coherence at 150 m of baseline), and the
phase is not unwrapped: we see fringes, not metres. IW and EW: one sub-swath at a time.
"""

from __future__ import annotations

import json
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import fft as sfft
from scipy.ndimage import map_coordinates, uniform_filter

from ..catalog.geoid import geoid_height
from ..catalog.terrain import Terrain
from ..geocode import ground_to_radar
from ..mapping import RadarGrid, ground_pixel
from ..slc import _json_default
from ..stripmap.orbit import ecef_to_geodetic, locate_target
from ..validate.match import TAPS, correlation_peak, sinc_weights
from .baseline import Baseline, overlap, pair_baseline
from .strips import Strip, check_bursts, partner, strips_of

log = logging.getLogger("sarfocus")
TILE = 512
CELL_M = 15.0                      # size of an averaged pixel on the ground
WINDOW = 3                         # the coherence is measured over 3 x 3 averaged pixels


# ----------------------------------------------------------------------------- step 1: geometry
class PairGeometry:
    """For a pixel (row, col) of the first image and a ground at `height` (above the ellipsoid):

        lon, lat     where it is
        dr           R2 - R1 [m]: what the phase measures
        row2, col2   where the second image shows it
        geoid        height of the sea there

    All of them vary very smoothly. So they are computed exactly for 6 x 8 x 3 points only, and a polynomial goes
    through these points: right to a small fraction of a millimetre, and very fast."""
    NAMES = ("lon", "lat", "dr", "row2", "col2", "geoid")

    def __init__(self, ref: RadarGrid, sec: RadarGrid, h_min: float, h_max: float):
        self.ref, self.sec = ref, sec
        self.low = np.array([0.0, 0.0, h_min])
        self.high = np.array([ref.shape[0] - 1.0, ref.shape[1] - 1.0, max(h_max, h_min + 1.0)])
        nodes, inverse = [], []
        for n, a, b in zip((6, 8, 3), self.low, self.high):
            u = np.cos(np.pi * (np.arange(n) + 0.5) / n)                 # Chebyshev nodes
            nodes.append(a + (u + 1) / 2 * (b - a))
            inverse.append(np.linalg.inv(np.polynomial.chebyshev.chebvander(u, n - 1)))
        i, j, h = (g.ravel() for g in np.meshgrid(*nodes, indexing="ij"))
        t, r = ref.time_range(i, j)
        s, v = ref.orbit.position(t), ref.orbit.velocity(t)
        lat, lon, alt = ecef_to_geodetic(np.array([locate_target(*a) for a in zip(s, v, r, [True] * r.size, h)]))
        _, r1, _ = ground_to_radar(ref.orbit, lon, lat, alt)
        t2, r2, _ = ground_to_radar(sec.orbit, lon, lat, alt)
        if np.isnan(t2).any():
            raise ValueError("the second satellite did not pass beside this place: choose two images of the same relative orbit")
        row2, col2 = sec.pixel(t2, r2)
        self.coef = {}
        for name, x in zip(self.NAMES, (lon, lat, r2 - r1, row2, col2, geoid_height(lon, lat))):
            self.coef[name] = np.einsum("ai,bj,ck,ijk->abc", *inverse, np.asarray(x, float).reshape(6, 8, 3))

    def __call__(self, name: str, rows, cols, height) -> np.ndarray:
        """At every crossing of `rows` and `cols`. height: a number, or an array (rows, cols)."""
        c = self.coef[name]
        u, v, w = (2 * (np.asarray(x, float) - a) / (b - a) - 1 for x, a, b in zip((rows, cols, height), self.low, self.high))
        A = np.polynomial.chebyshev.chebvander(np.atleast_1d(u), c.shape[0] - 1)
        B = np.polynomial.chebyshev.chebvander(np.atleast_1d(v), c.shape[1] - 1).T
        return A @ c[:, :, 0] @ B + (A @ c[:, :, 1] @ B) * w + (A @ c[:, :, 2] @ B) * (2 * w**2 - 1)


def radar_heights(geo: PairGeometry, terrain: Terrain, rows, cols, step: float = 25.0) -> np.ndarray:
    """Height of the ground (above the ellipsoid) seen in each pixel.

    A pixel is a distance: all the points of an arc are at this distance. We go down along the arc, `step` metres at
    a time, until we are under the terrain, then refine. In a layover the arc crosses the terrain several times: the highest
    crossing is kept."""
    rows, cols = np.atleast_1d(rows), np.atleast_1d(cols)
    sea = geo("geoid", rows, cols, 0.0)

    def above(h, at=slice(None)):
        """How far the point of the arc at height h is above the terrain."""
        lon, lat = geo("lon", rows, cols, h), geo("lat", rows, cols, h)
        return h - terrain.smooth_at(lon, lat) - sea
    if terrain.height.size == 1:
        return sea + float(terrain.height[0, 0])
    lo, hi = geo.low[2], geo.high[2]
    levels = np.linspace(hi, lo, max(2, math.ceil((hi - lo) / step) + 1))
    a = np.full(sea.shape, hi)                                          # last height above the ground
    fa = above(hi)
    b, fb = np.full(sea.shape, lo), np.full(sea.shape, -1.0)
    found = np.zeros(sea.shape, bool)
    for h in levels[1:]:
        f = above(h)
        hit = ~found & (f <= 0)
        b[hit], fb[hit] = h, f[hit]
        found |= hit
        a[~found], fa[~found] = h, f[~found]
        if found.all():
            break
    for _ in range(4):                                                  # the crossing is between a and b
        m = a - fa * (a - b) / np.where(fa - fb == 0, 1, fa - fb)
        f = above(m)
        up = f > 0
        a, fa = np.where(up, m, a), np.where(up, f, fa)
        b, fb = np.where(up, b, m), np.where(up, fb, f)
    return np.where(np.abs(fa) < np.abs(fb), a, b)


# ----------------------------------------------------------------------------- step 2: coregistration
_FINE = 512
_KERNEL = sinc_weights(np.arange(_FINE + 1) / _FINE * (1 - 1e-9))[1]       # the sinc for 513 positions between two samples


def _split(x):
    base = np.floor(x).astype(np.int64)
    return base - TAPS // 2 + 1, _KERNEL[np.rint((x - base) * _FINE).astype(np.int64)]


def resample(data, p, q, carrier=None) -> np.ndarray:
    """`data` read at lines p and columns q (decimal, same shape as the result), 16-point sinc in both directions.
    Outside: 0. carrier(lines, columns): phase [rad] to remove before the interpolation and to put back after, see strips.py."""
    n, k = p.shape
    r0, r1 = int(np.floor(p.min())) - TAPS // 2, int(np.floor(p.max())) + TAPS // 2 + 2
    c0, c1 = int(np.floor(q.min())) - TAPS // 2, int(np.floor(q.max())) + TAPS // 2 + 2
    a, b, c, d = max(0, r0), min(data.shape[0], r1), max(0, c0), min(data.shape[1], c1)
    if b <= a or d <= c:
        return np.zeros((n, k), np.complex64)
    src = np.zeros((r1 - r0, c1 - c0), np.complex64)
    src[a - r0:b - r0, c - c0:d - c0] = data[a:b, c:d]
    if carrier is not None:
        src *= np.exp(-1j * carrier(np.arange(r0, r1)[:, None], np.arange(c0, c1)[None])).astype(np.complex64)
    # along the columns: every line of the second image, at the q of the line of the result nearest to it
    near = np.rint(np.interp(np.arange(r0, r1), p[:, k // 2], np.arange(n))).astype(int)
    base, w = _split(q[near])
    x = np.zeros((r1 - r0, k), np.complex64)
    for t in range(TAPS):
        x += np.take_along_axis(src, base - c0 + t, 1) * w[..., t]
    # along the lines
    base, w = _split(p)
    out = np.zeros((n, k), np.complex64)
    for t in range(TAPS):
        out += np.take_along_axis(x, base - r0 + t, 0) * w[..., t]
    if carrier is not None:
        out *= np.exp(1j * carrier(p, q)).astype(np.complex64)
    out[(p < 0) | (p > data.shape[0] - 1) | (q < 0) | (q > data.shape[1] - 1)] = 0
    return out


@dataclass
class Offsets:
    """What the coregistration measured: shift of each patch (pixels) on top of what the orbits predict."""
    row: np.ndarray
    col: np.ndarray
    d_row: np.ndarray
    d_col: np.ndarray
    coherence: np.ndarray
    used: np.ndarray
    fit_row: np.ndarray           # plane: a + b row + c col
    fit_col: np.ndarray
    seams: "Seams | None" = None

    def at(self, rows, cols):
        i, j = np.atleast_1d(rows)[:, None], np.atleast_1d(cols)[None]
        return tuple(f[0] + f[1] * i + f[2] * j for f in (self.fit_row, self.fit_col))


class Aligned:
    """The second image, read at the pixels of the first one: aligned(rows, cols, height)."""

    def __init__(self, ref, sec, geo: PairGeometry):
        self.geo, self.shape = geo, ref.shape
        self.mine, others = strips_of(ref), strips_of(sec)
        middle = [np.array([(ref.shape[1] - 1) / 2]), float(geo.low[2] + geo.high[2]) / 2]
        self.to_second = lambda row: float(geo("row2", np.array([row]), *middle)[0, 0])
        found = [partner(s, others, self.to_second) for s in self.mine]
        self.others: list[Strip | None] = [None if k is None else others[k] for k in found]
        self.fits = [np.zeros(3), np.zeros(3)]                               # the shift, see Offsets

    @property
    def rotates(self) -> bool:
        return self.mine[0].rotates

    def where(self, rows, cols, h):
        """Line and column of the second image."""
        d = Offsets(*[None] * 6, *self.fits).at(rows, cols)
        return self.geo("row2", rows, cols, h) + d[0], self.geo("col2", rows, cols, h) + d[1]

    def read(self, k: int, rows, cols, h):
        """As seen by the partner of burst k only, even beyond the seam."""
        s = self.others[k]
        if s is None:
            return np.zeros((len(rows), len(cols)), np.complex64)
        p, q = self.where(rows, cols, h)
        return resample(s.data, p - s.row0, q, lambda i, j: s.carrier(i + s.row0, j))

    def __call__(self, rows, cols, h):
        """Every line from the burst that shows it in the first image."""
        rows, h = np.asarray(rows), np.broadcast_to(h, (len(rows), len(cols)))
        out = np.zeros(h.shape, np.complex64)
        for k, s in enumerate(self.mine):
            on = (rows >= s.first) & (rows < s.last)
            if on.any():
                out[on] = self.read(k, rows[on], cols, h[on])
        return out


def _around(rows, cols, geo, terrain, step: int = 8):
    """Height of every pixel, computed for one line and one column in `step`."""
    i, j = np.arange(rows[0], rows[-1] + step, step), np.arange(cols[0], cols[-1] + step, step)
    at = np.meshgrid((rows - rows[0]) / step, (cols - cols[0]) / step, indexing="ij")
    return map_coordinates(radar_heights(geo, terrain, i, j), at, order=1, mode="nearest")


def measure_shifts(ref, second: Aligned, terrain, k_phase: float, patches: int = 12, size: int = 128) -> Offsets:
    """Step 2: slide small patches of the second image over the first, and keep the shift with the best *complex*
    correlation: it uses the speckle itself, so it is precise to ~1/50 pixel. The known fringes are removed before.
    The result is also put in `second`."""
    geo = second.geo
    ny, nx = ref.shape
    size = min(size, ny // 2, nx // 2)
    second.fits = fits = [np.zeros(3), np.zeros(3)]
    # the patches do not cross the seam of two bursts
    long = [(k, s) for k, s in enumerate(second.mine) if s.last - s.first >= size and second.others[k] is not None]
    each = max(4, -(-patches // max(1, len(long))))
    todo = [(k, i, j) for k, s in long for i in np.unique(np.linspace(s.first, s.last - size, each).astype(int))
            for j in np.unique(np.linspace(0, nx - size, patches).astype(int))]
    o = used = None
    # with a rotating beam, the running Doppler hides fractions of a line. It can only be removed once the images are aligned to
    # about one line, so there is one more pass
    for search, still in ((min(32, size // 4), False), (4, second.rotates), *([(4, True)] if second.rotates else [])):
        def patch(at, search=search, still=still):
            k, i, j = at
            rows, cols = np.arange(i, i + size), np.arange(j, j + size)
            h = _around(rows, cols, geo, terrain)
            y = second.read(k, rows, cols, h)
            if np.count_nonzero(y) < 0.7 * y.size:
                return None
            turn = k_phase * geo("dr", rows, cols, h)
            x = np.asarray(ref.data[i:i + size, j:j + size])
            if still:
                c = second.others[k].carrier(*second.where(rows, cols, h))
                x, turn = x * np.exp(-1j * c).astype(np.complex64), turn - c
            y = y * np.exp(1j * turn).astype(np.complex64)
            here = Offsets(*[None] * 6, *second.fits).at(rows, cols)
            di, dj, c = correlation_peak(x, y, search)
            return i + size / 2, j + size / 2, di + here[0][size // 2, size // 2], dj + here[1][size // 2, size // 2], c
        with ThreadPoolExecutor(4) as pool:
            got = [g for g in pool.map(patch, todo) if g]
        if not got:
            raise ValueError("the two images show (almost) no common ground: focus the same area in both")
        o = np.array(got).T
        used = o[4] > 0.15                                              # noise alone gives ~0.05
        if used.sum() < 6:
            log.warning(f"  only {used.sum()} patches of {len(got)} look alike in the two images: the shift can't be measured, the "
                        "orbits are used as they are. Expect few fringes (too much time between the images? water?)")
            second.fits = [np.zeros(3), np.zeros(3)]
            return Offsets(*o, used, *second.fits)
        # a plane if there are enough patches, otherwise one shift for all; far from the others = outlier.
        # Bursts: one shift along the track, because the tilt of a plane is never good to 1/1000 line; step 2b does better
        A = np.column_stack([np.ones(o.shape[1]), o[0], o[1]])
        spread = min(np.ptp(o[0][used]) / ny, np.ptp(o[1][used]) / nx)
        plane = 3 if used.sum() >= 20 and spread > 0.4 else 1
        for _ in range(4):
            fits = [np.zeros(3), np.zeros(3)]
            for f, v, n_par in zip(fits, (o[2], o[3]), (1 if second.rotates else plane, plane)):
                first = np.median(v[used])
                ok = used & (np.abs(v - first) < 2)
                f[0] = first
                if ok.sum() >= n_par:
                    f[:n_par] = np.linalg.lstsq(A[ok, :n_par] * o[4][ok, None], v[ok] * o[4][ok], rcond=None)[0]
            res = np.hypot(o[2] - A @ fits[0], o[3] - A @ fits[1])
            good = used & (res < 4 * np.median(res[used]) + 0.02)
            if good.sum() < 6 or (good == used).all():
                break
            used = good
        second.fits = fits
    return Offsets(*o, used, *fits)


# ----------------------------------------------------------------------------- step 2b: the seams of the bursts
@dataclass
class Seams:
    """Phase jump at each seam (rows) and range (columns), before and after the correction."""
    line: np.ndarray              # line of each seam
    col: np.ndarray               # centre of each block of columns
    before: np.ndarray            # [rad]
    after: np.ndarray
    weight: np.ndarray            # 0 = noise, 1 = perfect
    doppler_gap: float            # [Hz] between the two bursts
    prf: float
    shared: np.ndarray            # lines seen twice, per seam
    corrected: bool
    doppler: np.ndarray | None = None        # [Hz] Doppler centroid of each averaged line, in the middle of the image

    @property
    def lines_per_radian(self) -> float:
        """Error of alignment that makes a jump of 1 radian."""
        return self.prf / (2 * np.pi * abs(self.doppler_gap))


def seam_jumps(ref, second: Aligned, terrain, k_phase: float, blocks: int = 16, looks=(2, 8)):
    """For every seam, and every block of columns: sum of interferogram(next burst) x conj(interferogram(this burst)), over the
    ground that both saw. The movement, the relief, the atmosphere are the same in both: they cancel. Only the error of alignment
    is left, 2 pi (f_next - f_this) dt. Returns (seams, block centres, complex sums, weights, Doppler difference, lines shared)."""
    geo, (la, lr) = second.geo, looks
    nx = ref.shape[1]
    wide = max(lr, min(nx, max(64, nx // blocks)) // lr * lr)
    starts = np.arange(0, nx - wide + 1, wide)
    seams, sums, weights, gaps, shared = [], [], [], [], []
    for k in range(len(second.mine) - 1):
        this, following = second.mine[k], second.mine[k + 1]
        a, z = following.row0, this.end
        z = a + (z - a) // la * la
        if z - a < 8 or second.others[k] is None or second.others[k + 1] is None:
            continue

        def block(c, k=k, a=a, z=z):
            rows, cols = np.arange(a, z), np.arange(c, c + wide)
            h = _around(rows, cols, geo, terrain)
            turn = np.exp(-1j * k_phase * geo("dr", rows, cols, h)).astype(np.complex64)
            made = []
            for q in (k, k + 1):
                s = second.mine[q]
                x, y = s.data[a - s.row0:z - s.row0, c:c + wide], second.read(q, rows, cols, h)
                x = np.where(y == 0, 0, x)
                made.append([_sums(v, la, lr) for v in (x * np.conj(y) * turn, np.abs(x) ** 2, np.abs(y) ** 2)])
            (z1, p1, q1), (z2, p2, q2) = made
            both = z2 * np.conj(z1)
            size = np.sqrt((p1 * q1 * p2 * q2).astype(float))
            p, _ = second.where([(a + z) / 2], [c + wide / 2], float(h.mean()))
            f = [second.others[q].doppler(p[0, 0], c + wide / 2) for q in (k, k + 1)]
            # each cell counts the same: a bright point must not decide alone
            good = size > 0
            return (np.sum(both[good] / size[good]) / max(1, good.size), f[1] - f[0])
        with ThreadPoolExecutor(4) as pool:
            got = list(pool.map(block, starts))
        seams.append(following.first)
        sums.append([g[0] for g in got])
        gaps.append([g[1] for g in got])
        shared.append(z - a)
    sums = np.array(sums).reshape(len(seams), starts.size)
    weights = np.abs(sums)
    return np.array(seams), starts + wide / 2, sums, weights, np.array(gaps).reshape(sums.shape), np.array(shared)


def align_bursts(ref, second: Aligned, terrain, k_phase: float, say=log.info) -> Seams | None:
    """Step 2b, known as Enhanced Spectral Diversity: the jump at the seams -> the last thousandths of a line. The correction is
    a + b row + c col: b only with 3 seams or more. It is added to `second`."""
    if not second.rotates:
        return None
    line, col, sums, w, gap, shared = seam_jumps(ref, second, terrain, k_phase)
    if not line.size:
        log.warning("  no seam between two bursts in this area: the alignment along the track stays that of the patches (~1/100 line). A slow "
                    "variation of up to ~1 rad from top to bottom can be left")
        return None
    prf = second.mine[0].prf
    limit = 0.03                                                            # noise alone stays below, see the tests
    good = w > limit
    made = Seams(line, col, np.angle(sums), np.angle(sums), w, float(np.median(gap)), prf, shared, False)
    if good.sum() < 3 or abs(np.sum(sums[good])) < 0.3 * np.sum(w[good]):
        log.warning("  the bursts are too noisy around their seams to refine the alignment: expect phase jumps from one to the next")
        return made
    # first the average, so that the rest does not wrap
    mean = np.angle(np.sum(sums[good]))
    jump = mean + np.angle(sums * np.exp(-1j * mean))
    shift = jump / (2 * np.pi * gap) * prf                                  # [lines]
    y, x = np.meshgrid(line, col, indexing="ij")
    use = [0] + ([1] if line.size >= 3 else []) + ([2] if np.ptp(x[good]) > 0.4 * ref.shape[1] and good.sum() >= 6 else [])
    A = np.stack([np.ones(x.shape), y, x], -1)[..., use]
    add = np.zeros(3)
    ok = good
    for _ in range(3):
        add[use] = np.linalg.lstsq(A[ok] * w[ok][:, None], shift[ok] * w[ok], rcond=None)[0]
        res = np.abs(shift - A @ add[use])
        ok = good & (res < 4 * np.median(res[ok]) + 1e-4)
        if ok.sum() < len(use) + 2:
            break
    second.fits = [second.fits[0] + add, second.fits[1]]
    sums2 = seam_jumps(ref, second, terrain, k_phase)[2]
    made.after, made.corrected = np.angle(sums2), True
    left = np.angle(np.sum(sums2[good]))
    middle = float(add @ [1, ref.shape[0] / 2, ref.shape[1] / 2])
    say(f"seams of the bursts: {line.size}, with {shared.min()} to {shared.max()} lines seen twice. The phase jumped by {mean:+.2f} rad = "
        f"{1000 * middle:+.1f} thousandths of a line, corrected; {left:+.3f} rad left")
    if abs(middle) > 0.7 * prf / (2 * abs(made.doppler_gap)):
        log.warning("  this correction is close to its limit (half a turn): it may be wrong by one turn")
    return made


# ----------------------------------------------------------------------------- the result
@dataclass
class Interferogram:
    """Everything is on the averaged pixels of the first image: `looks` lines x columns each.

    z: the interferogram, flat earth and relief removed (complex: its modulus is not the coherence)."""
    z: np.ndarray
    flat: np.ndarray              # [rad] phase of a flat sea
    topo: np.ndarray              # [rad] phase of the terrain above it
    ramp: np.ndarray              # [rad] leftover plane, see `leftover_ramp`
    height: np.ndarray            # terrain above the ellipsoid, in radar geometry [m]
    coherence: np.ndarray
    power1: np.ndarray
    power2: np.ndarray
    filtered: np.ndarray
    looks: tuple[int, int]
    meta: dict = field(default_factory=dict)
    offsets: Offsets | None = None                        # not saved

    ARRAYS = ("z", "flat", "topo", "ramp", "height", "coherence", "power1", "power2", "filtered")

    @property
    def baseline(self) -> dict:
        return self.meta["baseline"]

    def flattened(self) -> np.ndarray:
        """Without the flat earth: the fringes of the relief (+ movement, atmosphere)."""
        return self.z * np.exp(1j * self.topo)

    def raw(self) -> np.ndarray:
        """As it comes out of s1 x conj(s2)."""
        return self.z * np.exp(1j * (self.topo + self.flat + self.ramp))

    def towards_satellite(self) -> np.ndarray:
        """What the filtered phase would mean if it were only movement [m], within +- lambda / 4:
        positive = the ground came closer."""
        return -np.angle(self.filtered) * self.meta["wavelength_m"] / (4 * np.pi)

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, looks=self.looks, meta=np.array(json.dumps(self.meta, default=_json_default)),
                 **{k: getattr(self, k) for k in self.ARRAYS})
        return path

    @classmethod
    def load(cls, path) -> "Interferogram":
        with np.load(path) as z:
            return cls(*(z[k] for k in cls.ARRAYS), tuple(int(v) for v in z["looks"]), json.loads(str(z["meta"])))


def choose_looks(slc, cell_m: float = CELL_M) -> tuple[int, int]:
    """How many lines and columns to average for ~square cells on the ground."""
    az, rg = ground_pixel(slc)
    return max(1, round(cell_m / az)), max(1, round(cell_m / rg))


def _sums(x, la, lr):
    return x.reshape(x.shape[0] // la, la, x.shape[1] // lr, lr).mean(axis=(1, 3))


def coherence_of(z, p1, p2, window: int = WINDOW) -> np.ndarray:
    """Step 6: |<s1 s2*>| / sqrt(<|s1|^2> <|s2|^2>), the averages < > over `window` x `window` cells.
    Too few pixels in < > give a coherence > 0 even for noise: about 1 / sqrt(number of independent pixels)."""
    box = lambda x: uniform_filter(x, window, mode="nearest")                                # noqa: E731
    top = np.hypot(box(z.real), box(z.imag))
    with np.errstate(invalid="ignore", divide="ignore"):
        g = top / np.sqrt(box(p1) * box(p2))
    return np.where((p1 > 0) & (p2 > 0), np.clip(np.nan_to_num(g), 0, 1), 0).astype(np.float32)


def leftover_ramp(z, coherence) -> tuple[float, float, float]:
    """An orbit wrong by a few metres leaves a few parallel fringes over the whole image. Which plane, in turns from
    top to bottom and from left to right, makes the image the flattest? = the peak of its Fourier transform.
    Returns (turns down, turns right, gain): gain = how much flatter than without it."""
    w = np.where(z != 0, z / np.maximum(np.abs(z), 1e-30), 0) * coherence**2
    f = [max(1, n // 256) for n in w.shape]
    w = w[:w.shape[0] // f[0] * f[0], :w.shape[1] // f[1] * f[1]]
    w = _sums(w, *f)
    n = 4 * 256
    S = np.abs(sfft.fft2(w, (n, n)))
    near = np.abs(np.rint(sfft.fftfreq(n, 1 / n))) <= n // 8
    S = np.where(near[:, None] & near[None], S, 0)
    i, j = np.unravel_index(np.argmax(S), S.shape)
    cyc = [((v + n // 2) % n - n // 2) / n * m for v, m in zip((i, j), w.shape)]
    return float(cyc[0]), float(cyc[1]), float(S[i, j] / max(S[0, 0], 1e-30))


def goldstein(z, coherence, alpha: float = 0.7, size: int = 32) -> np.ndarray:
    """Step 7. In a small window, clean fringes are one peak of the Fourier transform, and noise is spread everywhere.
    Multiplying the spectrum by its own (smoothed) modulus ^ alpha keeps the peak and lowers the rest."""
    unit = np.where(z != 0, z / np.maximum(np.abs(z), 1e-30), 0) * (0.05 + coherence)
    hop = size // 4
    pad = [(size, size + (-n) % hop) for n in z.shape]
    x = np.pad(unit, pad, mode="reflect" if min(z.shape) > size + hop else "constant").astype(np.complex64)
    win = np.outer(*[np.hanning(size + 2)[1:-1]] * 2).astype(np.float32)
    out = np.zeros_like(x)
    views = np.lib.stride_tricks.sliding_window_view(x, (size, size))[::hop, ::hop]
    for i, line in enumerate(views):                                     # one row of windows at a time
        S = sfft.fft2(line * win, workers=-1)
        A = uniform_filter(np.abs(S), (0, 3, 3), mode="wrap")
        y = sfft.ifft2(S * (A / np.maximum(A.max(axis=(1, 2), keepdims=True), 1e-30)) ** alpha, workers=-1) * win
        for j in range(y.shape[0]):
            out[i * hop:i * hop + size, j * hop:j * hop + size] += y[j]
    out = out[size:size + z.shape[0], size:size + z.shape[1]]
    return np.where(z != 0, out, 0).astype(np.complex64)


# ----------------------------------------------------------------------------- all the steps
def check_pair(ref, sec) -> tuple[RadarGrid, RadarGrid]:
    """Can these two images interfere? A clear message if not."""
    for s in (ref, sec):
        if s.meta.get("mode", "SM") == "WV":
            raise ValueError(f"{s.meta.get('product', 'this image')} is WV: interferograms are for SM, IW and EW")
        if s.meta.get("mode", "SM") != "SM":
            check_bursts(s.meta)
    a, b = ref.meta, sec.meta
    if a.get("polarisation") != b.get("polarisation"):
        raise ValueError(f"one image is {a.get('polarisation', '?').upper()}, the other {b.get('polarisation', '?').upper()}: choose the same")
    for key in ("mode", "swath"):
        x, y = (m.get(key) or ("SM" if key == "mode" else None) for m in (a, b))
        if x != y:
            raise ValueError(f"one image is {x}, the other {y}: they do not have the same angle or the same pixels, choose the same")
    for key, what in (("relative_orbit", "relative orbit"), ("orbit_direction", "orbit direction")):
        if a.get(key) and b.get(key) and a[key] != b[key]:
            raise ValueError(f"not the same {what} ({a[key]} and {b[key]}): the satellite must come back to the same place in the sky")
    return RadarGrid.from_slc(ref), RadarGrid.from_slc(sec)


def say_bursts(second: Aligned, say):
    """Did both passes start their bursts above the same ground? Otherwise they saw it from other angles, and only the common
    part of their Doppler bands can interfere."""
    if not second.rotates:
        return
    late = [(second.to_second(s.mid) - o.mid) / s.prf for s, o in zip(second.mine, second.others) if o is not None]
    if not late:
        raise ValueError("no burst of the second image saw the ground of the first: focus the same area in both")
    dt = float(np.median(late))
    say(f"bursts: {len(second.mine)} in the first image, {len(late)} with a partner in the second, {1000 * abs(dt):.1f} ms apart on the ground")
    if abs(dt) > 0.05:
        log.warning("  the bursts of the two passes are badly synchronised: expect a low coherence")


def aligner(ifg: Interferogram, grids, ref, sec):
    """A function (rows, cols) -> the second image at these pixels of the first one, at full resolution (for the figures)."""
    second = Aligned(ref, sec, PairGeometry(*grids, float(ifg.height.min()) - 5, float(ifg.height.max()) + 5))
    second.fits = [ifg.offsets.fit_row, ifg.offsets.fit_col]
    la, lr = ifg.looks

    def read(rows, cols):
        at = np.meshgrid((rows - (la - 1) / 2) / la, (cols - (lr - 1) / 2) / lr, indexing="ij")
        return second(rows, cols, map_coordinates(ifg.height, at, order=1, mode="nearest"))
    return read


def make_interferogram(ref, sec, terrain: Terrain, looks=None, keep_ramp: bool = False, grids=None, say=log.info) -> Interferogram:
    """All the steps, for two SLCs (slc.SLC) of the same place. `terrain`: see mapping.terrain_for_map."""
    r1, r2 = grids or check_pair(ref, sec)
    lam = ref.meta["wavelength_m"]
    k_phase = 4 * np.pi / lam
    la, lr = looks or choose_looks(ref)
    lon, lat = r1.outline(0.0, 2).T
    sea = geoid_height(lon, lat)
    h_mean = float(np.mean(sea) + np.mean(terrain.height))
    share = overlap(r1, r2, h_mean)
    if share < 0.05:
        raise ValueError(f"the two images have only {100 * share:.0f} % of ground in common: focus the same area in both")
    base: Baseline = pair_baseline(r1, r2, h_mean, lam, ref.meta.get("range_bandwidth_hz"))
    ha = base.height_of_ambiguity
    relief = f"one fringe every {ha:.0f} m of relief" if np.isfinite(ha) else "the relief makes no fringes"
    say(f"Bn = {base.bn:+.0f} m, Bt = {base.bt_days:+.1f} days: {relief}, or every "
        f"{100 * lam / 2:.1f} cm of movement towards the satellite. {100 * share:.0f} % of ground in common")
    if base.critical and abs(base.bn) > 0.5 * base.critical:
        log.warning(f"  this Bn is close to the critical baseline ({base.critical:.0f} m): little coherence can be expected")

    # ---- 1. geometry
    geo = PairGeometry(r1, r2, float(terrain.height.min() + sea.min()) - 20, float(terrain.height.max() + sea.max()) + 20)
    n, k = ref.shape[0] // la, ref.shape[1] // lr
    rows, cols = np.arange(n) * la + (la - 1) / 2, np.arange(k) * lr + (lr - 1) / 2
    height = np.empty((n, k))

    def some_lines(a):
        height[a:a + 64] = radar_heights(geo, terrain, rows[a:a + 64], cols)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(some_lines, range(0, n, 64)))
    say(f"terrain in radar geometry: {height.min():.0f} to {height.max():.0f} m above the ellipsoid")

    # ---- 2. coregistration
    second = Aligned(ref, sec, geo)
    say_bursts(second, say)
    off = measure_shifts(ref, second, terrain, k_phase)
    mid = off.at(ref.shape[0] / 2, ref.shape[1] / 2)
    say(f"coregistration: {off.used.sum()} of {off.used.size} patches used, the orbits were wrong by {float(mid[0][0, 0]):+.2f} line and "
        f"{float(mid[1][0, 0]):+.2f} column in the middle")
    off.seams = align_bursts(ref, second, terrain, k_phase, say)                                   # 2b
    off.fit_row, off.fit_col = second.fits
    if off.seams:
        shown = [(s, rows[(rows >= s.first) & (rows < s.last)]) for s in second.mine]
        off.seams.doppler = np.concatenate([s.doppler(i, ref.shape[1] / 2) for s, i in shown])

    # ---- 3 to 5. multiply, without the known fringes, and average
    z, p1, p2 = np.zeros((n, k), np.complex64), np.zeros((n, k), np.float32), np.zeros((n, k), np.float32)
    ta, tr = max(1, TILE // la) * la, max(1, TILE // lr) * lr

    def tile(at):
        a, b = at
        i, j = np.arange(a, min(a + ta, n * la)), np.arange(b, min(b + tr, k * lr))
        # the height of every pixel, from that of the averaged ones
        h = map_coordinates(height, np.meshgrid((i - (la - 1) / 2) / la, (j - (lr - 1) / 2) / lr, indexing="ij"), order=1, mode="nearest")
        y = second(i, j, h)
        x = np.asarray(ref.data[a:a + i.size, b:b + j.size])
        x = np.where(y == 0, 0, x)
        s = np.s_[a // la:(a + i.size) // la, b // lr:(b + j.size) // lr]
        z[s] = _sums(x * np.conj(y) * np.exp(-1j * k_phase * geo("dr", i, j, h)).astype(np.complex64), la, lr)
        p1[s], p2[s] = _sums(np.abs(x) ** 2, la, lr), _sums(np.abs(y) ** 2, la, lr)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(tile, [(a, b) for a in range(0, n * la, ta) for b in range(0, k * lr, tr)]))
    say(f"interferogram: {k} x {n} averaged pixels of {la} x {lr} samples")
    level = geo("geoid", rows, cols, 0.0)
    flat = k_phase * geo("dr", rows, cols, level)
    topo = k_phase * geo("dr", rows, cols, height) - flat

    # ---- 6. coherence, and what the orbits left
    coh = coherence_of(z, p1, p2)
    down, right, gain = leftover_ramp(z, coh)
    ramp = np.zeros((n, k))
    removed = not keep_ramp and max(abs(down), abs(right)) > 0.5 and gain > 1.3
    if removed:
        ramp = 2 * np.pi * (down * np.arange(n)[:, None] / n + right * np.arange(k)[None] / k)
        z = (z * np.exp(-1j * ramp)).astype(np.complex64)
        coh = coherence_of(z, p1, p2)
        say(f"leftover fringes: {down:+.1f} from top to bottom, {right:+.1f} from left to right, removed. Usually the orbits (a few metres "
            "wrong), but a very wide movement would look the same")
    filtered = goldstein(z, coh)                                                                   # step 7
    land = height - level > 1 if np.ptp(terrain.height) > 1 else np.ones((n, k), bool)
    mean = float(coh[land & (p1 > 0) & (p2 > 0)].mean()) if (land & (p1 > 0) & (p2 > 0)).any() else 0.0
    say(f"coherence: {mean:.2f} on average on land")
    keep = ("product", "start_time", "azimuth_time_s", "orbit_direction", "relative_orbit")
    meta = {"baseline": base.to_dict(), "wavelength_m": lam, "polarisation": ref.meta.get("polarisation"), "overlap": share,
            "coherence_land": mean, "ref": {q: ref.meta.get(q) for q in keep}, "sec": {q: sec.meta.get(q) for q in keep},
            "cell_m": [p * v for p, v in zip(ground_pixel(ref), (la, lr))], "terrain": terrain.source, "sea_level_m": float(level.mean()),
            "shift_px": [float(mid[0][0, 0]), float(mid[1][0, 0])], "ramp_turns": [down, right] if removed else [0.0, 0.0],
            "mode": ref.meta.get("mode", "SM"), "swath": ref.meta.get("swath"),
            "seams": [int(s.first) // la for s in second.mine[1:]], "range_span_m": k * lr * r1.dr, "demo_air": sec.meta.get("demo_air")}
    flat, topo, ramp, height = (x.astype(np.float32) for x in (flat, topo, ramp, height))
    return Interferogram(z, flat, topo, ramp, height, coh, p1, p2, filtered, (la, lr), meta, off)
