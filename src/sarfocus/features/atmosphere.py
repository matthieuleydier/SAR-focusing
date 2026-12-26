"""The air between the satellite and the ground: phase against altitude.

The radar measures a time and we call it a distance, as if the wave travelled in vacuum. Air slows it down a little. Its refractive
index is n = 1 + N / 10^6, and N ("refractivity") is about 300 at sea level, less and less higher up. One way, down to
a ground at height h, seen with the incidence angle i, the path looks longer by

    D(h) = 10^-6 / cos(i) x (sum of N dz from h to the top of the atmosphere)            about 2.4 m / cos(i) at sea level

Always the same extra length would be harmless. But N changes from day to day, mostly with humidity:

    N = 77.6 P / T + 3.73 10^5 e / T^2          P: pressure, e: water vapour [hPa], T: temperature [K]

so the interferogram keeps 4 pi / lambda (D2 - D1). A summit has less air above it than a valley: the phase *follows
the altitude*, like a movement of the mountain would. And it says more. Climb by dh: the slice of air that is no longer crossed
is exactly the one between h and h + dh. So the slope of the phase, at height h, is the change of the index *at this height*:

    d(phase) / dh = - 4 pi / lambda x 10^-6 / cos(i) x dN(h)             dN = N(second date) - N(first date)

Orders of magnitude (i = 35 deg): dN = +10 over 1000 m of relief = 1.2 cm = -2.8 rad. The mountain is our weather balloon: a
straight line through (altitude, phase) gives the average dN, a line broken every few hundred metres gives a profile dN(h).

The steps:

    1. search      the phase is wrapped, no line can be fitted directly. We try many slopes, and all the tilted planes for each
                   (a Fourier transform), and keep the flattest image                              -> `_search`
    2. refine      now what is left is under half a turn: ordinary least squares, noise and outliers count less
    3. uncertainty the errors of neighbouring pixels are not independent: turbulence is smooth, and by chance a wide patch of it can
                   lie over a massif and look like a trend. We draw random turbulences as strong as what is left in the image
                   (`turbulence`), and fit each of them the same way: how much altitude trend do they pretend to have?
                   Leaving out one block of the image at a time (jackknife) is a second estimate; the larger one is kept
    4. profile     the same with a broken line                                                     -> `edges`, `layer_dn`

What it cannot do, with one pair:

  - only the *difference* of the two dates is seen, never N itself, and nothing about the air above the highest summit or below the
    lowest valley;
  - the *turbulence*, not linked to altitude, stays in the image. It needs a stack of images or a weather model;
  - a movement that grows with altitude looks the same, and is removed too. `sarfocus ifg --demo` shows this trap: its summit rises, its
    air does not change, and a dN of ~11 comes out. Only the small share of the phase it explains gives it away (`clear`);
  - an error of Bn also gives a phase proportional to height: 1 m of Bn = ~1.7 units of N, and the orbits in the raw data are a few metres
    wrong! But it also tilts the image from near to far range, much more. `orbit_dn` is what dN would owe to the orbit if
    the whole tilt came from there. Above half a fringe of tilt we believe it and subtract it; under that, it is only reported.

Simplified: one incidence angle for the whole image (7 % of error on dN at the edges of a full IW sub-swath), air in flat layers.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
from scipy import fft as sfft

log = logging.getLogger("sarfocus")
MIN_RELIEF_M = 150.0            # less than that says nothing about the air
MIN_COHERENCE = 0.3
MAX_DN = 80.0                   # largest change of N that is searched
MAX_TILT = 6                    # largest tilt, in turns over the image
MIN_EXPLAINED = 0.25            # under this share of the phase explained by the altitude, don't trust the trend (our choice)
NOISE_RMS = 1.7                 # [rad] pure noise leaves pi / sqrt(3) = 1.81, whatever the line
BLOCKS = 5                      # the image is cut in 5 x 5 for the uncertainty
VAPOUR_N_PER_HPA = 3.73e5 / 285.0**2          # change of N for 1 hPa of water vapour, at 12 deg C


def phase_per_metre(dn, wavelength_m: float, incidence_deg: float):
    """Slope of the phase with altitude [rad / m] made by a change dn of the refractivity."""
    return -4 * np.pi / wavelength_m * 1e-6 / math.cos(math.radians(incidence_deg)) * np.asarray(dn, float)


def look_angle_slopes(range_m: float, incidence_deg: float, earth_m: float = 6_370_000.0) -> tuple[float, float]:
    """How the look angle at the satellite changes, on a round earth: (per metre of height at constant range, per metre of range at
    constant height). An error dBn of the baseline makes the phase -4 pi / lambda x dBn x (change of the look angle)."""
    i = math.radians(incidence_deg)
    sat = math.sqrt(earth_m**2 + range_m**2 + 2 * earth_m * range_m * math.cos(i))
    look = math.asin(earth_m * math.sin(i) / sat)
    return (earth_m / (sat * range_m * math.sin(look)),
            ((sat**2 - earth_m**2) / range_m**2 - 1) / (2 * sat * math.sin(look)))


@dataclass
class HeightTrend:
    """phase = offset + slope x (height above the sea) + tilt. All the dN are second date - first date."""
    slope: float                  # [rad / m]
    slope_error: float            # one sigma, see step 3
    offset: float                 # [rad]
    tilt: tuple[float, float]     # [rad] from top to bottom and from left to right, on top of `Interferogram.ramp`
    dn: float                     # change of N, average over the relief
    dn_error: float
    orbit_dn: float               # part that would come from Bn, if the tilt across the image came from the orbits
    orbit_bn: float               # [m] this error of Bn
    orbit_removed: bool           # orbit_dn already subtracted from dn and layer_dn?
    before: float                 # [rad] rms of the phase around the best plane
    after: float                  # [rad] rms once the altitude is removed too
    edges: np.ndarray             # [m] limits of the layers of the profile
    layer_dn: np.ndarray
    layer_error: np.ndarray       # nan: too few pixels to know
    curve: np.ndarray             # [rad] phase at each edge (broken line, orbit still in it)
    truth: dict | None = None     # simulated pairs only

    @property
    def explained(self) -> float:
        """Share of the variance of the phase that the altitude explains, 0 to 1."""
        return max(0.0, 1 - (self.after / max(self.before, 1e-9)) ** 2)

    @property
    def clear(self) -> bool:
        """Is it the air? Larger than its uncertainty, and seen all over the relief: a summit that rises on its own gives a slope
        too, sometimes a precise one, but the altitude then explains little of the image."""
        return abs(self.slope) > 2 * self.slope_error and self.explained > MIN_EXPLAINED and self.after < NOISE_RMS

    def phase(self, height, tilt: bool = True) -> np.ndarray:
        """The model for an image of heights above the sea."""
        out = self.offset + self.slope * np.asarray(height, float)
        if tilt:
            y, x = _axes(height.shape)
            out += self.tilt[0] * y[:, None] + self.tilt[1] * x[None]
        return out

    def to_dict(self) -> dict:
        d = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(self).items()}
        d["layer_error"] = [None if not np.isfinite(v) else v for v in d["layer_error"]]                # nan is not valid JSON
        d["layer_dn"] = [None if not np.isfinite(v) else v for v in d["layer_dn"]]
        return d | {"clear": bool(self.clear), "explained": self.explained}


def _axes(shape):
    return tuple((np.arange(n) + 0.5) / n - 0.5 for n in shape)


def _shrink(ifg, height, cells: int = 250_000):
    """Averages of f x f cells: phasor weighted by the coherence, height, place. Averaging lowers the noise."""
    ok = (ifg.coherence > MIN_COHERENCE) & (ifg.z != 0)
    if (height > 1).any() and (height <= 1).any():
        ok &= height > 1                                                # not the sea
    w = np.where(ok, ifg.coherence**2, 0).astype(float)
    u = w * ifg.z / np.maximum(np.abs(ifg.z), 1e-30)
    f = max(1, math.ceil(math.sqrt(w.size / cells)))
    ny, nx = (n // f * f for n in w.shape)
    y, x = _axes(w.shape)

    def mean(v):
        return v[:ny, :nx].reshape(ny // f, f, nx // f, f).mean(axis=(1, 3))
    total = mean(w)
    return mean(u), np.where(total > 0, mean(w * height) / np.maximum(total, 1e-30), 0), mean(y[:, None] + 0 * w), mean(x[None] + 0 * w)


def _search(u, h, y, x, steepest: float) -> tuple[float, float, float]:
    """Step 1: (slope, tilt down, tilt right) of the flattest image. u: phasors."""
    f = max(1, math.ceil(max(u.shape) / 128))
    u, h = u[:u.shape[0] // f * f, :u.shape[1] // f * f], h[:h.shape[0] // f * f, :h.shape[1] // f * f]
    shape = (u.shape[0] // f, f, u.shape[1] // f, f)
    span = float(np.ptp(h[u != 0]))
    slopes = np.linspace(-steepest, steepest, 2 * math.ceil(steepest * span / 1.0) + 1)         # 1 rad over the relief between two tries
    n = 512                                                              # at least 4 x the image: fractions of a turn
    freq = sfft.fftfreq(n, 1 / n)
    keep = [np.flatnonzero(np.abs(freq) * m / n <= MAX_TILT) for m in (shape[0], shape[2])]
    best = (-1.0, 0.0, 0.0, 0.0)
    for s in slopes:
        flat = (u * np.exp(-1j * s * h)).reshape(shape).mean(axis=(1, 3))
        S = np.abs(sfft.fft2(flat, (n, n), workers=-1))[np.ix_(*keep)]
        i, j = np.unravel_index(np.argmax(S), S.shape)
        if S[i, j] > best[0]:
            best = (S[i, j], s, 2 * np.pi * freq[keep[0][i]] * shape[0] / n, 2 * np.pi * freq[keep[1][j]] * shape[2] / n)
    return best[1:]


def _solve(A, phase, weight, block):
    """Weighted least squares, and the same without each block in turn. Returns (solution, the solutions without a block)."""
    n = A.shape[1]
    M, v = np.zeros((BLOCKS**2, n, n)), np.zeros((BLOCKS**2, n))
    for b in range(BLOCKS**2):
        k = block == b
        Aw = A[k] * weight[k][:, None]
        M[b], v[b] = Aw.T @ A[k], Aw.T @ phase[k]
    full = np.linalg.pinv(M.sum(0)) @ v.sum(0)
    used = [b for b in range(BLOCKS**2) if M[b].any()]
    without = np.array([np.linalg.pinv(M.sum(0) - M[b]) @ (v.sum(0) - v[b]) for b in used])
    return full, without


def turbulence(shape, rng) -> np.ndarray:
    """Two random turbulences (2, ny, nx), rms 1: smooth, stronger at large scale, power of the spectrum ~ frequency^-8/3."""
    big = [sfft.next_fast_len(2 * v) for v in shape]           # twice too large: a Fourier transform makes the edges look alike
    f = np.hypot(sfft.fftfreq(big[0])[:, None], sfft.fftfreq(big[1])[None])
    f[0, 0] = np.inf
    noise = (rng.standard_normal(big) + 1j * rng.standard_normal(big)) * f ** (-4 / 3)
    t = sfft.fft2(noise.astype(np.complex64), workers=-1)[:shape[0], :shape[1]]
    t = np.stack([t.real, t.imag])
    t -= t.mean(axis=(1, 2), keepdims=True)
    return t / t.std(axis=(1, 2), keepdims=True)


def _pretended(designs, weight, on, rms: float, draws: int = 30) -> list[np.ndarray]:
    """Step 3: each design (matrix of a fit) applied to random turbulences, which leave the same rms as the image: their solutions.
    One cell in a few is enough, because turbulence is smooth."""
    step = max(1, max(on.shape) // 150)
    few = np.zeros(on.shape, bool)
    few[::step, ::step] = True
    kept, coarse = few[on], on[::step, ::step]
    designs, weight = [A[kept] for A in designs], weight[kept]
    rng = np.random.default_rng(0)
    solvers = [np.linalg.pinv((A * weight[:, None]).T @ A) @ (A * weight[:, None]).T for A in designs]
    out = [[] for _ in designs]
    for _ in range(draws):
        for t in turbulence(coarse.shape, rng):
            v = t[coarse]
            first = solvers[0] @ v
            scale = rms / np.sqrt(np.average((v - designs[0] @ first) ** 2, weights=weight))
            for o, P in zip(out, solvers):
                o.append(scale * (P @ v))
    return [np.array(o) for o in out]


def _jackknife(values) -> np.ndarray:
    n = len(values)
    return np.sqrt((n - 1) / n * np.sum((values - values.mean(axis=0)) ** 2, axis=0))


def fit_height_trend(ifg, layers: int = 6, say=log.info) -> HeightTrend | None:
    """All the steps, on an interferogram.Interferogram. None if the relief or the coherence is not enough."""
    height = ifg.height - ifg.meta["sea_level_m"]
    u, h, y, x = _shrink(ifg, height)
    on = np.abs(u) > 0
    if on.sum() < 500:
        log.warning("  air: not enough coherent ground to compare phase and altitude")
        return None
    low, high = np.percentile(h[on], [1, 99])
    if high - low < MIN_RELIEF_M:
        log.warning(f"  air: only {high - low:.0f} m of relief, the phase can't be compared with the altitude (at least {MIN_RELIEF_M:.0f} m needed)")
        return None
    lam, inc = ifg.meta["wavelength_m"], ifg.baseline["incidence_deg"]
    per_unit = float(phase_per_metre(1.0, lam, inc))
    s, down, right = _search(u, h, y, x, MAX_DN * abs(per_unit))

    # ---- 2. refine. middle: heights around their mean, the numbers are better behaved
    middle = float(np.average(h[on], weights=np.abs(u[on])))
    A = np.column_stack([np.ones(on.sum()), h[on] - middle, y[on], x[on]])
    block = (np.minimum((y[on] + 0.5) * BLOCKS, BLOCKS - 1).astype(int) * BLOCKS + np.minimum((x[on] + 0.5) * BLOCKS, BLOCKS - 1).astype(int))
    p = np.array([0.0, s, down, right])
    p[0] = np.angle(np.sum(u[on] * np.exp(-1j * A @ p)))
    for _ in range(20):
        left = np.angle(u[on] * np.exp(-1j * A @ p))
        weight = np.abs(u[on]) / (1 + left**2)                          # 1 rad away: half the weight
        step, without = _solve(A, left, weight, block)
        p = p + step
        if max(abs(step[1]) * (high - low), *np.abs(step[[0, 2, 3]])) < 1e-3:
            break
    left = np.angle(u[on] * np.exp(-1j * A @ p))
    weight = np.abs(u[on])
    slope = float(p[1])
    # without the altitude, a plane alone explains a part of the relief: compare with the best plane
    whole = left + A @ p
    plane = A[:, [0, 2, 3]]
    alone = _solve(plane, whole, weight, block)[0]
    rms = lambda v: float(np.sqrt(np.average(v**2, weights=weight)))     # noqa: E731

    # ---- 4. profile: the phase at each edge, straight in between
    count = int(np.clip((high - low) // 150, 1, layers))
    edges = np.linspace(low, high, count + 1)
    at = np.clip((h[on] - low) / (edges[1] - edges[0]), 0, count)
    k = np.minimum(at.astype(int), count - 1)
    hats = np.zeros((k.size, count + 1))
    hats[np.arange(k.size), k], hats[np.arange(k.size), k + 1] = 1 - (at - k), at - k
    # the few heights outside of the layers would bend the first and the last one
    inside = np.where((h[on] >= low) & (h[on] <= high), weight / (1 + left**2), 0)
    broken = np.column_stack([hats, A[:, 2:]])
    c, c_without = _solve(broken, left, inside, block)
    thick = edges[1] - edges[0]
    profile = slope + np.diff(c[:count + 1]) / thick

    # ---- 3. uncertainty, with the part of the tilt that is subtracted as orbit error
    per_h, per_r = look_angle_slopes(ifg.baseline["range_m"], inc)
    across = float(p[3] + 2 * np.pi * ifg.meta["ramp_turns"][1])          # what was removed before counts too
    believe = abs(across) > np.pi
    share = per_h / (per_r * ifg.meta["range_span_m"])                    # slope with height that goes with 1 rad of tilt, if from Bn
    fake, fake_broken = _pretended([A, broken], weight, on, rms(left))
    sub = share if believe else 0.0
    error = max(float(np.std(fake[:, 1])), float(_jackknife(without)[1]))
    dn_error = max(float(np.std(fake[:, 1] - sub * fake[:, 3])), float(_jackknife(without[:, 1] - sub * without[:, 3])))
    profile_error = np.maximum(_jackknife(np.diff(c_without[:, :count + 1], axis=1) / thick - sub * c_without[:, -1:]),
                               np.std(np.diff(fake_broken[:, :count + 1], axis=1) / thick - sub * fake_broken[:, -1:], axis=0))
    for q in range(count):                                              # seen in one or two places only: the jackknife is blind
        if len(np.unique(block[(k == q) & (inside > 0)])) < 4:
            profile[q] = profile_error[q] = np.nan

    # ---- the orbit
    orbit_bn = -across * lam / (4 * np.pi) / (per_r * ifg.meta["range_span_m"])
    orbit_slope = share * across
    minus = orbit_slope if believe else 0.0
    curve = slope * (edges - middle) + c[:count + 1] + p[0]
    out = HeightTrend(slope, error, float(p[0] - slope * middle), (float(p[2]), float(p[3])), (slope - minus) / per_unit, dn_error / abs(per_unit),
                      orbit_slope / per_unit, orbit_bn, believe, rms(whole - plane @ alone), rms(left), edges, (profile - minus) / per_unit,
                      profile_error / abs(per_unit), curve, ifg.meta.get("demo_air"))
    mm = 1000 * lam / (4 * np.pi)
    say(f"air: the phase changes by {1000 * slope:+.2f} +- {1000 * error:.2f} rad per 1000 m of altitude ({low:.0f} to {high:.0f} m). The refractive "
        f"index changed by dN = {out.dn:+.1f} +- {out.dn_error:.1f} (millionths) between the two dates")
    say(f"air: phase around a plane {out.before:.2f} rad rms ({out.before * mm:.1f} mm), {out.after:.2f} rad ({out.after * mm:.1f} mm) once the altitude is removed too: "
        f"the altitude explains {100 * out.explained:.0f} % of it")
    say(f"air: the tilt across the image is worth {orbit_bn:+.1f} m of error on Bn, that is {out.orbit_dn:+.1f} on dN (tilt: {across / (2 * np.pi):+.1f} turn = {abs(across) * lam / (4 * np.pi) * 100:.1f} cm of path): "
        + ("too much for the air, taken from the orbits and subtracted from dN" if believe else "small, not subtracted, count it as an uncertainty"))
    if not out.clear:
        log.warning("  air: this trend is not reliable (within its uncertainty, or it explains too little: noise, turbulence, a summit that moves?). "
                    "Prefer the image without this correction, and don't read dN as weather")
    return out


def without_trend(ifg, trend: HeightTrend, keep_ramp: bool = False) -> np.ndarray:
    """The interferogram (z) minus the straight line, and minus the small tilt found with it."""
    return (ifg.z * np.exp(-1j * trend.phase(ifg.height - ifg.meta["sea_level_m"], tilt=not keep_ramp))).astype(np.complex64)
