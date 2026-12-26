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

The steps. The difficulty is that the phase is wrapped, and that turbulence makes it turn by itself from one side of the image to
the other. So we never unwrap, and only compare *neighbours*: in a window of ~2 km the turbulence has hardly changed, but in the
mountains the altitude has.

    1. search      for each slope that we try (and each tilt, the same for all windows): remove it, then ask in each window how well the
                   phases agree, |sum of the phasors|. Every window has its own offset. This gives a curve, agreement against slope:
                   one clear peak = the answer; several = we don't know                             -> `_search`
    2. refine      around the peak, least squares on what is left, each window compared with its own mean  -> `_refine`
    3. uncertainty the image is cut in 5 x 5 blocks, blocks are drawn at random (with repeats) and the search is done again,
                   200 times: does the peak stay in place? (bootstrap) Then x 2, see `CAUTION`
    4. vote        does the trend improve the agreement in most of the blocks? A summit that moves alone wins only its own
    5. profile     the same as 2, with a line broken every few hundred metres                      -> `edges`, `layer_dn`

A trap we fell into (first version, 2026-12): fit one line through the whole image, unwrap the phase along this line, then say how much of the
variance it explains. What is left is under half a turn *by construction*, so any steep line "explains" a lot, even in pure noise.

What it cannot do, with one pair:

  - only the *difference* of the two dates is seen, never N itself, and nothing about the air above the highest summit or below the
    lowest valley;
  - the *turbulence*, not linked to altitude, stays in the image. It needs a stack of images or a weather model;
  - a movement that grows with altitude looks the same, and is removed too. `sarfocus ifg --demo` shows this trap: its summit rises, its
    air does not change, and a dN comes out. The vote of the blocks gives it away (`clear`);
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
CELL_M = 100.0                  # the phase is averaged over cells of this size first
WINDOW_M = 2000.0               # neighbours = closer than this
MAX_WINDOWS = 1500              # enough for a full sub-swath
MIN_VOTE = 0.65                 # share of the blocks where the trend must help (our choice)
BLOCKS = 5                      # the image is cut in 5 x 5 for the uncertainty
CAUTION = 2.0                   # the bootstrap alone is too optimistic: wide turbulence covers several blocks. Factor measured
                                # on simulated pairs with known air (test_the_uncertainty_is_honest)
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
    vote: float                   # share of the blocks where the trend improves the agreement between neighbours
    slopes: np.ndarray            # [rad / m] slopes tried
    agreement: np.ndarray         # for each: how well neighbours agree, 0 to 1, with the best tilt
    edges: np.ndarray             # [m] limits of the layers of the profile
    layer_dn: np.ndarray
    layer_error: np.ndarray       # nan: too few pixels to know
    window: int                   # [averaged pixels of the interferogram] size of a window
    truth: dict | None = None     # simulated pairs only

    @property
    def clear(self) -> bool:
        """Is it the air? Larger than its uncertainty, and seen all over the relief."""
        return abs(self.slope) > 2 * self.slope_error and self.vote >= MIN_VOTE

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
        return d | {"clear": bool(self.clear)}


def _axes(shape):
    return tuple((np.arange(n) + 0.5) / n - 0.5 for n in shape)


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


def _shrink(ifg, height):
    """Averages of ~100 x 100 m: phasor weighted by the coherence, and the height and place it comes from."""
    ok = (ifg.coherence > MIN_COHERENCE) & (ifg.z != 0)
    if (height > 1).any() and (height <= 1).any():
        ok &= height > 1                                                # not the sea
    w = np.where(ok, ifg.coherence**2, 0).astype(float)
    u = w * ifg.z / np.maximum(np.abs(ifg.z), 1e-30)
    f = [max(1, round(CELL_M / c)) for c in ifg.meta["cell_m"]]
    ny, nx = (n // k * k for n, k in zip(w.shape, f))
    y, x = _axes(w.shape)

    def mean(v):
        return v[:ny, :nx].reshape(ny // f[0], f[0], nx // f[1], f[1]).mean(axis=(1, 3))
    total = mean(w)
    return mean(u), np.where(total > 0, mean(w * height) / np.maximum(total, 1e-30), 0), mean(y[:, None] + 0 * w), mean(x[None] + 0 * w), f


def _windows(u, size: int):
    """Corners of the windows with enough good cells (half of them shared with the next), and the block (of 25) of each."""
    ny, nx = u.shape
    hop = max(1, size // 2, math.ceil(math.sqrt((ny - size + 1) * (nx - size + 1) / MAX_WINDOWS)))
    on = np.abs(u) > 0
    at = [(a, b) for a in range(0, ny - size + 1, hop) for b in range(0, nx - size + 1, hop) if on[a:a + size, b:b + size].mean() > 0.3]
    return at, np.array([int((a + size / 2) / ny * BLOCKS) * BLOCKS + int((b + size / 2) / nx * BLOCKS) for a, b in at])


def _search(u, h, at, block, size: int, slopes):
    """Step 1. Returns the agreement summed over each block [block, slope, tilt down, tilt right], and the tilts [turns per cell]."""
    tilts = np.arange(-12, 13) * 0.08 / size                             # up to one turn per window
    turn = np.exp(-2j * np.pi * np.outer(tilts, np.arange(size))).astype(np.complex64)
    score = np.zeros((BLOCKS**2, len(slopes), tilts.size, tilts.size), np.float32)
    for first in range(0, len(at), 200):
        some = slice(first, first + 200)
        U = np.array([u[a:a + size, b:b + size] for a, b in at[some]], np.complex64)
        H = np.array([h[a:a + size, b:b + size] for a, b in at[some]], np.float32)
        H -= H.mean(axis=(1, 2), keepdims=True)                          # a constant phase does not matter
        for k, s in enumerate(slopes):
            S = np.abs(turn @ (U * np.exp(-1j * np.float32(s) * H)) @ turn.T)
            np.add.at(score[:, k], block[some], S)
    return score, tilts


def _peak(score, slopes, tilts):
    """Best (slope, tilt down, tilt right) of a sum of blocks, with a parabola through the slopes around it."""
    k, i, j = np.unravel_index(np.argmax(score), score.shape)
    s = slopes[k]
    if 0 < k < len(slopes) - 1:
        a, b, c = score[k - 1].max(), score[k].max(), score[k + 1].max()
        s += 0.5 * (a - c) / min(a - 2 * b + c, -1e-12) * (slopes[1] - slopes[0])
    return s, tilts[i], tilts[j]


def _refine(u, columns, model, at, block, size: int):
    """Step 2. What the phase still owes to each column, once `model` is removed and each window is compared with its own mean.
    Returns (solution, the solutions without each block, in the same order as np.unique(block))."""
    n = len(columns)
    M, v = np.zeros((BLOCKS**2, n, n)), np.zeros((BLOCKS**2, n))
    flat = u * np.exp(-1j * model)
    for (a, b), q in zip(at, block):
        s = np.s_[a:a + size, b:b + size]
        on = np.abs(u[s]) > 0
        z = flat[s][on]
        left = np.angle(z * np.conj(z.sum()))
        w = np.abs(z) / (1 + left**2)                                    # 1 rad away: half the weight
        A = np.stack([c[s][on] for c in columns], 1)
        A = A - (w @ A) / w.sum()
        left = left - (w @ left) / w.sum()
        M[q] += (A * w[:, None]).T @ A
        v[q] += (A * w[:, None]).T @ left
    solve = lambda m, y: np.linalg.pinv(m, rcond=1e-9, hermitian=True) @ y            # noqa: E731
    return solve(M.sum(0), v.sum(0)), np.array([solve(M.sum(0) - M[q], v.sum(0) - v[q]) for q in np.unique(block)])


def _jackknife(values) -> np.ndarray:
    n = len(values)
    return np.sqrt((n - 1) / n * np.sum((values - values.mean(axis=0)) ** 2, axis=0))


def fit_height_trend(ifg, layers: int = 6, say=log.info) -> HeightTrend | None:
    """All the steps, on an interferogram.Interferogram. None if the relief or the coherence is not enough."""
    height = ifg.height - ifg.meta["sea_level_m"]
    u, h, y, x, f = _shrink(ifg, height)
    on = np.abs(u) > 0
    size = int(min(round(WINDOW_M / CELL_M), min(u.shape) // 2))
    at, block = _windows(u, size) if size >= 6 else ([], np.array([]))
    if len(np.unique(block)) < 6:
        log.warning("  air: not enough coherent ground to compare phase and altitude")
        return None
    low, high = np.percentile(h[on], [1, 99])
    if high - low < MIN_RELIEF_M:
        log.warning(f"  air: only {high - low:.0f} m of relief, the phase can't be compared with the altitude (at least {MIN_RELIEF_M:.0f} m needed)")
        return None
    lam, inc = ifg.meta["wavelength_m"], ifg.baseline["incidence_deg"]
    per_unit = float(phase_per_metre(1.0, lam, inc))

    # ---- 1. search. The step: 2 units of N
    slopes = np.arange(-MAX_DN, MAX_DN + 1, 2.0) * abs(per_unit)
    score, tilts = _search(u, h, at, block, size, slopes)
    total = score.sum(axis=0)
    best = np.unravel_index(np.argmax(total), total.shape)
    cells = 1 / (y[1, 0] - y[0, 0]), 1 / (x[0, 1] - x[0, 0])              # in the whole image
    to_tilt = 2 * np.pi * np.array(cells)
    s, down, right = _peak(total, slopes, tilts)

    # ---- the orbit
    per_h, per_r = look_angle_slopes(ifg.baseline["range_m"], inc)
    share = per_h / (per_r * ifg.meta["range_span_m"])                    # slope with height that goes with 1 rad of tilt, if from Bn
    before = 2 * np.pi * ifg.meta["ramp_turns"][1]                        # what was removed before counts too

    # ---- 2. refine
    p = np.array([s, down * to_tilt[0], right * to_tilt[1]])
    for _ in range(10):
        step, without = _refine(u, [h, y, x], p[0] * h + p[1] * y + p[2] * x, at, block, size)
        p = p + step
        if max(abs(step[0]) * (high - low), *np.abs(step[1:])) < 1e-3:
            break
    slope, across = float(p[0]), float(p[2] + before)
    believe = abs(across) > np.pi
    sub = share if believe else 0.0

    # ---- 3. uncertainty, with the part of the tilt that is subtracted as orbit error
    rng = np.random.default_rng(0)
    used = np.unique(block)
    drawn = []
    for _ in range(200):
        times = np.bincount(rng.choice(used, used.size), minlength=BLOCKS**2).astype(np.float32)
        a, _, c = _peak(np.tensordot(times, score, 1), slopes, tilts)
        drawn.append((a, c * to_tilt[1]))
    drawn = np.array(drawn)
    error = CAUTION * max(float(np.std(drawn[:, 0])), float(_jackknife(without)[0]))
    dn_error = CAUTION * max(float(np.std(drawn[:, 0] - sub * drawn[:, 1])), float(_jackknife(without[:, 0] - sub * without[:, 2])))

    # ---- 4. vote, against the best tilt without any trend
    zero = len(slopes) // 2
    flat = np.unravel_index(np.argmax(total[zero]), total[zero].shape)
    vote = float(np.mean(score[used][:, best[0], best[1], best[2]] > score[used][:, zero, flat[0], flat[1]])) if best[0] != zero else 0.0

    # ---- 5. profile: the phase at each edge, straight in between
    count = int(np.clip((high - low) // 150, 1, layers))
    edges = np.linspace(low, high, count + 1)
    thick = edges[1] - edges[0]
    place = np.clip((h - low) / thick, 0, count)
    columns = [np.clip(1 - np.abs(place - k), 0, None) for k in range(count + 1)]
    model = p[0] * h + p[1] * y + p[2] * x
    c, c_without = _refine(u, [*columns, y, x], model, at, block, size)
    profile = slope + np.diff(c[:count + 1]) / thick - sub * across
    # the size of its error: the layers alone, plus that of the tilt
    profile_error = CAUTION * np.hypot(_jackknife(np.diff(c_without[:, :count + 1], axis=1) / thick), sub * np.std(drawn[:, 1]))
    q = np.minimum(place.astype(int), count - 1)
    where = (y + 0.5) * BLOCKS // 1 * BLOCKS + (x + 0.5) * BLOCKS // 1
    for k in range(count):                                               # seen in a few places only: the jackknife is blind
        if len(np.unique(where[on & (q == k)])) < 4:
            profile[k] = profile_error[k] = np.nan

    orbit_slope = share * across
    orbit_bn = -across * lam / (4 * np.pi) / (per_r * ifg.meta["range_span_m"])
    offset = float(np.angle(np.sum(u * np.exp(-1j * model))))
    out = HeightTrend(slope, error, offset, (float(p[1]), float(p[2])), (slope - sub * across) / per_unit, dn_error / abs(per_unit), orbit_slope / per_unit,
                      orbit_bn, believe, vote, slopes, total.max(axis=(1, 2)) / sum(np.abs(u[a:a + size, b:b + size]).sum() for a, b in at),
                      edges, profile / per_unit, profile_error / abs(per_unit), size * f[0], ifg.meta.get("demo_air"))
    say(f"air: the phase changes by {1000 * slope:+.2f} +- {1000 * error:.2f} rad per 1000 m of altitude ({low:.0f} to {high:.0f} m). The refractive "
        f"index changed by dN = {out.dn:+.1f} +- {out.dn_error:.1f} (millionths) between the two dates")
    say(f"air: neighbours agree at {100 * out.agreement.max():.0f} % with this trend, {100 * out.agreement[zero]:.0f} % without; it helps in "
        f"{100 * vote:.0f} % of the {used.size} blocks of the image")
    say(f"air: the tilt across the image is worth {orbit_bn:+.1f} m of error on Bn, that is {out.orbit_dn:+.1f} on dN (tilt: {across / (2 * np.pi):+.1f} turn = "
        f"{abs(across) * lam / (4 * np.pi) * 100:.1f} cm of path): " + ("taken from the orbits and subtracted from dN" if believe else
                                                                       "small, not subtracted, count it as an uncertainty"))
    if not out.clear:
        log.warning("  air: this trend is not reliable (within its uncertainty, or it helps in too few places: noise, turbulence, a summit that moves?). "
                    "Prefer the image without this correction, and don't read dN as weather")
    return out


def without_trend(ifg, trend: HeightTrend, keep_ramp: bool = False) -> np.ndarray:
    """The interferogram (z) minus the straight line, and minus the small tilt found with it."""
    return (ifg.z * np.exp(-1j * trend.phase(ifg.height - ifg.meta["sea_level_m"], tilt=not keep_ramp))).astype(np.complex64)
