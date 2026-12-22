"""TOPS steps 4-7: focusing one burst.

Two things are "folded" in a TOPS burst, and the algorithm is about unfolding them:

1. In the raw data the *Doppler* is folded: the rotating beam sweeps 3 to 6 PRFs.
        deramp -> the spectrum stands still, inside one PRF
        zero-pad the spectrum -> same signal, sampled faster
        reramp -> the true Doppler sweep, no longer folded
2. In the focused image the *time* is folded: the burst lasts ~0.8 s but covers ~3 s
   of ground track. A plain inverse FFT of 0.8 s of data would wrap the image on itself.
        we remove the image's own ramp (slope kt) in the Doppler domain, and use the
        chirp identity below, which reads the image directly on a 3 s long axis.

In between it is the Range-Doppler Algorithm of Stripmap: RCMC, then the azimuth
matched filter. (ESA's processor does the same two unfoldings, called "azimuth
frequency / time UFR", for UnFolding and Resampling.)

The chirp identity. Let S(v) be the spectrum after the matched filter, v the Doppler
counted from the centre fc. The image is s(t) = integral S(v) exp(j2 pi v t) dv. With

        Y(v) = S(v) exp(+j pi v^2 / kt)       (moves every target close to t' = 0)
        y(t') = inverse FFT of Y              (short: that is why 0.8 s is enough)

    s(t) = exp(j pi kt t^2) * FFT[ y(t') exp(j pi kt t'^2) ]  evaluated at frequency kt t

The FFT bins, kt * t, are the image lines. We choose kt so that they fall exactly on
the output lines, common to all bursts: stitching then needs no interpolation.
kt only has to be close to the physical slope: the identity holds for any value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft as sfft

from ..level0.fdbaq import HAVE_NUMBA, njit
from ..stripmap.rda import doppler_axis, migration_factor
from .steering import fm_rate

if HAVE_NUMBA:
    from numba import prange
else:
    prange = range

COLUMNS = 512          # columns focused at once


@dataclass
class BurstGeometry:
    """What the focusing needs to know about one burst."""
    prf: float
    fs: float
    wavelength: float
    r_first: float            # slant range of column 0 [m]
    range_pixel: float
    n_az: int                 # pulses in the burst
    t_first: float            # time of the first pulse, 0 = reference line [s]
    v_eff: np.ndarray         # effective velocity per column [m/s]
    fdc: np.ndarray           # Doppler centroid at t = 0, per column [Hz]
    ks: float                 # Doppler slope of the beam [Hz/s]
    line_step: float          # spacing of the output lines [s]
    band_fraction: float = 0.85     # processed part of the PRF (centre of the antenna beam)

    def ranges(self, cols=None):
        c = np.arange(self.v_eff.size) if cols is None else np.arange(self.v_eff.size)[cols]
        return self.r_first + c * self.range_pixel

    def ka(self, cols=slice(None)):
        return fm_rate(self.ranges(cols), self.v_eff[cols], self.wavelength)

    def alpha(self, cols=slice(None)):
        return 1 - self.ks / self.ka(cols)

    @property
    def f0(self) -> float:
        return float(np.median(self.fdc))

    @property
    def duration(self) -> float:
        return self.n_az / self.prf

    @property
    def beam_band(self) -> float:
        """Width of beam used [Hz], before the shortening by alpha. It must fit in one PRF, and
        the target bandwidth (beam_band / alpha) must fit in the output line rate: 66% of it,
        ~320 Hz in IW and ~226 Hz in EW, close to what ESA processes (327 and 233 Hz)."""
        return min(self.band_fraction * self.prf, 0.66 * float(self.alpha().min()) / self.line_step)

    @property
    def target_band(self) -> float:
        """Doppler bandwidth of one target [Hz] -> azimuth resolution."""
        return self.beam_band / float(np.median(self.alpha()))

    @property
    def n_up(self) -> int:
        """Azimuth samples after unfolding: enough to hold the whole Doppler sweep."""
        total = abs(self.ks) * self.duration + 1.2 * self.prf + 2 * np.ptp(self.fdc)
        return sfft.next_fast_len(int(np.ceil(self.n_az * total / self.prf)))

    @property
    def prf_up(self) -> float:
        return self.prf * self.n_up / self.n_az

    def valid_times(self) -> tuple[float, float]:
        """Zero-Doppler times of the targets seen during their full (shortened) aperture,
        for every column."""
        ka = np.abs(self.ka())
        dwell = self.beam_band / self.alpha() / ka            # how long a target stays in the beam
        # a pulse at time t shows, at beam centre, the target passing at t + f_beam(t) / |ka|
        def seen(t):
            return t + (self.fdc + self.ks * t) / ka
        return (float(np.max(seen(self.t_first + dwell / 2))),
                float(np.min(seen(self.t_first + self.duration - dwell / 2))))

    def lines(self) -> np.ndarray:
        """Output line numbers (multiples of line_step from the reference line)."""
        a, b = self.valid_times()
        return np.arange(int(np.ceil(a / self.line_step)), int(np.floor(b / self.line_step)) + 1)

    def image_doppler(self, t, cols=slice(None)):
        """Doppler centroid in the focused image at zero-Doppler time t: slope kt = ks / alpha."""
        return (self.fdc[cols] + self.ks * np.asarray(t)) / self.alpha(cols)


# ----------------------------------------------------------------------------- step 4
def unfold_doppler(x: np.ndarray, g: BurstGeometry, fdc: np.ndarray, taper: float = 0.54) -> np.ndarray:
    """Range-compressed burst (n_az rows) -> azimuth spectrum (n_up rows) without folding.

    taper: Hamming coefficient of the weighting across the beam (0.54 = classic Hamming,
    1 = none). It is applied here because, once deramped, Doppler *is* the angle in the beam."""
    n, m = g.n_az, g.n_up
    t = g.t_first + np.arange(n) / g.prf
    flat = sfft.fft(x * np.exp(-1j * np.pi * (g.ks * t**2 + 2 * g.f0 * t)).astype(np.complex64)[:, None],
                    axis=0, workers=-1)
    f = np.fft.fftfreq(n, 1 / g.prf)[:, None]
    u = (f - (fdc - g.f0)[None, :]) / g.beam_band                     # -0.5 .. 0.5 inside the processed beam
    flat *= np.where(np.abs(u) <= 0.5, taper + (1 - taper) * np.cos(2 * np.pi * u), 0).astype(np.float32)
    wide = np.zeros((m, x.shape[1]), np.complex64)                     # zero-padding: n -> m samples
    half = n // 2
    wide[:n - half], wide[m - half:] = flat[:n - half], flat[n - half:]
    y = sfft.ifft(wide, axis=0, workers=-1)
    tu = g.t_first + np.arange(m) / g.prf_up
    y *= np.exp(1j * np.pi * (g.ks * tu**2 + 2 * g.f0 * tu)).astype(np.complex64)[:, None]
    return sfft.fft(y, axis=0, workers=-1) * np.float32(m / n)


def doppler_bins(g: BurstGeometry) -> np.ndarray:
    """True Doppler of each row of the unfolded spectrum."""
    centre = g.f0 + g.ks * (g.t_first + g.duration / 2)
    return doppler_axis(g.n_up, g.prf_up, centre)[:, 0]


# ----------------------------------------------------------------------------- step 5
TAPS = 8


@njit(cache=True, parallel=True, fastmath=True, nogil=True)
def _read_shifted_loop(x, pos, out):
    """out[i, j] = x[i] read at the fractional column pos[i, j], with an 8-tap windowed sinc."""
    half = TAPS // 2
    for i in prange(pos.shape[0]):
        for j in range(pos.shape[1]):
            base = int(np.floor(pos[i, j]))
            frac = pos[i, j] - base
            s = np.sin(np.pi * frac) / np.pi
            acc = 0j
            for k in range(-half + 1, half + 1):
                c = base + k
                if c < 0 or c >= x.shape[1]:
                    continue
                d = frac - k
                w = 1.0 if abs(d) < 1e-9 else (s if k % 2 == 0 else -s) / d      # sinc(d)
                acc += x[i, c] * (w * (0.5 + 0.5 * np.cos(np.pi * d / (half + 1))))
            out[i, j] = acc


def _read_shifted(x, pos):
    """Same thing in numpy, when numba is not installed."""
    half = TAPS // 2
    base = np.floor(pos).astype(np.int64)
    frac = (pos - base).astype(np.float32)
    rows = np.arange(x.shape[0])[:, None]
    out = np.zeros(pos.shape, np.complex64)
    for k in range(-half + 1, half + 1):
        c, d = base + k, frac - k
        w = (np.sinc(d) * (0.5 + 0.5 * np.cos(np.pi * d / (half + 1)))).astype(np.float32)
        out += np.where((c >= 0) & (c < x.shape[1]), w * x[rows, np.clip(c, 0, x.shape[1] - 1)], 0)
    return out


def column_margin(g: BurstGeometry) -> int:
    """Columns needed on the far side of a block: the largest range migration."""
    f = doppler_bins(g)
    d = migration_factor(np.abs(f).max(), g.wavelength, g.v_eff.min())
    return int(np.ceil(g.ranges()[-1] * (1 / d - 1) / g.range_pixel)) + TAPS


def rcmc(spec: np.ndarray, g: BurstGeometry, cols: slice, first_col: int = 0) -> np.ndarray:
    """Range cell migration correction, for the output columns `cols`.
    spec[:, 0] is column `first_col` of the burst. Same formula as in Stripmap, but the
    Doppler goes much further from zero, so the shift reaches ~100 m instead of ~20 m."""
    D = migration_factor(doppler_bins(g)[:, None], g.wavelength, g.v_eff[None, cols])
    pos = (g.ranges(cols)[None, :] / D - g.r_first) / g.range_pixel - first_col
    if not HAVE_NUMBA:
        return _read_shifted(spec, pos)
    out = np.empty(pos.shape, np.complex64)
    _read_shifted_loop(spec, pos, out)
    return out


# ----------------------------------------------------------------------------- steps 6 and 7
def matched_filter(g: BurstGeometry, cols: slice) -> np.ndarray:
    """Azimuth matched filter exp(+j 4 pi R0 (D - 1) / lambda), as in Stripmap, plus the
    linear phase that puts t = 0 on the reference line."""
    f = doppler_bins(g)[:, None]
    D = migration_factor(f, g.wavelength, g.v_eff[None, cols])
    return np.exp(2j * np.pi * (2 * g.ranges(cols)[None, :] * (D - 1) / g.wavelength - f * g.t_first))


def compress_and_unfold_time(rdc: np.ndarray, g: BurstGeometry, cols: slice, lines: np.ndarray) -> np.ndarray:
    """Matched filter, then the chirp identity (top of this file) -> image at the given lines."""
    alpha, ks = g.alpha(cols), g.ks
    if ks == 0:      # no rotation: nothing is folded, a plain inverse DFT at the output lines is enough
        f = doppler_bins(g)
        dft = np.exp(2j * np.pi * lines[:, None] * g.line_step * f[None, :]) / f.size
        return (dft @ (rdc * matched_filter(g, cols))).astype(np.complex64)
    kt = float(np.median(ks / alpha))
    fc = float(np.median(g.fdc[cols] / alpha))                    # image Doppler at t = 0
    # how far from t' = 0 can a target be? half its bandwidth + what kt or fc miss across the block
    t_max = np.abs(lines).max() * g.line_step
    support = (g.target_band / 2 + np.abs(g.fdc[cols] / alpha - fc).max()) / abs(kt) \
        + t_max * (np.abs(ks / alpha / kt - 1).max() + 0.01) + 8 / g.target_band
    n_keep = min(2 * int(np.ceil(support * g.prf_up)), g.n_up // 2 * 2)
    # FFT length such that its bins are the output lines (every q-th bin)
    q = int(np.ceil(n_keep * abs(kt) * g.line_step / g.prf_up))
    n_fft = sfft.next_fast_len(int(np.ceil(g.prf_up * q / (abs(kt) * g.line_step))))
    kt = np.sign(ks) * g.prf_up * q / (n_fft * g.line_step)
    v = doppler_bins(g)[:, None] - fc

    y = rdc * (matched_filter(g, cols) * np.exp(1j * np.pi * v**2 / kt)).astype(np.complex64)
    y = sfft.ifft(y, axis=0, workers=-1)
    k = np.arange(-(n_keep // 2), n_keep // 2)                    # samples around t' = 0
    tp = k / g.prf_up
    z = np.zeros((n_fft, rdc.shape[1]), np.complex64)
    # y was built from the bins in FFT order: exp(-j 2 pi fc t') counts the Doppler from fc
    z[k % n_fft] = y[k % g.n_up] * np.exp(1j * np.pi * (kt * tp**2 - 2 * fc * tp)).astype(np.complex64)[:, None]
    img = sfft.fft(z, axis=0, workers=-1)[(np.sign(kt).astype(int) * lines * q) % n_fft]
    t = lines * g.line_step
    ramp = np.exp(1j * np.pi * (kt * t**2 + 2 * fc * t) - 1j * np.pi / 4 * np.sign(kt))
    return img * (ramp * np.sqrt(abs(kt)) / g.prf_up).astype(np.complex64)[:, None]


def folded_image(rdc: np.ndarray, g: BurstGeometry, cols: slice) -> np.ndarray:
    """What you get with a plain inverse FFT, as in Stripmap: the ~3 s of image folded on
    the ~0.8 s of the burst. Only for the figure."""
    return sfft.ifft(rdc * matched_filter(g, cols).astype(np.complex64), axis=0, workers=-1)


# ----------------------------------------------------------------------------- all together
def focus_block(rc: np.ndarray, g: BurstGeometry, cols: slice, lines=None, taper: float = 0.54,
                stages: dict | None = None) -> np.ndarray:
    """Steps 4 to 7 for the columns `cols` of a range-compressed burst. If `stages` is a
    dict, the intermediate results are kept in it (for the plots)."""
    lines = g.lines() if lines is None else lines
    last = min(rc.shape[1], cols.stop + column_margin(g))
    first = max(0, cols.start - TAPS)
    spec = unfold_doppler(rc[:, first:last], g, g.fdc[first:last], taper)
    rdc = rcmc(spec, g, cols, first)
    img = compress_and_unfold_time(rdc, g, cols, lines)
    if stages is not None:
        stages.update(unfolded=spec[:, cols.start - first:cols.stop - first], rcmc=rdc,
                      folded=folded_image(rdc, g, cols), image=img)
    return img


def focus_burst(rc: np.ndarray, g: BurstGeometry, lines=None, taper: float = 0.54,
                cols: slice | None = None) -> np.ndarray:
    """One focused burst: (output lines, columns) complex64, block of columns after block.
    `cols`: only these columns (default: all)."""
    lines = g.lines() if lines is None else lines
    start, stop = (0, rc.shape[1]) if cols is None else (cols.start, cols.stop)
    out = np.empty((lines.size, stop - start), np.complex64)
    for a in range(start, stop, COLUMNS):
        block = slice(a, min(stop, a + COLUMNS))
        out[:, block.start - start:block.stop - start] = focus_block(rc, g, block, lines, taper)
    return out
