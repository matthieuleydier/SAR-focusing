"""Steps 2-6: the Range-Doppler Algorithm on real Stripmap data.

Same algorithm as `sarfocus.focus` (simulated point targets), with what real
data adds:

* the chirp is the replica rebuilt from the headers, not a textbook chirp;
* the effective velocity Vr comes from the orbit and varies with range;
* the beam is squinted: the Doppler centroid f_dc is not 0 and varies with
  range, so Doppler frequencies must be "unwrapped" around it;
* the matrices are big (thousands x tens of thousands), so every step works
  in chunks and in place, in single precision.

    rc   = range_compress(raw, replica)                       # step 2
    fdc  = doppler centroid of rc (see doppler.py)            # step 3
    rd   = azimuth_fft(rc)                    (in place)      # step 4
    rdc  = rcmc(rd, ...)                                      # step 5
    slc  = azimuth_compress(rdc, ...)         (in place)      # step 6

Each image row is a pulse (azimuth), each column a slant range sample.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft as sfft

from ..level0.constants import C_LIGHT

CHUNK = 512


@dataclass
class FocusGeometry:
    """What the focusing needs to know about the image grid."""
    prf: float
    fs: float
    wavelength: float
    r_first: float            # slant range of column 0 [m]
    v_eff: np.ndarray         # effective velocity of each column [m/s]
    fdc: np.ndarray           # Doppler centroid of each column [Hz]

    @property
    def range_pixel(self):
        return C_LIGHT / (2 * self.fs)

    def ranges(self, n):
        return self.r_first + np.arange(n) * self.range_pixel


def window(name: str | None, n: int) -> np.ndarray:
    if name in (None, "none"):
        return np.ones(n)
    if name == "hamming":
        return np.hamming(n)
    if name.startswith("kaiser"):
        beta = float(name[6:] or 2.5)
        return np.kaiser(n, beta)
    raise ValueError(name)


# ----------------------------------------------------------------------------- step 2
def range_compress(raw: np.ndarray, replica: np.ndarray, win: str | None = "hamming") -> np.ndarray:
    """Matched filter with the replica. For a linear chirp, time and frequency
    are tied together, so tapering the replica in time tapers its spectrum:
    lower sidelobes for a slightly wider peak.

    Correlation puts each echo's energy at the column where it *starts* (the
    target's two-way delay). The last len(replica) columns only hold echoes
    that were cut by the end of the receive window: we drop them."""
    rep = (replica * window(win, replica.size)).astype(np.complex64)
    rep /= np.sqrt(np.sum(np.abs(rep) ** 2))
    n = raw.shape[1]
    n_valid = n - replica.size
    nfft = sfft.next_fast_len(n + replica.size)
    H = np.conj(sfft.fft(rep, nfft))
    out = np.empty((raw.shape[0], n_valid), np.complex64)
    for a in range(0, raw.shape[0], CHUNK):
        spec = sfft.fft(raw[a:a + CHUNK], nfft, axis=1, workers=-1)
        out[a:a + CHUNK] = sfft.ifft(spec * H, axis=1, workers=-1)[:, :n_valid]
    return out


# ----------------------------------------------------------------------------- step 4
def azimuth_fft(x: np.ndarray, inverse: bool = False) -> np.ndarray:
    """FFT along azimuth (axis 0), column chunk by column chunk, in place."""
    f = sfft.ifft if inverse else sfft.fft
    for a in range(0, x.shape[1], CHUNK):
        x[:, a:a + CHUNK] = f(x[:, a:a + CHUNK], axis=0, workers=-1)
    return x


def doppler_axis(n_az: int, prf: float, fdc) -> np.ndarray:
    """Doppler frequency of each azimuth FFT bin, unwrapped into
    [fdc - PRF/2, fdc + PRF/2). With fdc per column: (n_az, n_cols)."""
    f = np.fft.fftfreq(n_az, 1 / prf)[:, None]
    fdc = np.atleast_1d(fdc)[None, :]
    return fdc + np.mod(f - fdc + prf / 2, prf) - prf / 2


def migration_factor(f_eta, wavelength, v_eff):
    """D = sqrt(1 - (lambda f / 2 Vr)^2): range to a target at Doppler f is R0 / D."""
    return np.sqrt(1 - (wavelength * f_eta / (2 * v_eff)) ** 2)


# ----------------------------------------------------------------------------- step 5
def rcmc(rd: np.ndarray, g: FocusGeometry, taps: int = 8) -> np.ndarray:
    """Range cell migration correction in the range-Doppler domain.

    For each Doppler row, column j should hold the value found at range
    R_j / D(f) in the input: a fractional shift, done with a windowed sinc."""
    n_az, n_rg = rd.shape
    R = g.ranges(n_rg)
    f_ref = float(np.median(g.fdc))
    out = np.empty_like(rd)
    half = taps // 2
    for a in range(0, n_az, CHUNK // 4):
        rows = slice(a, min(n_az, a + CHUNK // 4))
        f = doppler_axis(n_az, g.prf, f_ref)[rows]                  # (r, 1)
        D = migration_factor(f, g.wavelength, g.v_eff[None, :])     # (r, n_rg)
        pos = (R[None, :] / D - g.r_first) / g.range_pixel          # where to read
        base = np.floor(pos).astype(np.int64)
        frac = (pos - base).astype(np.float32)
        block = rd[rows]
        acc = np.zeros(block.shape, np.complex64)
        ridx = np.arange(block.shape[0])[:, None]
        for k in range(-half + 1, half + 1):
            idx = base + k
            d = frac - k
            w = (np.sinc(d) * (0.5 + 0.5 * np.cos(np.pi * d / (half + 1)))).astype(np.float32)
            ok = (idx >= 0) & (idx < n_rg)
            acc += np.where(ok, w * block[ridx, np.clip(idx, 0, n_rg - 1)], 0)
        out[rows] = acc
    return out


def rcm_pixels(g: FocusGeometry, n_az: int, col: int) -> tuple[np.ndarray, np.ndarray]:
    """Range migration (in pixels) vs Doppler for one column: for plots."""
    f = doppler_axis(n_az, g.prf, g.fdc[col])[:, 0]
    R = g.ranges(col + 1)[-1]
    D = migration_factor(f, g.wavelength, g.v_eff[col])
    return f, (R / D - R) / g.range_pixel


# ----------------------------------------------------------------------------- step 6
def azimuth_compress(rdc: np.ndarray, g: FocusGeometry, win: str | None = "hamming") -> np.ndarray:
    """Azimuth matched filter in the Doppler domain, then inverse FFT, in place.

    The target's phase history exp(-j 4 pi R(eta) / lambda) becomes, in the
    Doppler domain, exp(-j 4 pi R0 D(f) / lambda). We multiply by
    exp(+j 4 pi R0 (D(f) - 1) / lambda): this removes the hyperbolic part and
    keeps the constant -4 pi R0 / lambda, as in ESA's SLC products.
    The window is centred on f_dc: it tapers the antenna-pattern spectrum."""
    n_az, n_rg = rdc.shape
    R = g.ranges(n_rg)
    for a in range(0, n_rg, CHUNK):
        cols = slice(a, min(n_rg, a + CHUNK))
        f = doppler_axis(n_az, g.prf, g.fdc[cols])
        D = migration_factor(f, g.wavelength, g.v_eff[None, cols])
        H = np.exp(4j * np.pi * R[None, cols] * (D - 1) / g.wavelength).astype(np.complex64)
        if win not in (None, "none"):
            # position of each bin inside the band [fdc - PRF/2, fdc + PRF/2)
            u = (f - g.fdc[None, cols]) / g.prf + 0.5
            H *= window(win, 1001)[np.clip((u * 1000).astype(int), 0, 1000)].astype(np.float32)
        rdc[:, cols] *= H
        rdc[:, cols] = sfft.ifft(rdc[:, cols], axis=0, workers=-1)
    return rdc


def aperture_pulses(g: FocusGeometry, n_rg: int, antenna_length: float = 12.3, v_ground: float = 6800.0):
    """Length of the synthetic aperture in pulses (at far range)."""
    r_far = g.ranges(n_rg)[-1]
    return int(np.ceil(g.wavelength * r_far / antenna_length / v_ground * g.prf))


def valid_rows(g: FocusGeometry, n_az: int, n_rg: int) -> slice:
    """Rows whose whole synthetic aperture is inside the block. The others are
    only partly focused (and, because the FFT is circular, wrap around)."""
    n_ap = aperture_pulses(g, n_rg)
    squint = np.abs(g.fdc).max() * g.wavelength * g.ranges(n_rg)[-1] / (2 * np.median(g.v_eff) ** 2) * g.prf
    m = int(n_ap / 2 + squint) + 1
    return slice(min(m, n_az // 2), max(n_az - m, n_az // 2))


# ----------------------------------------------------------------------------- helpers
def quicklook(x: np.ndarray, max_rows: int = 900, max_cols: int = 1200, fftshift_rows=False) -> np.ndarray:
    """Power image averaged in blocks down to at most max_rows x max_cols (multi-look)."""
    fr = max(1, x.shape[0] // max_rows)
    fc = max(1, x.shape[1] // max_cols)
    nr, nc = x.shape[0] // fr, x.shape[1] // fc
    out = np.empty((nr, nc), np.float32)
    for a in range(0, nr, 64):
        b = min(nr, a + 64)
        p = np.abs(x[a * fr:b * fr, :nc * fc]) ** 2
        out[a:b] = p.reshape(b - a, fr, nc, fc).mean(axis=(1, 3))
    if fftshift_rows:
        out = np.fft.fftshift(out, axes=0)
    return out


def brightest_point(x: np.ndarray, margin_rows: int = 0, margin_cols: int = 0) -> tuple[int, int]:
    """(row, col) of the strongest sample, away from the edges."""
    best, where = -1.0, (x.shape[0] // 2, x.shape[1] // 2)
    r0, r1 = margin_rows, x.shape[0] - margin_rows
    for a in range(r0, r1, 256):
        b = min(r1, a + 256)
        blk = np.abs(x[a:b, margin_cols:x.shape[1] - margin_cols])
        i = np.unravel_index(np.argmax(blk), blk.shape)
        if blk[i] > best:
            best, where = float(blk[i]), (a + i[0], margin_cols + i[1])
    return where
