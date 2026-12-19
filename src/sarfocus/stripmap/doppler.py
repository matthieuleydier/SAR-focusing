"""Step 3: the Doppler centroid, i.e. where the antenna beam points.

If the antenna looked exactly sideways (perpendicular to the satellite track),
each target would be seen symmetrically around its closest approach, and its
Doppler history would be centred on 0 Hz. In practice the beam is slightly
squinted (attitude, Earth rotation): the azimuth spectrum is centred on the
Doppler centroid f_dc, a few tens to hundreds of Hz.

We must know f_dc because the azimuth spectrum is sampled at the PRF: the FFT
only gives frequencies modulo PRF, and the matched filter has to "unwrap"
them around f_dc.

Estimator (Madsen's average cross-correlation coefficient, ACCC): for
range-compressed data x(eta), the phase step between consecutive pulses is
2*pi*f_dc/PRF on average:

    f_dc = PRF / (2 pi) * angle( sum_eta x(eta + 1) conj(x(eta)) )

That gives f_dc modulo PRF ("fractional" part). Sentinel-1 is steered to keep
f_dc near 0, so we take the value in [-PRF/2, PRF/2).
"""

from __future__ import annotations

import numpy as np


def accc(data: np.ndarray, prf: float, n_blocks: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """ACCC Doppler centroid in `n_blocks` range blocks.
    Returns (block centre column, f_dc [Hz])."""
    n = data.shape[1]
    edges = np.linspace(0, n, n_blocks + 1).astype(int)
    cols, fdc = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        x = data[:, a:b]
        c = np.sum(x[1:] * np.conj(x[:-1]))
        cols.append((a + b) / 2)
        fdc.append(prf / (2 * np.pi) * np.angle(c))
    return np.array(cols), np.array(fdc)


def fit_doppler(cols: np.ndarray, fdc: np.ndarray, n_cols: int, degree: int = 2, robust: bool = True):
    """Smooth f_dc(range) with a polynomial (robust: drop outliers once).
    Returns f_dc for every column."""
    keep = np.ones(cols.size, bool)
    for _ in range(2 if robust else 1):
        c = np.polyfit(cols[keep], fdc[keep], min(degree, keep.sum() - 1))
        res = fdc - np.polyval(c, cols)
        s = 1.4826 * np.median(np.abs(res[keep])) + 1e-9
        keep = np.abs(res) < 3 * s
    return np.polyval(c, np.arange(n_cols)), keep


def azimuth_spectrum(data: np.ndarray, cols: slice | None = None) -> np.ndarray:
    """Mean |FFT_azimuth|^2 (fftshift-ed): the antenna pattern, centred on f_dc."""
    x = data if cols is None else data[:, cols]
    return np.fft.fftshift(np.mean(np.abs(np.fft.fft(x, axis=0)) ** 2, axis=1))
