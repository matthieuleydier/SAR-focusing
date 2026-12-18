"""Step 3: range cell migration correction (RCMC).

During the synthetic aperture the target range follows R(eta) = sqrt(R0^2 + Vr^2 eta^2).
After an azimuth FFT (range-Doppler domain), all targets at the same R0
follow the *same* curve, whatever their azimuth position:

    R(f_eta) = R0 / D(f_eta),     D = sqrt(1 - (lambda f_eta / (2 Vr))^2)

so one interpolation per Doppler row straightens every target at once.
That is the key trick of the Range-Doppler Algorithm.
"""

import numpy as np

from .params import RadarParams


def migration_factor(p: RadarParams) -> np.ndarray:
    """D(f_eta) for every azimuth FFT bin (numpy fft ordering)."""
    f_eta = np.fft.fftfreq(p.n_azimuth, 1 / p.prf)
    return np.sqrt(1 - (p.wavelength * f_eta / (2 * p.v_eff)) ** 2)


def range_cell_migration(p: RadarParams) -> np.ndarray:
    """RCM in metres, shape (n_azimuth, n_range): R0/D - R0."""
    R0 = p.range_axis()[None, :]
    return R0 / migration_factor(p)[:, None] - R0


def sinc_interp_rows(data: np.ndarray, positions: np.ndarray, taps: int = 8) -> np.ndarray:
    """Interpolate each row of `data` at fractional sample `positions` (same shape)
    with a Hann-windowed sinc kernel."""
    n = data.shape[1]
    base = np.floor(positions).astype(int)
    frac = positions - base
    out = np.zeros_like(data)
    rows = np.arange(data.shape[0])[:, None]
    for k in range(-taps // 2 + 1, taps // 2 + 1):
        idx = base + k
        d = frac - k
        w = np.sinc(d) * (0.5 + 0.5 * np.cos(np.pi * d / (taps / 2 + 1)))
        valid = (idx >= 0) & (idx < n)
        out += np.where(valid, w * data[rows, np.clip(idx, 0, n - 1)], 0)
    return out


def rcmc(rd: np.ndarray, p: RadarParams) -> np.ndarray:
    """Apply RCMC to range-Doppler data `rd` (n_azimuth, n_range)."""
    shift_px = range_cell_migration(p) / p.range_pixel
    positions = np.arange(p.n_range)[None, :] + shift_px
    return sinc_interp_rows(rd, positions)
