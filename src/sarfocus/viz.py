"""Plots for every focusing step. Amplitude in grey (dB), phase in jet (colors.py)."""

import numpy as np
import matplotlib.pyplot as plt

from .colors import PHASE_CMAP
from .params import RadarParams
from .slc import intensity_db


STEP_TITLES = {
    "raw": "1. Raw echoes",
    "range_compressed": "2. After range compression",
    "range_doppler": "3. Range-Doppler domain (azimuth FFT)",
    "rcmc": "4. After RCMC",
    "slc": "5. Focused SLC",
}


def _extent(p: RadarParams, doppler: bool = False):
    r = p.range_axis() / 1e3
    if doppler:
        return [r[0], r[-1], p.prf / 2, -p.prf / 2], "Doppler frequency [Hz]"
    x = p.azimuth_time_axis() * p.v_eff / 1e3
    return [r[0], r[-1], x[-1], x[0]], "azimuth [km]"


def show_amplitude(ax, data, p: RadarParams, title="", doppler=False, dyn_db=50):
    img = np.fft.fftshift(data, axes=0) if doppler else data
    ext, ylabel = _extent(p, doppler)
    im = ax.imshow(intensity_db(img, -dyn_db), cmap="gray", aspect="auto", extent=ext)
    ax.set(title=title, xlabel="slant range [km]", ylabel=ylabel)
    return im


def show_phase(ax, data, p: RadarParams, title="", doppler=False):
    img = np.fft.fftshift(data, axes=0) if doppler else data
    ext, ylabel = _extent(p, doppler)
    im = ax.imshow(np.angle(img), cmap=PHASE_CMAP, vmin=-np.pi, vmax=np.pi, aspect="auto", extent=ext)
    ax.set(title=title, xlabel="slant range [km]", ylabel=ylabel)
    return im


def plot_pipeline(steps: dict, p: RadarParams, dyn_db=50):
    """One row per step: amplitude (left) and phase (right)."""
    names = [k for k in STEP_TITLES if k in steps]
    fig, axes = plt.subplots(len(names), 2, figsize=(11, 3.2 * len(names)), constrained_layout=True)
    for row, name in zip(np.atleast_2d(axes), names):
        dop = name in ("range_doppler", "rcmc")
        im_a = show_amplitude(row[0], steps[name], p, STEP_TITLES[name] + " - amplitude", dop, dyn_db)
        im_p = show_phase(row[1], steps[name], p, STEP_TITLES[name] + " - phase", dop)
        fig.colorbar(im_a, ax=row[0], label="dB")
        fig.colorbar(im_p, ax=row[1], label="rad")
    return fig


def plot_chirp(p: RadarParams):
    """The transmitted pulse: real part, instantaneous frequency, spectrum."""
    from .simulate import chirp
    t = np.linspace(-p.pulse_length / 2, p.pulse_length / 2, 4000)
    s = chirp(p, t)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.2), constrained_layout=True)
    ax[0].plot(t * 1e6, s.real, lw=1, color="#2a6fdb")
    ax[0].set(title="Chirp, real part", xlabel="time [us]")
    ax[1].plot(t * 1e6, p.chirp_rate * t / 1e6, lw=2, color="#2a6fdb")
    ax[1].set(title="Instantaneous frequency", xlabel="time [us]", ylabel="MHz")
    ts = np.arange(-p.pulse_length / 2, p.pulse_length / 2, 1 / p.fs)
    S = np.fft.fftshift(np.fft.fft(chirp(p, ts), 4096))
    f = np.fft.fftshift(np.fft.fftfreq(4096, 1 / p.fs)) / 1e6
    ax[2].plot(f, 20 * np.log10(np.abs(S) / np.abs(S).max() + 1e-9), lw=2, color="#2a6fdb")
    ax[2].set(title="Spectrum", xlabel="frequency [MHz]", ylabel="dB", ylim=(-40, 3))
    for a in ax:
        a.grid(alpha=0.3)
    return fig


def plot_impulse_response(slc: np.ndarray, p: RadarParams, half_width: int = 32, upsample: int = 8):
    """Zoom on the brightest point + range and azimuth cuts (dB), compared with
    the theoretical resolution."""
    ia, ir = np.unravel_index(np.argmax(np.abs(slc)), slc.shape)
    chip = slc[ia - half_width: ia + half_width, ir - half_width: ir + half_width]
    # FFT zero-padding upsampling for smooth cuts
    n = chip.shape[0] * upsample
    C = np.fft.fftshift(np.fft.fft2(chip))
    pad = np.zeros((n, n), complex)
    o = (n - chip.shape[0]) // 2
    pad[o:o + chip.shape[0], o:o + chip.shape[1]] = C
    up = np.fft.ifft2(np.fft.ifftshift(pad))
    db = intensity_db(up, -50)
    c = np.unravel_index(np.argmax(db), db.shape)
    dr = p.range_pixel / upsample
    dx = p.v_eff / p.prf / upsample
    r = (np.arange(n) - c[1]) * dr
    x = (np.arange(n) - c[0]) * dx

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), constrained_layout=True)
    ax[0].imshow(db, cmap="gray", extent=[r[0], r[-1], x[-1], x[0]], aspect="auto")
    ax[0].set(title="Point target (dB)", xlabel="range [m]", ylabel="azimuth [m]")
    for a, cut, axis, res, lab in ((ax[1], db[c[0], :], r, p.range_resolution, "range"),
                                   (ax[2], db[:, c[1]], x, p.azimuth_resolution, "azimuth")):
        a.plot(axis, cut, lw=2, color="#2a6fdb")
        a.axhline(-3, color="0.5", lw=1, ls="--")
        a.axvspan(-res / 2, res / 2, color="0.85", zorder=0)
        a.set(title=f"{lab} cut (shaded: theory {res:.1f} m)", xlabel=f"{lab} [m]", ylabel="dB", ylim=(-50, 3))
        a.grid(alpha=0.3)
    return fig
