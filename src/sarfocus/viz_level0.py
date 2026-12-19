"""Plots for the Level-0 stage: what is inside the packets, before any focusing."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

from .level0.tables import C_LIGHT, SIGNAL_TYPES

INK = "#2a6fdb"


def _db(x, floor=-60):
    p = np.abs(x) ** 2
    return np.maximum(10 * np.log10(p / np.nanmax(p) + 1e-30), floor)


def plot_packet_timeline(h: dict):
    """How the instrument settings evolve along the acquisition, packet by packet.
    Calibration and noise packets show up at the start and the end of the take."""
    n = np.arange(len(h["offset"]))
    panels = [
        ("signal_type", "signal type", 1),
        ("swath_number", "swath number", 1),
        ("prf", "PRF [Hz]", 1),
        ("swst_s", "SWST [us]", 1e6),
        ("rx_gain_db", "Rx gain [dB]", 1),
        ("n_samples", "samples / echo", 1),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 10), sharex=True, constrained_layout=True)
    for ax, (key, label, scale) in zip(axes, panels):
        ax.plot(n, h[key] * scale, ".", ms=2, color=INK)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    types = np.unique(h["signal_type"])
    axes[0].set_yticks(types, [SIGNAL_TYPES.get(int(t), str(t)) for t in types])
    axes[-1].set_xlabel("packet index")
    fig.suptitle("Step 0a - packet headers along the acquisition")
    return fig


def plot_fdbaq_blocks(brc: np.ndarray, thidx: np.ndarray):
    """The adaptive quantiser at work: one pixel per 128-sample block.
    Bright areas get more bits (high BRC) and a larger gain (high THIDX)."""
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True,
                           gridspec_kw={"width_ratios": [1, 1, 0.6]})
    cmap = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.25, 1, 5)))
    im = ax[0].imshow(brc, aspect="auto", cmap=cmap, norm=BoundaryNorm(np.arange(-0.5, 5), 5),
                      interpolation="nearest")
    fig.colorbar(im, ax=ax[0], ticks=range(5), label="BRC")
    ax[0].set(title="Bit Rate Code per block", xlabel="block (128 samples)", ylabel="echo")
    im = ax[1].imshow(thidx, aspect="auto", cmap="magma", interpolation="nearest")
    fig.colorbar(im, ax=ax[1], label="THIDX")
    ax[1].set(title="Threshold index (block gain)", xlabel="block (128 samples)", ylabel="echo")
    counts = np.bincount(brc.ravel(), minlength=5)
    ax[2].bar(range(5), 100 * counts / counts.sum(), color=INK, width=0.6)
    ax[2].set(title="BRC usage", xlabel="BRC", ylabel="% of blocks", xticks=range(5))
    ax[2].grid(alpha=0.3, axis="y")
    fig.suptitle("Step 0b - FDBAQ compression: how many bits each block received")
    return fig


def range_axis_km(h: dict, i: int, n: int) -> np.ndarray:
    return (h["near_range"][i] + np.arange(n) * C_LIGHT / (2 * h["range_sampling_rate"][i])) / 1e3


def plot_raw_echoes(echoes: np.ndarray, h: dict, indices: np.ndarray, title="Raw echoes"):
    """Decoded raw data: amplitude image, I/Q histograms, range and azimuth spectra."""
    i0 = indices[0]
    fs, prf = h["range_sampling_rate"][i0], h["prf"][i0]
    t = h["time"][indices] - h["time"][indices[0]]
    r = range_axis_km(h, i0, echoes.shape[1])
    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    gs = fig.add_gridspec(3, 3)
    ax = fig.add_subplot(gs[:, 0:2])
    im = ax.imshow(_db(echoes, -40), cmap="gray", aspect="auto", extent=[r[0], r[-1], t[-1], t[0]])
    fig.colorbar(im, ax=ax, label="dB")
    ax.set(title=f"{title} - amplitude (no focusing yet: just noise-like speckle)",
           xlabel="slant range [km]", ylabel="azimuth time [s]")

    ax = fig.add_subplot(gs[0, 2])
    v = echoes[echoes != 0]
    lim = np.percentile(np.abs(v.real), 99.5)
    bins = np.linspace(-lim, lim, 81)
    ax.hist(v.real, bins, color=INK, alpha=0.8, label="I")
    ax.hist(v.imag, bins, histtype="step", color="0.2", lw=1.5, label="Q")
    ax.set(title="I/Q histogram (≈ Gaussian)", xlabel="sample value", yticks=[])
    ax.legend(frameon=False)

    ax = fig.add_subplot(gs[1, 2])
    spec_r = np.fft.fftshift(np.mean(np.abs(np.fft.fft(echoes, axis=1)) ** 2, axis=0))
    f_r = np.fft.fftshift(np.fft.fftfreq(echoes.shape[1], 1 / fs)) / 1e6
    ax.plot(f_r, 10 * np.log10(spec_r / spec_r.max()), color=INK, lw=1.5, label="range")
    bw = abs(h["chirp_rate"][i0] * h["pulse_length"][i0]) / 1e6
    ax.axvspan(-bw / 2, bw / 2, color="0.9", zorder=0)
    ax.set(title=f"Mean range spectrum (shaded: chirp {bw:.0f} MHz)", xlabel="frequency [MHz]",
           ylabel="dB", ylim=(-30, 2))
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[2, 2])
    spec_a = np.fft.fftshift(np.mean(np.abs(np.fft.fft(echoes, axis=0)) ** 2, axis=1))
    f_a = np.fft.fftshift(np.fft.fftfreq(echoes.shape[0], 1 / prf))
    ax.plot(f_a, 10 * np.log10(spec_a / spec_a.max()), color=INK, lw=1.5)
    ax.set(title="Mean Doppler spectrum (antenna pattern)", xlabel="Doppler frequency [Hz]",
           ylabel="dB", ylim=(-15, 1))
    ax.grid(alpha=0.3)
    return fig


def plot_replica(replica: np.ndarray, fs: float):
    """The chirp the radar transmitted, rebuilt from the header fields."""
    t = np.arange(replica.size) / fs * 1e6
    inst_f = np.diff(np.unwrap(np.angle(replica))) * fs / (2 * np.pi) / 1e6
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.2), constrained_layout=True)
    ax[0].plot(t, replica.real, lw=0.8, color=INK)
    ax[0].set(title="Replica from header, real part", xlabel="time [us]")
    ax[1].plot(t[:-1], inst_f, lw=2, color=INK)
    ax[1].set(title="Instantaneous frequency", xlabel="time [us]", ylabel="MHz")
    n = 1 << int(np.ceil(np.log2(replica.size * 4)))
    S = np.fft.fftshift(np.fft.fft(replica, n))
    f = np.fft.fftshift(np.fft.fftfreq(n, 1 / fs)) / 1e6
    ax[2].plot(f, 20 * np.log10(np.abs(S) / np.abs(S).max() + 1e-9), lw=1.5, color=INK)
    ax[2].set(title="Spectrum", xlabel="frequency [MHz]", ylabel="dB", ylim=(-40, 3))
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle("Step 0c - transmitted chirp (TXPSF, TXPRR, TXPL)")
    return fig


def plot_before_after_range_compression(raw, compressed, h, indices):
    i0 = indices[0]
    t = h["time"][indices] - h["time"][indices[0]]
    r = range_axis_km(h, i0, raw.shape[1])
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True, constrained_layout=True)
    for a, data, ttl in ((ax[0], raw, "Raw echoes"), (ax[1], compressed, "After range compression")):
        im = a.imshow(_db(data, -40), cmap="gray", aspect="auto", extent=[r[0], r[-1], t[-1], t[0]])
        a.set(title=ttl, xlabel="slant range [km]")
    ax[0].set_ylabel("azimuth time [s]")
    fig.colorbar(im, ax=ax, label="dB")
    fig.suptitle("Range compression: bright scatterers become sharp in range, still smeared in azimuth")
    return fig
