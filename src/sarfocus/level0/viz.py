"""Plots for the Level-0 decoding step: look inside a packet, follow the headers
along the acquisition, see the FDBAQ choices, the raw echoes and their spectra.

Same conventions as sarfocus.viz: amplitude in grey dB, phase in cyclic red-blue (colors.py).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

from ..colors import PHASE_CMAP
from .constants import BAQ_MODES, FDBAQ_BLOCK, HEADER_BYTES, SIGNAL_TYPES
from .packets import missing_packets

BLUE = "#2a6fdb"
ORANGE = "#e8743b"
CH_COLORS = ["#9aa5b1", "#5c6b7a", "#2a6fdb", "#69a2f0", "#e8743b", "#f2a477"]


def _db(x, floor=-50):
    p = np.abs(x) ** 2
    return np.maximum(10 * np.log10(p / (p.max() + 1e-30) + 1e-30), floor)


def block_power(data: np.ndarray, max_px: int = 1200) -> tuple[np.ndarray, int, int]:
    """Average |x|^2 over blocks so a 3000 x 25000 matrix fits on screen
    (better than just skipping pixels: speckle is averaged, nothing is aliased)."""
    na, nr = data.shape
    fa, fr = max(1, int(np.ceil(na / max_px))), max(1, int(np.ceil(nr / max_px)))
    na2, nr2 = na // fa * fa, nr // fr * fr
    p = (np.abs(data[:na2, :nr2]) ** 2).reshape(na2 // fa, fa, nr2 // fr, fr).mean(axis=(1, 3))
    return p, fa, fr


def _extent(raw, fa=1, fr=1):
    r = raw.range_axis() / 1e3
    t = raw.azimuth_time()
    return [r[0], r[-1], t[-1], t[0]]


# --------------------------------------------------------------------------
# 1. One packet, opened up
# --------------------------------------------------------------------------
def plot_packet_anatomy(l0, i: int):
    """What is inside packet i: byte layout, FDBAQ block parameters, the decoded echo."""
    h = l0.headers
    dec = l0.decode_packet(i)
    nq = int(h["nq"][i])
    s = dec["samples"]
    ends = np.concatenate([[0], dec["channel_end_bits"] // 8])
    parts = [("primary\nheader", 6), ("secondary\nheader", 62)] + [
        (name, int(ends[k + 1] - ends[k])) for k, name in enumerate(["IE", "IO", "QE", "QO"])]

    fig = plt.figure(figsize=(14, 9), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[0.7, 1, 1])
    ax = fig.add_subplot(gs[0, :])
    left = 0
    for (name, n), c in zip(parts, CH_COLORS):
        ax.barh(0, n, left=left, color=c, edgecolor="white")
        if n > 0.04 * dec["bytes_available"]:
            ax.text(left + n / 2, 0, f"{name}\n{n} B", ha="center", va="center", color="white", fontsize=9)
        left += n
    ax.annotate("68 B of headers", xy=(HEADER_BYTES / 2, 0.4), xytext=(HEADER_BYTES * 2, 0.62),
                fontsize=9, arrowprops=dict(arrowstyle="->", color="0.4"))
    bits_per_value = 8 * dec["bytes_available"] / (4 * nq)
    ax.set(xlim=(0, left), yticks=[], xlabel="byte",
           title=f"Packet {i}: {int(h['packet_length'][i])} bytes = {nq} quads = {2*nq} complex samples, "
                 f"{BAQ_MODES.get(int(h['baq_mode'][i]), h['baq_mode'][i])}, "
                 f"{bits_per_value:.2f} bits per I or Q value (vs 10 uncompressed)")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    ax = fig.add_subplot(gs[1, 0])
    blocks = np.arange(dec["brc"].size)
    ax.bar(blocks, dec["brc"], width=1.0, color=BLUE, alpha=0.6, label="BRC (bit rate code)")
    ax.set(xlabel=f"block of {FDBAQ_BLOCK} quads (= {2*FDBAQ_BLOCK} samples) along range",
           ylabel="BRC  (0 = 4 levels ... 4 = 16 levels)", ylim=(0, 5),
           title="FDBAQ parameters chosen on board for each block")
    ax2 = ax.twinx()
    ax2.plot(blocks, dec["thidx"], color=ORANGE, lw=2, label="THIDX (signal level)")
    ax2.set_ylabel("THIDX", color=ORANGE)
    handles = [sum(x, []) for x in zip(ax.get_legend_handles_labels(), ax2.get_legend_handles_labels())]
    ax2.legend(*handles, loc="lower center", fontsize=8)

    ax = fig.add_subplot(gs[1, 1])
    mags = np.abs(np.concatenate([s.real, s.imag]))
    ax.hist(mags[mags > 0], bins=200, color=BLUE, log=True)
    ax.set(title="Decoded |I|, |Q| values: a discrete set of levels\n(sign x level(BRC, THIDX, mcode))",
           xlabel="|value|", ylabel="count")

    ax = fig.add_subplot(gs[2, 0])
    n = np.arange(s.size)
    ax.plot(n, s.real, lw=0.4, color=BLUE, label="I")
    ax.plot(n, s.imag, lw=0.4, color=ORANGE, alpha=0.8, label="Q")
    ax.set(title="The decoded echo: looks like noise (the ground answers with many overlapping chirps)",
           xlabel="range sample", ylabel="amplitude")
    ax.legend(loc="upper right")

    ax = fig.add_subplot(gs[2, 1])
    v = np.concatenate([s.real, s.imag])
    sd = v.std()
    ax.hist(v, bins=101, density=True, color=BLUE, alpha=0.7, label="I and Q values")
    x = np.linspace(-4 * sd, 4 * sd, 300)
    ax.plot(x, np.exp(-x**2 / (2 * sd**2)) / (sd * np.sqrt(2 * np.pi)), color=ORANGE, lw=2,
            label=f"Gaussian, sigma = {sd:.1f}")
    ax.set(title="I/Q distribution: ~Gaussian, which is what (FD)BAQ is designed for", xlabel="value")
    ax.legend()
    return fig


# --------------------------------------------------------------------------
# 2. Headers along the whole acquisition
# --------------------------------------------------------------------------
def plot_header_timeline(h: dict):
    """Every packet header, plotted against time: what the radar was doing."""
    t = h["time_s"] - h["time_s"][0]
    fig, axes = plt.subplots(4, 2, figsize=(14, 11), sharex=True, constrained_layout=True)
    ax = axes.ravel()

    st = h["signal_type"] + 0.0
    cal = h["ssb_flag"] == 1
    ax[0].scatter(t[~cal], st[~cal], s=3, color=BLUE, label="imaging / noise")
    ax[0].scatter(t[cal], st[cal], s=3, color=ORANGE, label="calibration (SSB flag)")
    used = np.unique(h["signal_type"])
    ax[0].set(yticks=used, yticklabels=[SIGNAL_TYPES.get(int(u), str(u)) for u in used],
              title="Signal type: noise and calibration pulses before/after the echoes")
    ax[0].legend(fontsize=8, markerscale=4)

    ax[1].plot(t, h["prf_hz"], ".", ms=2, color=BLUE)
    ax[1].set(title="PRF = 1 / PRI [Hz]")

    ax[2].plot(t, h["swst_s"] * 1e6, ".", ms=2, color=BLUE)
    nr = h["near_range_m"] / 1e3
    ax[2].set(title=f"SWST: when the receiver starts listening [us]\n"
                    f"(+ rank x PRI -> near range {nr.min():.1f} to {nr.max():.1f} km)")

    ax[3].plot(t, h["n_samples"], ".", ms=2, color=BLUE)
    ax[3].set(title="Complex samples per echo (2 x NQ)")

    ax[4].plot(t, h["bandwidth_hz"] / 1e6, ".", ms=2, color=BLUE, label="bandwidth [MHz]")
    ax[4].plot(t, h["txpl_s"] * 1e6, ".", ms=2, color=ORANGE, label="pulse length [us]")
    ax[4].set(title="Transmitted chirp")
    ax[4].legend(fontsize=8, markerscale=4)

    ax[5].plot(t, h["rx_gain_db"], ".", ms=2, color=BLUE)
    ax[5].set(title="Receiver gain [dB]")

    ax[6].plot(t, h["baq_mode"], ".", ms=2, color=BLUE)
    used = np.unique(h["baq_mode"])
    ax[6].set(yticks=used, yticklabels=[BAQ_MODES.get(int(u), str(u)) for u in used],
              title="Compression mode", xlabel="time since first packet [s]")

    miss = missing_packets(h)
    ax[7].plot(t, np.cumsum(miss), color=BLUE)
    ax[7].set(title=f"Missing packets (cumulative): {miss.sum()}", xlabel="time since first packet [s]")
    for a in ax:
        a.grid(alpha=0.3)
    return fig


def plot_bursts(l0):
    """IW, EW, WV: the radar jumps from beam to beam. What changes with each jump."""
    bursts = l0.bursts()
    h = l0.headers
    names = sorted({b.swath for b in bursts})
    colors = {n: plt.cm.viridis(0.12 + 0.7 * i / max(1, len(names) - 1)) for i, n in enumerate(names)}
    t0 = bursts[0].t_start
    mid = len(bursts) // 2
    zoom = bursts[max(0, mid - len(names)): mid + len(names) + 1]
    fig, ax = plt.subplots(2, 2, figsize=(14, 7.5), constrained_layout=True)
    ax = ax.ravel()
    for b in bursts:
        ax[0].barh(names.index(b.swath), b.t_stop - b.t_start, left=b.t_start - t0, height=0.6, color=colors[b.swath])
    ax[0].set(yticks=range(len(names)), yticklabels=names, xlabel="time [s]",
              title=f"{len(bursts)} bursts in the file: a burst = consecutive echoes of the same beam")
    for b in zoom:
        i = b.packets[::max(1, b.n_echoes // 200)]
        t = h["time_s"][i] - t0
        ax[1].plot(t, h["prf_hz"][i], ".", ms=3, color=colors[b.swath])
        ax[2].plot(t, h["near_range_m"][i] / 1e3, ".", ms=3, color=colors[b.swath])
        ax[3].plot(t, h["n_samples"][i], ".", ms=3, color=colors[b.swath])
    ax[1].set(title="PRF [Hz] (zoom on a few bursts)", xlabel="time [s]")
    ax[2].set(title="Near range [km]: each beam looks further", xlabel="time [s]")
    ax[3].set(title="Samples per echo", xlabel="time [s]")
    for n in names:
        ax[1].plot([], [], "o", color=colors[n], label=n)
    ax[1].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle(f"Mode {l0.mode}: one antenna, {len(names)} beams, one after the other")
    return fig


# --------------------------------------------------------------------------
# 3. FDBAQ maps: the compression already "sees" the scene
# --------------------------------------------------------------------------
def plot_fdbaq_maps(raw):
    """BRC and THIDX of every block of every echo. THIDX follows the signal
    power, so this map is a (very blurred, unfocused) first view of the scene."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True,
                           gridspec_kw={"width_ratios": [1, 1, 0.5]})
    ext = [0, raw.brc.shape[1], raw.azimuth_time()[-1], 0]
    cmap = ListedColormap(plt.cm.viridis(np.linspace(0, 1, 5)))
    im = ax[0].imshow(raw.brc, aspect="auto", cmap=cmap, norm=BoundaryNorm(np.arange(-0.5, 5), 5),
                      extent=ext, interpolation="nearest")
    fig.colorbar(im, ax=ax[0], ticks=range(5), label="BRC")
    ax[0].set(title="Bit rate code per block\n(more bits where the signal is busy)",
              xlabel=f"range block ({2*FDBAQ_BLOCK} samples)", ylabel="azimuth time [s]")
    im = ax[1].imshow(raw.thidx, aspect="auto", cmap="gray", extent=ext, interpolation="nearest")
    fig.colorbar(im, ax=ax[1], label="THIDX")
    ax[1].set(title="Threshold index per block\n(~ local signal level)", xlabel=f"range block")
    counts = np.bincount(raw.brc.ravel(), minlength=5)
    ax[2].bar(range(5), counts / counts.sum() * 100, color=cmap.colors)
    ax[2].set(title="How often each BRC is used", xlabel="BRC", ylabel="% of blocks")
    return fig


# --------------------------------------------------------------------------
# 4. The raw echo matrix
# --------------------------------------------------------------------------
def plot_raw(raw, max_px=1200, zoom=256):
    """Amplitude (block averaged, dB) and phase of the raw matrix, plus a zoom."""
    d = raw.data
    p, fa, fr = block_power(d, max_px)
    ext = _extent(raw)
    fig, ax = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    im = ax[0].imshow(10 * np.log10(p / p.max() + 1e-12), cmap="gray", vmin=-25, vmax=0,
                      aspect="auto", extent=ext)
    fig.colorbar(im, ax=ax[0], label="dB")
    ax[0].set(title=f"Raw echoes, amplitude ({fa}x{fr} block average)\nunfocused: every target is smeared over km",
              xlabel="slant range [km]", ylabel="azimuth time [s]")
    ia, ir = d.shape[0] // 2, d.shape[1] // 2
    chip = d[ia - zoom // 2: ia + zoom // 2, ir - zoom // 2: ir + zoom // 2]
    im = ax[1].imshow(_db(chip, -30), cmap="gray", aspect="auto", interpolation="nearest")
    fig.colorbar(im, ax=ax[1], label="dB")
    ax[1].set(title=f"Zoom {zoom}x{zoom} samples at full resolution", xlabel="range sample", ylabel="echo")
    im = ax[2].imshow(np.angle(chip), cmap=PHASE_CMAP, vmin=-np.pi, vmax=np.pi, aspect="auto",
                      interpolation="nearest")
    fig.colorbar(im, ax=ax[2], label="rad")
    ax[2].set(title="Phase of the zoom\n(one point target: its 2-D chirp; a real scene: random-looking)",
              xlabel="range sample", ylabel="echo")
    return fig


def doppler_centroid(data: np.ndarray, prf: float) -> float:
    """Average phase change from one pulse to the next -> Doppler centroid
    (fractional part only, i.e. modulo the PRF). 'Correlation Doppler estimator'."""
    acc = np.sum(data[1:] * np.conj(data[:-1]))
    return float(prf * np.angle(acc) / (2 * np.pi))


def plot_spectra(raw, max_lines=1024):
    """Range spectrum (shows the chirp bandwidth inside the sampling band) and
    azimuth spectrum (shows the antenna pattern, centred on the Doppler centroid)."""
    d = raw.data
    p = raw.params
    step = max(1, d.shape[0] // max_lines)
    sub = d[::step]
    S_r = np.mean(np.abs(np.fft.fft(sub, axis=1)) ** 2, axis=0)
    f_r = np.fft.fftfreq(d.shape[1], 1 / p.fs)
    cols = slice(None, None, max(1, d.shape[1] // 2048))
    blk = d[: min(d.shape[0], 4096), cols]
    S_a = np.mean(np.abs(np.fft.fft(blk, axis=0)) ** 2, axis=1)
    f_a = np.fft.fftfreq(blk.shape[0], 1 / p.prf)
    fdc = doppler_centroid(blk, p.prf)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2), constrained_layout=True)
    o = np.argsort(f_r)
    ax[0].plot(f_r[o] / 1e6, 10 * np.log10(S_r[o] / S_r.max()), lw=0.8, color=BLUE)
    for s in (-1, 1):
        ax[0].axvline(s * p.bandwidth / 2e6, color=ORANGE, ls="--", lw=1)
    ax[0].set(title=f"Range spectrum: chirp bandwidth {p.bandwidth/1e6:.1f} MHz (dashed)\n"
                    f"inside fs = {p.fs/1e6:.1f} MHz", xlabel="range frequency [MHz]", ylabel="dB")
    o = np.argsort(f_a)
    ax[1].plot(f_a[o], 10 * np.log10(S_a[o] / S_a.max()), lw=0.8, color=BLUE)
    ax[1].axvline(fdc, color=ORANGE, ls="--", lw=1.5, label=f"Doppler centroid ~ {fdc:.0f} Hz")
    ax[1].set(title=f"Azimuth spectrum: the antenna pattern, seen in Doppler\nPRF = {p.prf:.0f} Hz",
              xlabel="Doppler frequency [Hz]", ylabel="dB")
    ax[1].legend(fontsize=8)
    v_i, v_q = sub.real.ravel(), sub.imag.ravel()
    ax[2].hist(v_i, bins=121, histtype="step", density=True, log=True, color=BLUE, label=f"I  std {v_i.std():.1f}")
    ax[2].hist(v_q, bins=121, histtype="step", density=True, log=True, color=ORANGE, label=f"Q  std {v_q.std():.1f}")
    ax[2].set(title=f"I/Q balance: means {v_i.mean():.2f} / {v_q.mean():.2f}", xlabel="value")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    return fig


# --------------------------------------------------------------------------
# 5. The transmitted pulse, rebuilt from the headers
# --------------------------------------------------------------------------
def plot_replica(h: dict, i: int = 0):
    from .reader import replica_chirp
    rep = replica_chirp(h, i)
    fs = h["fs_hz"][i]
    t = np.arange(rep.size) / fs * 1e6
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.4), constrained_layout=True)
    ax[0].plot(t, rep.real, lw=0.6, color=BLUE)
    ax[0].set(title=f"Replica from headers, real part ({rep.size} samples)", xlabel="time [us]")
    f_inst = (h["txpsf_hz"][i] + h["txprr_hz_per_s"][i] * t * 1e-6) / 1e6
    ax[1].plot(t, f_inst, lw=2, color=BLUE)
    ax[1].set(title=f"Instantaneous frequency: TXPSF + TXPRR t\nrate {h['txprr_hz_per_s'][i]:.3e} Hz/s",
              xlabel="time [us]", ylabel="MHz")
    n = 1 << int(np.ceil(np.log2(rep.size * 4)))
    S = np.fft.fftshift(np.fft.fft(rep, n))
    f = np.fft.fftshift(np.fft.fftfreq(n, 1 / fs)) / 1e6
    ax[2].plot(f, 20 * np.log10(np.abs(S) / np.abs(S).max() + 1e-9), lw=1, color=BLUE)
    ax[2].set(title=f"Spectrum: {h['bandwidth_hz'][i]/1e6:.1f} MHz wide", xlabel="MHz", ylabel="dB", ylim=(-40, 3))
    for a in ax:
        a.grid(alpha=0.3)
    return fig


def plot_range_compression_preview(raw, rc, max_px=1200):
    """Raw vs range-compressed (with the header replica): bright targets
    become sharp in range but stay smeared in azimuth -> azimuth focusing next."""
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5), constrained_layout=True, sharex=True, sharey=True)
    ext = _extent(raw)
    for a, d, title in ((ax[0], raw.data, "Raw echoes"),
                        (ax[1], rc, "After range compression with the header replica")):
        p, fa, fr = block_power(d, max_px)
        im = a.imshow(10 * np.log10(p / np.percentile(p, 99.5) + 1e-12), cmap="gray", vmin=-25, vmax=0,
                      aspect="auto", extent=ext)
        a.set(title=title, xlabel="slant range [km]")
    ax[0].set_ylabel("azimuth time [s]")
    fig.colorbar(im, ax=ax, label="dB")
    return fig
