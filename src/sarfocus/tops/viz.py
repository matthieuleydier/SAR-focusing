"""Plots for every step of the IW / EW focusing (same conventions as stripmap/viz.py)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from ..colors import PHASE_CMAP
from ..stripmap.viz import BLUE, GREY, ORANGE, db, show_power
from . import focus

WGS84_MEAN = 6371.0e3


def save_figure(fig, path, dpi=110):
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def swath_colors(names):
    """Near to far range: an ordered scale, dark to light."""
    return {n: plt.cm.viridis(0.12 + 0.7 * i / max(1, len(names) - 1)) for i, n in enumerate(sorted(names))}


def spectrogram(x: np.ndarray, rate: float, n_win: int = 64, step: int = 16, max_cols: int = 128):
    """Power as a function of (time, Doppler), averaged over the columns."""
    x = x[:, ::max(1, x.shape[1] // max_cols)]
    w = np.hanning(n_win)[:, None]
    starts = np.arange(0, x.shape[0] - n_win, step)
    out = np.array([np.mean(np.abs(np.fft.fftshift(np.fft.fft(x[a:a + n_win] * w, axis=0), axes=0)) ** 2, axis=1)
                    for a in starts])
    return out, (starts + n_win / 2) / rate


# ----------------------------------------------------------------------------- step 0
def plot_scan(mode, every, chosen, prepared, orb):
    """How the beam moves: from one sub-swath to the next, and inside each burst."""
    names = sorted({b.swath for b in every})
    col = swath_colors(names)
    t0 = chosen[0].t_start
    ids = {(b.swath, b.number) for b in chosen}
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.6), constrained_layout=True)

    # (a) which beam is on, against time
    near = [b for b in every if chosen[0].t_start - 6 <= b.t_start <= chosen[-1].t_stop + 6]
    for b in near:
        y = names.index(b.swath)
        on = (b.swath, b.number) in ids
        ax[0].barh(y, b.t_stop - b.t_start, left=b.t_start - t0, height=0.62, color=col[b.swath],
                   alpha=1 if on else 0.25)
        ax[0].text((b.t_start + b.t_stop) / 2 - t0, y, str(b.number), ha="center", va="center", fontsize=8,
                   color="white" if on else "0.2")
    ax[0].set(yticks=range(len(names)), yticklabels=names, xlabel="time [s]",
              title=f"One beam, {len(names)} sub-swaths: they take turns\n(number = burst, solid = focused here)")
    ax[0].grid(axis="x", alpha=0.3)

    # (b) time of the pulses -> ground seen by the beam
    name = names[0] if names[0] in prepared else next(iter(prepared))
    for p in prepared[name]:
        g = p.geom
        km = p.geo.v_ground.mean() / 1e3
        ref = p.line0 * g.line_step                                       # time of t = 0, from the first echo
        t = np.linspace(g.t_first, g.t_first + g.duration, 50)
        ka = np.median(np.abs(g.ka()))
        centre = t + (g.f0 + g.ks * t) / ka
        half = g.beam_band / np.median(g.alpha()) / ka / 2 * np.median(g.alpha())
        ax[1].fill_between(t + ref, (centre - half + ref) * km, (centre + half + ref) * km,
                           color=col[name], alpha=0.35, lw=0)
        ax[1].plot(t + ref, (centre + ref) * km, color=col[name], lw=2.5)
    lim = np.array(ax[1].get_xlim())
    ax[1].plot(lim, lim * km, color=GREY, ls="--", lw=1)
    ax[1].annotate("fixed beam (Stripmap)", (lim[1], lim[1] * km), xytext=(-4, -40), textcoords="offset points",
                   ha="right", fontsize=8, color=GREY)
    ax[1].set(xlabel="time of the pulse [s]", ylabel="ground position along track [km]",
              title=f"{name}: the beam rotates backward to forward,\nso a burst sees "
                    f"{np.median(prepared[name][0].geom.alpha()):.1f}x more ground than a fixed beam")
    ax[1].grid(alpha=0.3)

    # (c) the ground covered
    for n, ps in prepared.items():
        for p in ps:
            v = p.valid_lines()
            r = p.geom.ranges()[[0, -1]] / 1e3
            y = np.array(v) * p.geom.line_step * p.geo.v_ground.mean() / 1e3
            ax[2].add_patch(Polygon([(r[0], y[0]), (r[1], y[0]), (r[1], y[1]), (r[0], y[1])],
                                    facecolor=col[n], alpha=0.35, edgecolor=col[n], lw=1.5))
            ax[2].text(r.mean(), y.mean(), f"{n}\n#{p.burst.number}", ha="center", va="center", fontsize=8)
    ax[2].autoscale_view()
    ax[2].invert_yaxis()
    ax[2].set(xlabel="slant range [km]", ylabel="along track [km]",
              title="Ground covered by each burst\n(darker = overlaps, used for the stitching)")
    fig.suptitle(f"Step 0 - {mode.name} ({mode.key}): how the acquisition is organised")
    return fig


# ----------------------------------------------------------------------------- step 1
def plot_mode_geometry(prepared):
    col = swath_colors(prepared)
    fig, ax = plt.subplots(1, 4, figsize=(17, 4), constrained_layout=True)
    for n, ps in prepared.items():
        p = ps[len(ps) // 2]
        g, r = p.geom, p.geo.slant_range / 1e3
        rg = g.ranges() / 1e3
        s = slice(None, None, max(1, rg.size // 200))
        ax[0].plot(r, p.geo.incidence_deg, color=col[n], lw=3)
        ax[1].plot(r, p.geo.v_eff, color=col[n], lw=3)
        ax[2].plot(rg[s], g.ka()[s], color=col[n], lw=3)
        ax[3].plot(rg[s], g.alpha()[s], color=col[n], lw=3)
        for a, y in ((ax[0], p.geo.incidence_deg), (ax[3], g.alpha())):
            a.annotate(n, (r.mean(), np.median(y)), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9)
    ax[0].set(title="Incidence angle", ylabel="deg")
    ax[1].set(title="Effective velocity Vr", ylabel="m/s")
    ax[2].set(title="Doppler slope of a target, ka = -2 Vr² / (λ R)", ylabel="Hz/s")
    ax[3].set(title="alpha = 1 - ks / ka:\ncoverage gained = resolution lost", ylabel="alpha")
    ax[3].margins(y=0.2)
    ax[0].margins(y=0.2)
    for a in ax:
        a.set_xlabel("slant range [km]")
        a.grid(alpha=0.3)
    fig.suptitle("Step 1 - geometry of each sub-swath, from the orbit")
    return fig


# ----------------------------------------------------------------------------- step 3
def plot_steering(prepared):
    """Measured Doppler inside a burst against the one expected from the beam rotation."""
    n = len(prepared)
    fig, axes = plt.subplots(2, n, figsize=(max(9, 4.6 * n), 7.2), constrained_layout=True, squeeze=False,
                             sharex="col")
    for k, (name, p) in enumerate(prepared.items()):
        c = p.check
        t = np.linspace(p.geom.t_first, p.geom.t_first + p.geom.duration, 2000)
        line = c.fdc + c.ks_nominal * t
        fold = np.mod(line + c.prf / 2, c.prf) - c.prf / 2
        fold[1:][np.abs(np.diff(fold)) > c.prf / 2] = np.nan
        a = axes[0, k]
        a.plot(t, fold, color=GREY, lw=1.2, label="expected, folded")
        a.plot(c.t, c.folded, "o", color=BLUE, ms=5, label="measured")
        a.axhline(c.prf / 2, color="0.8", lw=1)
        a.axhline(-c.prf / 2, color="0.8", lw=1)
        a.set(title=f"{name}: what the data shows\nDoppler modulo the PRF ({c.prf:.0f} Hz)")
        b = axes[1, k]
        b.axhspan(-c.prf / 2, c.prf / 2, color="0.92", zorder=0)
        b.plot(t, line, color=GREY, lw=1.2, label="nominal beam rotation")
        b.plot(c.t, c.unfolded, "o", color=ORANGE, ms=5, label="measured, unfolded")
        b.set(title=f"unfolded: {c.ks_nominal:.0f} Hz/s expected,\n{c.ks_measured:.0f} Hz/s measured "
                    f"({100 * c.error:+.1f} %)", xlabel="time from mid-burst [s]")
        b.text(t[0], c.prf / 2, " one PRF", fontsize=8, color=GREY, va="bottom")
        for x in (a, b):
            x.grid(alpha=0.3)
    axes[0, 0].set_ylabel("Doppler [Hz]")
    axes[1, 0].set_ylabel("Doppler [Hz]")
    axes[0, 0].legend(fontsize=8, loc="lower right")
    axes[1, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Step 3 - the beam rotates: its Doppler sweeps several PRFs in one burst")
    return fig


# ----------------------------------------------------------------------------- steps 4 and 7
def plot_unfolding(st, g, cols):
    """The two unfoldings: Doppler in the raw burst, time in the focused burst."""
    fig, ax = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
    ax = ax.ravel()
    t = g.t_first + np.arange(g.n_az) / g.prf
    rc = st["range_compressed"]

    def show_tf(a, x, rate, title, f_shift=0.0):
        p, tt = spectrogram(x, rate, n_win=64 if rate < 1.5 * g.prf else 256, step=8 if rate < 1.5 * g.prf else 32)
        d = db(p)
        a.imshow(d, aspect="auto", cmap="magma", vmin=np.percentile(d, 99.5) - 22, vmax=np.percentile(d, 99.5),
                 extent=[-rate / 2 + f_shift, rate / 2 + f_shift, g.t_first + tt[-1], g.t_first + tt[0]])
        a.set(title=title, xlabel="Doppler [Hz]", ylabel="time in the burst [s]")

    show_tf(ax[0], rc, g.prf, "Range-compressed burst: the beam's Doppler\nruns out of the PRF and comes back: folded")
    flat = rc * np.exp(-1j * np.pi * (g.ks * t**2 + 2 * g.f0 * t))[:, None]
    show_tf(ax[1], flat, g.prf, "Deramped: the beam stands still\n(this spectrum is the antenna pattern)")
    for s in (-1, 1):
        ax[1].axvline(s * g.beam_band / 2, color="white", ls="--", lw=1)
    ax[1].text(g.beam_band / 2, t[-1], "processed ", color="white", fontsize=8, ha="right", va="bottom")
    centre = g.f0 + g.ks * (g.t_first + g.duration / 2)
    tu = np.arange(g.n_up) / g.prf_up
    y = np.fft.ifft(st["unfolded"], axis=0) * np.exp(-2j * np.pi * centre * tu)[:, None]
    show_tf(ax[2], y, g.prf_up, f"Zero-padded and reramped: the true Doppler,\nnow sampled at "
                                f"{g.prf_up:.0f} Hz ({g.n_up / g.n_az:.1f} x PRF)", centre)
    ax[2].plot(g.f0 + g.ks * t, t, color="white", lw=1, ls="--")
    ax[2].set(xlim=(centre - g.prf_up / 2, centre + g.prf_up / 2), ylim=ax[0].get_ylim())

    # the same story for the image, in time
    a = ax[3]
    tt = np.array([g.t_first, g.t_first + g.duration])
    f = g.f0 + g.ks * tt
    kt = g.ks / np.median(g.alpha())
    ka = np.median(g.ka())
    t_img = tt - f / ka
    a.plot(f, tt, color=BLUE, lw=5, solid_capstyle="butt", label=f"raw burst: slope ks = {g.ks:.0f} Hz/s")
    a.plot(g.f0 / np.median(g.alpha()) + kt * t_img, t_img, color=ORANGE, lw=5, solid_capstyle="butt",
           label=f"focused: slope kt = {kt:.0f} Hz/s")
    for tk in np.linspace(tt[0], tt[1], 5):
        fk = g.f0 + g.ks * tk
        a.annotate("", xy=(fk, tk - fk / ka), xytext=(fk, tk), arrowprops=dict(arrowstyle="->", color=GREY, lw=1))
    a.axhspan(tt[0], tt[1], color="0.93", zorder=0)
    a.text(a.get_xlim()[0], tt[0], " duration of the burst", fontsize=8, color=GREY, va="bottom")
    a.invert_yaxis()
    a.legend(fontsize=8, loc="lower left")
    a.set(title="Focusing moves each target to its closest approach\n(arrows): the image is longer than the burst",
          xlabel="Doppler [Hz]", ylabel="time [s]")
    r = g.ranges(cols) / 1e3
    fold = np.abs(st["folded"]) ** 2
    show_power(ax[4], focus_rows(fold, 700), [r[0], r[-1], g.duration, 0],
               f"Plain inverse FFT: {g.duration:.2f} s of time axis,\nthe image is folded on itself and blurred")
    ln = g.lines() * g.line_step
    show_power(ax[5], focus_rows(np.abs(st["image"]) ** 2, 700), [r[0], r[-1], ln[-1], ln[0]],
               f"With the chirp identity: {ln[-1] - ln[0]:.1f} s of image,\nevery target at its place")
    for a in ax[4:]:
        a.set(xlabel="slant range [km]", ylabel="time [s]")
    fig.suptitle("Steps 4 and 7 - TOPS folds the Doppler of the data (top) and the time of the image (bottom)")
    return fig


def focus_rows(p, max_rows):
    k = max(1, p.shape[0] // max_rows)
    n = p.shape[0] // k
    return p[:n * k].reshape(n, k, -1).mean(axis=1)


# ----------------------------------------------------------------------------- one burst, one target
def plot_burst_pipeline(st, g, cols, lines, burst):
    """Quick looks of one burst (256 columns) after each step."""
    r = g.ranges(cols) / 1e3
    f = focus.doppler_bins(g)
    o = np.argsort(f)
    t_ext = [r[0], r[-1], g.t_first + g.duration, g.t_first]
    f_ext = [r[0], r[-1], f.max(), f.min()]
    ln = lines * g.line_step
    items = [("raw", "Raw echoes", t_ext, None), ("range_compressed", "Step 2: range compressed", t_ext, None),
             ("unfolded", "Step 4: azimuth spectrum,\nDoppler unfolded", f_ext, o),
             ("rcmc", "Step 5: after RCMC", f_ext, o), ("image", "Steps 6-7: focused burst", [r[0], r[-1], ln[-1], ln[0]], None)]
    fig, ax = plt.subplots(1, 5, figsize=(18, 6.5), constrained_layout=True)
    for a, (key, title, ext, order) in zip(ax, items):
        p = np.abs(st[key] if order is None else st[key][order]) ** 2
        show_power(a, focus_rows(p, 800), ext, title)
        a.set(xlabel="slant range [km]", ylabel="Doppler [Hz]" if order is not None else "azimuth time [s]")
    fig.suptitle(f"One burst through every step: {burst.swath} #{burst.number} (note the vertical scales: "
                 f"{g.duration:.2f} s of pulses give {ln[-1] - ln[0]:.1f} s of image)")
    return fig


def plot_target(st, g, cols, lines, taper):
    """The brightest point of the burst: migration curve, focused spot, azimuth cut."""
    img = st["image"]
    m = 40
    i, j = np.unravel_index(np.argmax(np.abs(img[m:-m, m:-m])), img[m:-m, m:-m].shape)
    i, j = i + m, j + m
    f = focus.doppler_bins(g)
    r = g.ranges(cols)
    alpha = float(g.alpha(cols)[j])
    t0 = lines[i] * g.line_step
    fc = float(g.image_doppler(t0, cols)[j])                         # Doppler at which this target was seen
    near = np.flatnonzero(np.abs(f - fc) < 0.75 * g.target_band)
    near = near[np.argsort(f[near])]
    cs = slice(max(0, j - 40), min(img.shape[1], j + 90))
    ext = [r[cs][0] / 1e3, r[cs][-1] / 1e3, f[near[-1]], f[near[0]]]
    fig, ax = plt.subplots(1, 5, figsize=(19, 4.8), constrained_layout=True)
    show_power(ax[0], np.abs(st["unfolded"][near][:, cs]) ** 2, ext,
               "Before RCMC: seen from far ahead or\nbehind, the target is too far")
    D = focus.migration_factor(f[near], g.wavelength, g.v_eff[cols][j])
    ax[0].plot(r[j] / D / 1e3, f[near], color=ORANGE, lw=1.2, ls="--", label="predicted")
    ax[0].axvline(r[j] / 1e3, color="white", lw=0.8, ls=":")
    ax[0].legend(fontsize=8, labelcolor="white", frameon=False)
    ax[0].set_xlim(ext[0], ext[1])
    show_power(ax[1], np.abs(st["rcmc"][near][:, cs]) ** 2, ext, "After RCMC: at its own range")
    ax[1].axvline(r[j] / 1e3, color="white", lw=0.8, ls=":")
    zi, zj = slice(i - 16, i + 17), slice(j - 24, j + 25)
    z = img[zi, zj]
    zext = [r[zj][0] / 1e3, r[zj][-1] / 1e3, lines[zi][-1] * g.line_step, lines[zi][0] * g.line_step]
    show_power(ax[2], np.abs(z) ** 2, zext, "Focused: amplitude", lo=5)
    t = (lines[zi] * g.line_step)[:, None]
    kt = g.ks / alpha
    still = z * np.exp(-1j * np.pi * kt * (t - t0) ** 2 - 2j * np.pi * fc * (t - t0))
    ax[3].imshow(np.angle(still), cmap=PHASE_CMAP, vmin=-np.pi, vmax=np.pi, extent=zext, aspect="auto",
                 interpolation="nearest")
    ax[3].set_title("Focused: phase, after removing the\nTOPS ramp (slope kt)")
    # azimuth cut, interpolated 16 times
    n = z.shape[0]
    F = np.fft.fftshift(np.fft.fft(still[:, z.shape[1] // 2]))
    big = np.zeros(16 * n, complex)
    big[8 * n - n // 2:8 * n - n // 2 + n] = F
    cut = np.abs(np.fft.ifft(np.fft.ifftshift(big))) ** 2
    x = (np.arange(16 * n) / 16 - 16) * g.line_step * 1e3
    ax[4].plot(x, db(cut), color=BLUE, lw=2, label="measured")
    u = np.linspace(-0.5, 0.5, 801)
    beam = 2 * g.v_eff[cols][j] / 12.3                               # first null of the 12.3 m antenna [Hz]
    w = (taper + (1 - taper) * np.cos(2 * np.pi * u)) * np.sinc(u * g.beam_band / beam) ** 2
    th = np.abs(np.exp(2j * np.pi * np.outer(x * 1e-3, u * g.target_band)) @ w) ** 2
    ax[4].plot(x + x[np.argmax(cut)], db(th), color=GREY, lw=1.2, ls="--",
               label=f"theory, {g.target_band:.0f} Hz of Doppler")
    ax[4].set(ylim=(-45, 2), xlim=(-25, 25), xlabel="azimuth time from the target [ms]", ylabel="dB",
              title=f"Azimuth cut: 3 dB width {width_3db(cut) / 16 * g.line_step * 6800:.0f} m\n(Stripmap: ~5 m)")
    ax[4].legend(fontsize=8, loc="lower center")
    ax[4].grid(alpha=0.3)
    for a in ax[:2]:
        a.set(xlabel="slant range [km]", ylabel="Doppler [Hz]")
    for a in ax[2:4]:
        a.set(xlabel="slant range [km]", ylabel="azimuth time [s]")
    fig.suptitle(f"One bright point, seen {t0:+.2f} s from mid-burst, at a Doppler of {fc:.0f} Hz")
    return fig


def width_3db(cut) -> int:
    k = int(np.argmax(cut))
    a = b = k
    while a > 0 and cut[a] > cut[k] / 2:
        a -= 1
    while b < cut.size - 1 and cut[b] > cut[k] / 2:
        b += 1
    return b - a - 1


# ----------------------------------------------------------------------------- steps 8 and 9
def plot_stitching(slc, prepared, pol):
    """The bursts of one sub-swath side by side, then assembled."""
    step = prepared[0].geom.line_step
    first = prepared[0].lines[0]
    v = np.median(prepared[0].geo.v_ground) * step / 1e3                # km per line
    p = np.abs(slc.data) ** 2
    la, lr = max(1, p.shape[0] // 1200), max(1, p.shape[1] // 700)
    nr, nc = p.shape[0] // la, p.shape[1] // lr
    ml = p[:nr * la, :nc * lr].reshape(nr, la, nc, lr).mean(axis=(1, 3))
    r = slc.slant_ranges() / 1e3
    ext = [r[0], r[-1], p.shape[0] * v, 0]
    fig, ax = plt.subplots(1, 2, figsize=(12, 9), constrained_layout=True, sharey=True,
                           gridspec_kw={"width_ratios": [1, 1]})
    d = db(ml)
    vmin, vmax = np.percentile(d, [3, 99.6])
    for k, b in enumerate(prepared):
        a0, a1 = (x - first for x in b.lines)
        x0 = 0 if k % 2 == 0 else 1.05
        sl = slice(a0 // la, max(a0 // la + 1, a1 // la))
        ax[0].imshow(d[sl], cmap="gray", vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest",
                     extent=[x0, x0 + 1, a1 * v, a0 * v])
        va, vb = (x - first for x in b.valid_lines())
        ax[0].plot([x0 + 0.5, x0 + 0.5], [va * v, vb * v], color=ORANGE, lw=2)
        ax[0].text(x0 + 0.52, (a0 + a1) / 2 * v, f"burst {b.burst.number}", color="white", fontsize=10,
                   bbox=dict(fc="0.2", ec="none", alpha=0.7))
    ax[0].set(xlim=(-0.03, 2.08), ylim=(ext[2], 0), xticks=[], ylabel="azimuth [km]",
              title="Each burst fills its own lines\n(orange: all the ground it can see, overlaps included)")
    ax[1].imshow(d, cmap="gray", vmin=vmin, vmax=vmax, aspect="auto", extent=ext, interpolation="nearest")
    for b in prepared[1:]:
        ax[1].annotate("", xy=(r[0], (b.lines[0] - first) * v), xytext=(-12, 0), textcoords="offset points",
                       arrowprops=dict(arrowstyle="-|>", color=ORANGE))
    ax[1].set(xlabel="slant range [km]", title="Stitched (arrows: the seams)")
    fig.suptitle(f"Step 8 - {slc.meta['swath']} {pol.upper()}: from bursts to a continuous strip")
    return fig


def ground_view(slc, geo, orb=None) -> dict:
    """Averaged power of a sub-swath + its position on the ground, for the merged view."""
    p = np.abs(slc.data) ** 2
    la, lr = max(1, p.shape[0] // 2500), max(1, p.shape[1] // 2500)
    nr, nc = p.shape[0] // la, p.shape[1] // lr
    ml = p[:nr * la, :nc * lr].reshape(nr, la, nc, lr).mean(axis=(1, 3))
    # angle at the centre of the Earth between the satellite and the target = incidence - look angle
    ground = np.radians(geo.incidence_deg - geo.look_deg) * WGS84_MEAN
    r = slc.slant_ranges()[:nc * lr].reshape(nc, lr).mean(axis=1)
    t = slc.meta["azimuth_time_s"] + (np.arange(nr) + 0.5) * la / slc.meta["prf_hz"]
    return {"power": ml, "ground_m": np.interp(r, geo.slant_range, ground), "time_s": t,
            "v_ground": float(np.median(geo.v_ground)), "swath": slc.meta["swath"]}


def merge_views(views: dict, max_px: int = 1500):
    """Step 9: put the sub-swaths on one grid (ground range x along track, square pixels).
    Their gains differ (no radiometric calibration): each sub-swath is scaled to match the
    previous one where they overlap. Returns (power, extent_km, seams_km)."""
    vs = [views[n] for n in sorted(views)]
    g0, g1 = min(v["ground_m"][0] for v in vs), max(v["ground_m"][-1] for v in vs)
    t0, t1 = min(v["time_s"][0] for v in vs), max(v["time_s"][-1] for v in vs)
    vg = vs[0]["v_ground"]
    px = max((g1 - g0), (t1 - t0) * vg) / max_px
    px = max([px] + [2.5 * (v["time_s"][1] - v["time_s"][0]) * vg for v in vs] + [np.diff(v["ground_m"]).max() for v in vs])
    nr, nc = int((t1 - t0) * vg / px) + 1, int((g1 - g0) / px) + 1
    out, seams = np.full((nr, nc), np.nan), []
    for v in vs:
        i = ((v["time_s"] - t0) * vg / px).astype(int)
        j = ((v["ground_m"] - g0) / px).astype(int)
        idx = (i[:, None] * nc + j[None, :]).ravel()
        n = np.bincount(idx, minlength=nr * nc).reshape(nr, nc)
        s = np.bincount(idx, v["power"].ravel(), minlength=nr * nc).reshape(nr, nc)
        img = np.where(n > 0, s / np.maximum(n, 1), np.nan)
        img[img == 0] = np.nan
        both = np.isfinite(img) & np.isfinite(out)
        if both.sum() > 50:
            img *= np.nanmedian(out[both]) / np.nanmedian(img[both])
        elif np.isfinite(out).any():
            img *= np.nanmedian(out) / np.nanmedian(img)
        if np.isfinite(out).any():
            seams.append((v["ground_m"][0] - g0) / 1e3)
        out = np.where(np.isfinite(out), out, img)
    return out, [0, nc * px / 1e3, nr * px / 1e3, 0], seams


def _show_merged(a, p, ext, title):
    d = 10 * np.log10(p)
    ok = np.isfinite(d)
    vmin, vmax = np.percentile(d[ok], [2, 99.5])
    a.set_facecolor("0.93")                                          # where there is no data
    a.imshow(np.ma.masked_invalid(d), cmap="gray", vmin=max(vmin, vmax - 40), vmax=vmax, extent=ext, aspect="equal",
             interpolation="nearest")
    a.set(xlabel="ground range [km]", ylabel="along track [km]", title=title)


def _merged_size(ext):
    w, h = ext[1], ext[2]
    scale = min(13 / w, 9.5 / h)
    return max(5.5, w * scale + 1.5), max(4, h * scale + 1.2)


def plot_merged(views, mode, pol):
    p, ext, seams = merge_views(views)
    fig, a = plt.subplots(figsize=_merged_size(ext), constrained_layout=True)
    _show_merged(a, p, ext, f"Step 9 - {mode.key} {pol.upper()}: {len(views)} sub-swath(s) merged\n"
                            "amplitude [dB], ground geometry")
    edges = [0, *seams, ext[1]]
    for n, x0, x1 in zip(sorted(views), edges[:-1], edges[1:]):
        a.annotate(n, ((x0 + x1) / 2, 0), xytext=(0, -12), textcoords="offset points", ha="center", va="top",
                   fontsize=9, color="white", bbox=dict(fc="0.2", ec="none", alpha=0.7))
    for x in seams:
        a.annotate("", xy=(x, ext[2]), xytext=(0, -14), textcoords="offset points",
                   arrowprops=dict(arrowstyle="-|>", color=ORANGE))
    return fig


def plot_dual_pol(views, pols, mode):
    """The two polarisations and a colour composite."""
    m = {p: merge_views(views[p]) for p in pols}
    co = next((p for p in pols if p[0] == p[1]), pols[0])
    cross = next(p for p in pols if p != co)
    a, b, ext = m[co][0], m[cross][0], m[co][1]
    n = tuple(min(x, y) for x, y in zip(a.shape, b.shape))
    a, b = a[:n[0], :n[1]], b[:n[0], :n[1]]

    def stretch(p):
        d = 10 * np.log10(p)
        lo, hi = np.nanpercentile(d, [2, 98])
        return np.nan_to_num(np.clip((d - lo) / (hi - lo), 0, 1), nan=0.93)

    w, h = _merged_size(ext)
    fig, ax = plt.subplots(1, 3, figsize=(min(20, 2.4 * w), min(9, h)), constrained_layout=True)
    _show_merged(ax[0], a, ext, f"{co.upper()} (co-pol)")
    _show_merged(ax[1], b, ext, f"{cross.upper()} (cross-pol)")
    ax[2].imshow(np.dstack([stretch(a), stretch(b), stretch(a / b)]), extent=ext, aspect="equal",
                 interpolation="nearest")
    ax[2].set(title=f"R = {co.upper()}, G = {cross.upper()}, B = ratio", xlabel="ground range [km]")
    fig.suptitle(f"{mode.key}: dual polarisation")
    return fig
