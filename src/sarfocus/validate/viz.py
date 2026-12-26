"""One figure per question of the comparison. Ours is always blue, ESA's always orange."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from ..colors import PHASE_CMAP
from ..stripmap.viz import BLUE, GREY, ORANGE, show_power
from . import match

GRADES = {"ok": ("#1a7f37", "✓"), "watch": ("#9a6700", "~"), "bad": ("#cf222e", "✗")}
PHASE = dict(cmap=PHASE_CMAP, vmin=-np.pi, vmax=np.pi, interpolation="nearest")


def _ground_aspect(meta) -> float:
    """imshow aspect (pixel height / width) for square ground distances."""
    sin = np.sin(np.radians(np.mean(meta.get("incidence_deg", [35.0]))))
    return meta["azimuth_pixel_m"] / (meta["range_pixel_m"] / sin)


def plot_verdict(report):
    """Every check: value, and how far it is from the limits (log scale)."""
    checks = report["checks"]
    fig, ax = plt.subplots(figsize=(12, 1.5 + 0.55 * len(checks)), constrained_layout=True)
    for y, c in enumerate(checks):
        ok, watch = c["limits"]
        # position on a common axis: 0..1 good, 1..2 to watch, 2..3 wrong
        v = abs(c["value"])
        x = v / ok if v <= ok else 1 + np.log(v / ok) / np.log(watch / ok) if v <= watch else min(2.9, 2 + np.log10(v / watch))
        color, icon = GRADES[c["grade"]]
        ax.plot([0, 3], [y, y], color="0.9", lw=7, solid_capstyle="round", zorder=0)
        ax.plot(x, y, "o", ms=13, color=color)
        ax.text(x, y, icon, color="white", ha="center", va="center", fontsize=9, fontweight="bold")
        ax.text(-0.08, y, c["question"], ha="right", va="center", fontsize=11, fontweight="bold")
        ax.text(3.1, y, c["text"], va="center", fontsize=10)
        if c["grade"] != "ok":
            ax.text(3.1, y + 0.33, c["meaning"], va="center", fontsize=8, color=GREY)
    for x, word in ((0.5, "good"), (1.5, "to watch"), (2.5, "wrong")):
        ax.text(x, -0.8, word, ha="center", color=GREY)
    for x in (1, 2):
        ax.axvline(x, color="0.6", lw=1, ls=":")
    ax.set(xlim=(-1.1, 5.2), ylim=(len(checks) - 0.4, -1.1))
    ax.axis("off")
    fig.suptitle(f"Our {report['polarisation'].upper()} image against ESA's: every test at a glance", fontsize=13)
    return fig


def plot_position(s, report, meta, ranges, esa):
    """Step 2: shift of each patch."""
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    u = s.used
    km = np.interp(s.j, np.arange(ranges.size), ranges) / 1e3
    v = meta["azimuth_pixel_m"] * meta["prf_hz"]
    az, rg = -s.dp * esa.dt * v, -s.dq * esa.dr
    conv = report["time_convention_ms"] * 1e-3 * v
    im = ax[0].scatter(km[u], s.i[u] / meta["prf_hz"], c=s.coherence[u], cmap="Blues", vmin=0, vmax=1, s=45, edgecolor="0.4", lw=0.5)
    ax[0].plot(km[~u], s.i[~u] / meta["prf_hz"], "x", color=GREY, ms=5, label="not used (no match)")
    ax[0].invert_yaxis()
    ax[0].set(title="The patches, and how well they match", xlabel="slant range [km]", ylabel="azimuth time in our image [s]")
    if (~u).any():
        ax[0].legend(fontsize=8)
    fig.colorbar(im, ax=ax[0], label="coherence")
    for a, y, name, pixel in ((ax[1], az, "azimuth", meta["azimuth_pixel_m"]), (ax[2], rg, "range", meta["range_pixel_m"])):
        mid = np.median(y[u])
        a.axhspan(mid - pixel / 2, mid + pixel / 2, color="0.93", zorder=0, label=f"one pixel ({pixel:.1f} m)")
        a.plot(km[u], y[u], "o", ms=5, color=BLUE, alpha=0.7, label="measured, one dot per patch")
        a.set(title=f"{name.capitalize()}: ours - ESA = {mid:+.2f} m", xlabel="slant range [km]", ylabel="m")
        a.grid(alpha=0.3)
    ax[1].axhline(conv, color=ORANGE, lw=1.5, ls="--", label="expected: ESA dates its lines half\nan echo travel time earlier")
    ax[2].axhline(0, color=ORANGE, lw=1.5, ls="--", label="expected")
    for a in ax[1:]:
        lo, hi = a.get_ylim()
        a.set_ylim(lo, hi + 0.45 * (hi - lo))
        a.legend(fontsize=8, loc="upper right")
    fig.suptitle("Is every pixel in the right place? Flat dots = no distortion, distance to the dashed line = position error")
    return fig


def plot_images(c, meta):
    """Step 3: both images, their coherence, their phase difference."""
    fig, ax = plt.subplots(1, 4, figsize=(18, 6.5), constrained_layout=True, sharex=True, sharey=True)
    ext = [c.cols.start, c.cols.stop, c.rows.stop, c.rows.start]
    ga = _ground_aspect(meta)
    show_power(ax[0], c.power_ours, ext, "Ours")
    show_power(ax[1], c.power_esa, ext, "ESA's, on our pixels")
    im = ax[2].imshow(c.coherence, cmap="gray", vmin=0, vmax=1, extent=ext, interpolation="nearest")
    ax[2].set_title("Coherence: 1 = same speckle")
    fig.colorbar(im, ax=ax[2], shrink=0.6, location="bottom")
    im = ax[3].imshow(c.phase, extent=ext, **PHASE)
    ax[3].set_title("Phase difference: flat colour = same phase")
    fig.colorbar(im, ax=ax[3], shrink=0.6, location="bottom", label="rad")
    h_over_w = (c.rows.stop - c.rows.start) * ga / (c.cols.stop - c.cols.start)
    for a in ax:
        a.set(aspect=ga if 0.25 < h_over_w < 4 else "auto", xlabel="our column")
    ax[0].set_ylabel("our line")
    fig.suptitle("The interferogram between two focusings of the same echoes. Noise is normal on dark, flat areas (water, shadow)")
    return fig


def plot_speckle(ours, esa, m, c, fdc, trend, meta, size: int = 72):
    """Single pixels, where the image is bright and coherent."""
    w = size // match.LOOKS + 1
    from scipy.ndimage import uniform_filter
    good = uniform_filter(c.coherence * np.minimum(1, c.power_esa / np.median(c.power_esa) / 2), w)
    h = w // 2 + 1
    inner = good[h:-h, h:-h]
    a, b = np.unravel_index(np.argmax(inner), inner.shape)
    i, j = c.rows.start + (a + h) * match.LOOKS - size // 2, c.cols.start + (b + h) * match.LOOKS - size // 2
    x = np.asarray(ours[i:i + size, j:j + size])
    y = match.esa_on_our_grid(esa, m, i, j, size, size, float(fdc[j + size // 2]))
    x = x * np.exp(-1j * trend["constant_rad"])
    fig, ax = plt.subplots(2, 3, figsize=(14, 9.5), constrained_layout=True)
    ext = [j, j + size, i + size, i]
    show_power(ax[0, 0], np.abs(x) ** 2, ext, "Ours, amplitude")
    show_power(ax[0, 1], np.abs(y) ** 2, ext, "ESA's, amplitude")
    a = ax[0, 2]
    u, v = np.abs(x).ravel() / np.sqrt(np.mean(np.abs(x) ** 2)), np.abs(y).ravel() / np.sqrt(np.mean(np.abs(y) ** 2))
    a.plot(v, u, ".", ms=3, color=BLUE, alpha=0.5)
    top = np.percentile(u, 99.8)
    a.plot([0, top], [0, top], color=GREY, lw=1)
    a.set(title="Same amplitude? One dot per pixel", xlabel="ESA's (mean power = 1)", ylabel="ours", xlim=(0, top), ylim=(0, top), aspect="equal")
    # the phase of a dark pixel is only noise: fade it
    lit = np.clip(np.minimum(np.abs(x) / np.percentile(np.abs(x), 85), np.abs(y) / np.percentile(np.abs(y), 85)), 0, 1)
    for k in ax[1]:
        k.set_facecolor("black")
    PH = dict(PHASE, alpha=lit)
    ax[1, 0].imshow(np.angle(x), extent=ext, aspect="auto", **PH)
    ax[1, 0].set_title("Ours, phase: looks like pure noise...")
    ax[1, 1].imshow(np.angle(y), extent=ext, aspect="auto", **PH)
    ax[1, 1].set_title("ESA's, phase: ...but it is the same noise")
    ax[1, 2].imshow(np.angle(x * np.conj(y)), extent=ext, aspect="auto", **PH)
    ax[1, 2].set_title("The difference")
    fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-np.pi, np.pi), PHASE_CMAP), ax=ax[1, 2], label="rad (dark pixels are faded)")
    fig.suptitle(f"Down to the single pixel ({size} x {size}; constant phase of {trend['constant_rad']:+.2f} rad removed)")
    return fig


def plot_filters(c, fp, dv, r_blocks, band_az, band_rg):
    """Step 4: the difference between the two focusing filters."""
    fig, ax = plt.subplots(2, 2, figsize=(14, 9.5), constrained_layout=True)
    z = c.cross.sum(axis=0)
    z = z * np.exp(-1j * np.angle(z.sum()))
    seen = np.where((np.abs(c.f_az)[:, None] < band_az / 2) & (np.abs(c.f_rg)[None] < band_rg / 2), np.angle(z), np.nan)
    im = ax[0, 0].imshow(seen, extent=[c.f_rg[0] / 1e6, c.f_rg[-1] / 1e6, c.f_az[-1], c.f_az[0]], aspect="auto", cmap="RdBu_r",
                         vmin=-1.5, vmax=1.5, interpolation="nearest")
    ax[0, 0].set(title="Phase difference of the filters: 0 everywhere = same focusing", xlabel="range frequency [MHz]",
                 ylabel="Doppler - centroid [Hz]")
    fig.colorbar(im, ax=ax[0, 0], label="rad")

    a = ax[0, 1]
    use = fp["in_az"]
    worst = int(np.argmax(np.abs(fp["az_quad"])))
    for k, cut in enumerate(fp["az_curves"]):
        ph = np.angle(cut * np.exp(-1j * np.angle(cut[use].sum())))
        a.plot(c.f_az[use], ph[use], color=BLUE if k == worst else "0.8", lw=2 if k == worst else 1, zorder=3 if k == worst else 1,
               label=f"at {r_blocks[k] / 1e3:.1f} km (the worst)" if k == worst else ("other ranges" if k == (worst == 0) else None))
    f = c.f_az[use]
    q = fp["az_quad"][worst]
    a.plot(f, q * (f**2 - np.mean(f**2)), color=ORANGE, lw=1.5, ls="--", zorder=4, label=f"parabola of a Vr error of {dv[worst]:+.2f} m/s")
    a.set(title="Along Doppler: a parabola = wrong Vr = blurred in azimuth", xlabel="Doppler - centroid [Hz]", ylabel="rad")
    lim = max(0.6, 1.3 * np.abs(a.get_ylim()).max())
    a.set_ylim(-lim, lim)
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    for a, axis, x, unit, band in ((ax[1, 0], 1, c.f_az, "Doppler - centroid [Hz]", band_az),
                                   (ax[1, 1], 0, c.f_rg / 1e6, "range frequency [MHz]", band_rg / 1e6)):
        for s, col, name in ((c.spec_ours, BLUE, "ours"), (c.spec_esa, ORANGE, "ESA's")):
            p = s.sum(axis=axis)
            a.plot(x, 10 * np.log10(p / p.max() + 1e-6), color=col, lw=2, label=name)
        a.axvspan(-band / 2, band / 2, color="0.95", zorder=0, label="band kept by ESA")
        a.set(title="Power spectrum: a wider band makes sharper points" if axis else "The same in range", xlabel=unit, ylabel="dB",
              ylim=(-30, 2))
        a.legend(fontsize=8, loc="lower center")
        a.grid(alpha=0.3)
    fig.suptitle("Same echoes, two processors: what is left is the difference between their filters")
    return fig


def plot_points(pts, widths, meta):
    """Step 5: three bright points, then the cuts of the first one."""
    show = pts[:3]
    n = len(show)
    fig, ax = plt.subplots(2, n + 1, figsize=(4.2 * (n + 1) + 1.5, 8.5), constrained_layout=True, squeeze=False)
    half = show[0]["ours"].shape[0] // 2
    for k, p in enumerate(show):
        for row, key, name in ((0, "ours", "Ours"), (1, "esa", "ESA's")):
            z = p[key][half - 16:half + 16, half - 16:half + 16]
            d = 20 * np.log10(np.abs(z) / np.abs(z).max() + 1e-6)
            ax[row, k].imshow(d, cmap="gray", vmin=-40, vmax=0, interpolation="nearest", aspect=_ground_aspect(meta),
                              extent=[p["j"] - 16, p["j"] + 16, p["i"] + 16, p["i"] - 16])
            ax[row, k].set_title(f"{name}, point {k + 1}")
    p = show[0]
    for row, axis, name, step in ((0, "az", "azimuth", meta["azimuth_pixel_m"]), (1, "rg", "range (slant)", meta["range_pixel_m"])):
        a = ax[row, n]
        for key, col, lab in (("ours", BLUE, "ours"), ("esa", ORANGE, "ESA's")):
            cut = 20 * np.log10(np.abs(p[f"{key}_{axis}"]) / np.abs(p[f"{key}_{axis}"]).max() + 1e-6)
            x = (np.arange(cut.size) / (cut.size / (2 * half)) - half) * step
            a.plot(x, cut, color=col, lw=2, label=f"{lab}: {widths[axis][key + '_m']:.2f} m "
                                                  f"(expected {widths[axis][f'expected_{key}_m']:.2f})")
        a.axhline(-3, color=GREY, lw=1, ls=":")
        a.set(xlim=(-10 * step, 10 * step), ylim=(-45, 22), title=f"Point 1, cut in {name}", xlabel="m", ylabel="dB")
        a.legend(fontsize=8, loc="upper center", title="median -3 dB width", title_fontsize=8)
        a.grid(alpha=0.3)
    fig.suptitle("How sharp is a point? Our window is gentler: wider peak, lower sidelobes. "
                 "'Expected' = perfect focus with the measured spectrum")
    return fig


def plot_orbit_doppler(orbit, ranges, fdc_ours, fdc_esa, prf):
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), constrained_layout=True)
    if orbit:
        t = orbit["t"] - orbit["t"][0]
        for key, col, name in (("along", BLUE, "along the track"), ("across", ORANGE, "across"), ("up", GREY, "up")):
            ax[0].plot(t, orbit[key], color=col, lw=2, label=name)
        ax[0].legend(fontsize=8)
        ax[0].set(title=f"Orbit from the packets - ESA's (at most {orbit['error_m']:.1f} m)", xlabel="time in the image [s]", ylabel="m")
    else:
        ax[0].text(0.5, 0.5, "no raw product: orbit not compared", ha="center", transform=ax[0].transAxes)
    ax[1].plot(ranges / 1e3, fdc_ours, color=BLUE, lw=2, label="ours, measured in the image")
    ax[1].plot(ranges / 1e3, fdc_esa, color=ORANGE, lw=2, ls="--", label="ESA's")
    lo, hi = min(fdc_ours.min(), fdc_esa.min()), max(fdc_ours.max(), fdc_esa.max())
    pad = max(30, 0.3 * (hi - lo))
    ax[1].set(title=f"Doppler centroid (a wrong ambiguity would be {prf:.0f} Hz away)", xlabel="slant range [km]", ylabel="Hz",
              ylim=(lo - pad, hi + pad))
    ax[1].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle("The two ingredients of the focusing: where the satellite was, where its beam pointed")
    return fig
