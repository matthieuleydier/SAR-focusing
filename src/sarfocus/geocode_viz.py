"""Figures of the SAR-coding: the same area, with the same numbers, on the map and in the image."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from .geocode import RadarWindow, doppler_history, radar_to_ground
from .stripmap.rda import brightest_point, quicklook
from .stripmap.viz import BLUE, GREY, ORANGE, show_power

AOI_COLOUR = "#c0392b"
MARKS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#a6761d"]      # one colour per vertex


def _number(ax, x, y, k, size=10):
    ax.plot(x, y, "o", ms=15, color=MARKS[k % len(MARKS)], mec="white", mew=1.2, zorder=6)
    ax.text(x, y, str(k + 1), color="white", ha="center", va="center", fontsize=size, fontweight="bold", zorder=7)


def _on_the_map(orb, t0, t1, r0, r1, height, n=8):
    """Contour on the map of a rectangle of the radar image."""
    a, b = np.linspace(0, 1, n), np.linspace(1, 0, n)
    t = t0 + (t1 - t0) * np.concatenate([a, np.ones(n), b, np.zeros(n)])
    r = r0 + (r1 - r0) * np.concatenate([np.zeros(n), a, np.ones(n), b])
    return np.array([radar_to_ground(orb, x, y, height) for x, y in zip(t, r)]).T


def plot_sar_coding(w: RadarWindow, wanted: RadarWindow, boxes, orb):
    """Map -> zero Doppler -> image, for the numbered vertices of the area."""
    fig, ax = plt.subplots(1, 3, figsize=(17, 6), constrained_layout=True)
    ring = np.array(w.ring)

    # (a) the map
    a = ax[0]
    lat0 = ring[:, 1].mean()
    for b in boxes:
        x, y = _on_the_map(orb, b.t0, b.t1, b.r0, b.r1, w.height, 4)
        a.fill(x, y, facecolor="0.9", edgecolor="0.65", lw=0.8, zorder=1)
    x, y = _on_the_map(orb, w.t0, w.t1, w.r0, w.r1, w.height)
    a.fill(x, y, facecolor=BLUE, alpha=0.18, zorder=2)
    a.plot(x, y, color=BLUE, lw=2, zorder=3, label="what we focus")
    a.fill(ring[:, 0], ring[:, 1], facecolor="none", edgecolor=AOI_COLOUR, lw=2.2, zorder=4, label="your area")
    span = max(np.ptp(x) * np.cos(np.radians(lat0)), np.ptp(y))
    cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    a.set_xlim(cx - 0.9 * span / np.cos(np.radians(lat0)), cx + 0.9 * span / np.cos(np.radians(lat0)))
    a.set_ylim(cy - 0.9 * span, cy + 0.9 * span)
    a.set_aspect(1 / np.cos(np.radians(lat0)))
    # directions of the flight and of the look, from the middle of the window
    tm, rm = (w.t0 + w.t1) / 2, (w.r0 + w.r1) / 2
    for (t2, r2), text in (((tm + 0.22 * (w.t1 - w.t0), rm), "flight"), ((tm, rm + 0.3 * (w.r1 - w.r0)), "look")):
        p, q = radar_to_ground(orb, tm, rm, w.height), radar_to_ground(orb, t2, r2, w.height)
        a.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color="0.25", lw=1.6), zorder=5)
        a.annotate(text, q, xytext=(4, 4), textcoords="offset points", fontsize=9, color="0.25", zorder=5)
    a.set(title="1. On the map: longitude, latitude\n(grey: what this acquisition can show)", xlabel="longitude [deg]",
          ylabel="latitude [deg]")
    a.legend(loc="lower left", fontsize=8)

    # (b) when is each vertex the closest?
    b = ax[1]
    t_ref = min(x.t0 for x in boxes)
    tv = np.array([c[3] for c in w.corners])
    good = tv[np.isfinite(tv)]
    margin = max(0.5, 0.35 * np.ptp(good))
    t = np.linspace(good.min() - margin, good.max() + margin, 200)
    b.axhline(0, color=GREY, lw=1)
    for k, (lon, lat, h, tz, r) in enumerate(w.corners):
        if not np.isfinite(tz):
            continue
        b.plot(t - t_ref, doppler_history(orb, lon, lat, h, t), color=MARKS[k % len(MARKS)], lw=1.8)
        b.plot(tz - t_ref, 0, "o", ms=5, color=MARKS[k % len(MARKS)], zorder=5)
    low = b.get_ylim()[0]
    for k, (*_, tz, _r) in enumerate(w.corners):                 # two heights: the numbers don't hide each other
        if np.isfinite(tz):
            y = low * (0.62 if k % 2 else 0.85)
            b.plot([tz - t_ref] * 2, [0, y], color=MARKS[k % len(MARKS)], lw=1, ls=":")
            _number(b, tz - t_ref, y, k)
    b.set(title="2. When does the satellite pass beside each point?\nWhen its Doppler is zero: this is its azimuth time",
          xlabel="time [s]", ylabel="Doppler of the point [Hz]")
    b.grid(alpha=0.3)

    # (c) the radar image
    c = ax[2]
    for k, x in enumerate(boxes):
        c.add_patch(Rectangle((x.r0 / 1e3, x.t0 - t_ref), (x.r1 - x.r0) / 1e3, x.t1 - x.t0, facecolor="0.9",
                              edgecolor="0.65", lw=0.8, label="what this acquisition can show" if k == 0 else None))
    c.add_patch(Rectangle((wanted.r0 / 1e3, wanted.t0 - t_ref), (wanted.r1 - wanted.r0) / 1e3, wanted.t1 - wanted.t0,
                          facecolor="none", edgecolor=BLUE, lw=1, ls="--"))
    c.add_patch(Rectangle((w.r0 / 1e3, w.t0 - t_ref), (w.r1 - w.r0) / 1e3, w.t1 - w.t0, facecolor=BLUE, alpha=0.18))
    c.add_patch(Rectangle((w.r0 / 1e3, w.t0 - t_ref), (w.r1 - w.r0) / 1e3, w.t1 - w.t0, facecolor="none",
                          edgecolor=BLUE, lw=2, label=f"what we focus (area + {100 * w.buffer:g} %)"))
    c.plot(w.outline_r / 1e3, w.outline_t - t_ref, color=AOI_COLOUR, lw=2.2, label="your area")
    for k, (*_, tz, r) in enumerate(w.corners):
        _number(c, r / 1e3, tz - t_ref, k)
    dr, dt = wanted.r1 - wanted.r0, wanted.t1 - wanted.t0
    c.set_xlim((wanted.r0 - 0.4 * dr) / 1e3, (wanted.r1 + 0.4 * dr) / 1e3)
    c.set_ylim(wanted.t1 + 0.4 * dt - t_ref, wanted.t0 - 0.4 * dt - t_ref)
    c.set(title="3. In the radar image: distance, azimuth time\n(first line on top, near range on the left)",
          xlabel="slant range [km]", ylabel="azimuth time [s]")
    c.legend(loc="lower left", fontsize=8)
    fig.suptitle(f"Step 0 - SAR-coding of {w.name}: from the map to the radar image "
                 f"(terrain at {w.height:.0f} m on average)")
    return fig


def aoi_pixels(slc):
    """The AOI outline and its numbered vertices in (row, column) of an SLC."""
    m = slc.meta
    a = m["aoi"]

    def rc(t, r):
        return ((np.asarray(t, float) - m["azimuth_time_s"]) * m["prf_hz"],
                (np.asarray(r, float) - m["r_first_m"]) / m["range_pixel_m"])
    corners = np.array(a["corners"], float).reshape(-1, 5)
    return rc(a["outline_time_s"], a["outline_range_m"]), rc(corners[:, 3], corners[:, 4])


def plot_aoi_image(slc, zoom_m: float = 1000.0):
    """The whole area (averaged to fit in the figure), and a piece of it with every pixel."""
    (row, col), (vr, vc) = aoi_pixels(slc)
    asp = slc.ground_aspect()
    ny, nx = slc.shape
    # average to ~square ground cells, ~1000 on the longest side
    size = max(ny * asp, nx) / 1000
    fa, fr = max(1, round(size / asp)), max(1, round(size))
    ql = quicklook(slc.data, max_rows=max(1, ny // fa), max_cols=max(1, nx // fr))
    ratio = float(np.clip(nx / (ny * asp), 0.65, 2.2))
    fig, ax = plt.subplots(1, 2, figsize=(7.5 * ratio + 8, 7.6), width_ratios=[7.5 * ratio, 7.5], constrained_layout=True)
    show_power(ax[0], ql, [-0.5, nx - 0.5, ny - 0.5, -0.5], "", lo=2, hi=99.5, aspect=asp)
    ax[0].plot(col, row, color=AOI_COLOUR, lw=2)
    for k, (y, x) in enumerate(zip(vr, vc)):
        if -0.5 <= y <= ny and -0.5 <= x <= nx:
            _number(ax[0], x, y, k)
    ax[0].set(xlim=(-0.5, nx - 0.5), ylim=(ny - 0.5, -0.5), xlabel="range pixel", ylabel="azimuth line")
    swath = f" {slc.meta['swath']}" if slc.meta.get("swath") else ""
    ax[0].set_title(f"{slc.pol.upper()}{swath}: {slc.meta['aoi']['name']} (red) and its buffer\n"
                    f"{ny} x {nx} pixels" + (f", averaged {fa} x {fr} to fit here" if fa * fr > 1 else ""))

    # the zoom: around the brightest point, inside the image
    hy = max(8, min(ny // 2, round(zoom_m / 2 / slc.meta["azimuth_pixel_m"])))
    hx = max(8, min(nx // 2, round(hy * asp)))
    i, j = brightest_point(slc.data)
    i, j = int(np.clip(i, hy, max(hy, ny - hy))), int(np.clip(j, hx, max(hx, nx - hx)))
    z = np.abs(slc.data[i - hy:i + hy, j - hx:j + hx]) ** 2
    show_power(ax[1], z, [j - hx - 0.5, j + hx - 0.5, i + hy - 0.5, i - hy - 0.5], "", lo=5, hi=99.8, aspect=asp)
    ax[0].add_patch(Rectangle((j - hx, i - hy), 2 * hx, 2 * hy, facecolor="none", edgecolor=ORANGE, lw=2))
    dg = slc.meta["azimuth_pixel_m"] / asp
    ax[1].set_title(f"Orange box at full resolution: one pixel = one sample\n"
                    f"{slc.meta['azimuth_pixel_m']:.1f} m (azimuth) x {dg:.1f} m (range on the ground)")
    ax[1].set(xlabel="range pixel", ylabel="azimuth line")
    for s in ax[1].spines.values():
        s.set(color=ORANGE, linewidth=2)
    fig.suptitle("Your area, focused (amplitude, dB, radar geometry: same numbers as in the SAR-coding figure)")
    return fig
