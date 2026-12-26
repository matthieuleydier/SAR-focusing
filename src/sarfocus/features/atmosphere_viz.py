"""Figures of atmosphere.py: does the phase follow the altitude, and what does it say about the air?"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm

from ..stripmap.viz import BLUE, GREY, ORANGE
from .atmosphere import MIN_COHERENCE, VAPOUR_N_PER_HPA, HeightTrend, _axes, phase_per_metre
from .interferogram import Interferogram
from .interferogram_viz import GREEN, PHASE, _axes as _labels, _days, _phase_bar, _thin


def _masked(ifg, z):
    """Phase, grey where the coherence is too low to be used."""
    return np.ma.masked_where(_thin((z == 0) | (ifg.coherence < MIN_COHERENCE)), _thin(np.angle(z)))


def plot_altitude(ifg: Interferogram, trend: HeightTrend, corrected):
    """Does the phase follow the altitude? corrected: the filtered interferogram without the trend."""
    height = ifg.height - ifg.meta["sea_level_m"]
    fig = plt.figure(figsize=(17, 11), constrained_layout=True)
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.15, 1])
    ax = top.subplots(1, 4)
    im = ax[0].imshow(_thin(height), cmap="terrain", interpolation="nearest")
    _labels(ax[0], ifg, "altitude (terrain model)")
    top.colorbar(im, ax=ax[0], label="m above the sea", orientation="horizontal", shrink=0.8, pad=0.02)
    model = trend.phase(height)
    for a, v, t in ((ax[1], ifg.filtered, "BEFORE: relief fringes already removed,\nyet the mountains are still there"),
                    (ax[2], np.exp(1j * model), "the model: a straight line\nphase = a + b × altitude (+ a small tilt)"),
                    (ax[3], corrected, "AFTER: before − model\nturbulence, movement, errors")):
        im = a.imshow(_thin(np.angle(v)) if a is ax[2] else _masked(ifg, v), **PHASE)
        a.set_facecolor("0.8")
        _labels(a, ifg, t)
    _phase_bar(top, im, ax[1:], orientation="horizontal", shrink=0.5, pad=0.02)

    ax = bottom.subplots(1, 3, width_ratios=[1, 1, 0.7])
    ok = (ifg.coherence > MIN_COHERENCE) & (ifg.z != 0)
    if (height[ok] > 1).any():
        ok &= height > 1
    h = height[ok]
    y, x = _axes(height.shape)
    tilt = (trend.tilt[0] * y[:, None] + trend.tilt[1] * x[None])[ok]
    line = trend.offset + trend.slope * h
    left = np.angle(ifg.filtered[ok] * np.exp(-1j * (line + tilt)))       # < half a turn, so the phase is unwrapped along the line
    span = trend.edges[0], trend.edges[-1]
    lo, hi = min(line.min(), line.max()) - np.pi, max(line.min(), line.max()) + np.pi
    zero = trend.offset + trend.slope * np.mean(span)
    for a, v, t in ((ax[0], line + left, "The cloud: one point per pixel.\nA slope = the phase knows the altitude"),
                    (ax[1], left + zero, "The same after the correction:\nflat, the thickness is the turbulence and the noise")):
        a.hist2d(h, v - zero, bins=(160, 140), range=(span, (lo - zero, hi - zero)), cmap="Greys",
                 norm=PowerNorm(0.5))
        a.set(xlabel="altitude [m]", ylabel="phase, unwrapped along the line [rad]", title=t)
        a.secondary_yaxis("right", functions=(lambda p: p * 1000 * ifg.meta["wavelength_m"] / (4 * np.pi),
                                              lambda d: d / 1000 / ifg.meta["wavelength_m"] * 4 * np.pi)).set_ylabel("extra path [mm]")
    e = np.array(span)
    ax[0].plot(e, trend.offset + trend.slope * e - zero, color=ORANGE, lw=2.5, label=f"straight line: {1000 * trend.slope:+.2f} rad per 1000 m")
    ax[0].plot(trend.edges, trend.curve - zero, "o--", color=BLUE, lw=1.5, ms=5, label="broken line (next figure)")
    ax[0].legend(loc="best", fontsize=9)
    ax[1].axhline(0, color=ORANGE, lw=2.5)
    mm = 1000 * ifg.meta["wavelength_m"] / (4 * np.pi)
    bars = ax[2].bar(["before", "after"], [trend.before * mm, trend.after * mm], color=[GREY, GREEN], width=0.6)
    ax[2].bar_label(bars, fmt="%.1f mm", fontsize=11, padding=3)
    ax[2].margins(y=0.15)
    ax[2].set(ylabel="rms of the path [mm]", title=f"The altitude explains {100 * trend.explained:.0f} %\nof the variance of the phase")
    for a in ax:
        a.title.set_fontsize(11)
    verdict = "" if trend.clear else "   NOT RELIABLE: don't use this correction"
    fig.suptitle(f"{_days(ifg)}: the phase changes by {1000 * trend.slope:+.2f} ± {1000 * trend.slope_error:.2f} rad per 1000 m of altitude{verdict}", fontsize=13)
    return fig


def _sketch(ax, inc_deg: float):
    """Why does a summit see less air than a valley?"""
    i = np.radians(inc_deg)
    x = np.linspace(0, 10, 400)
    ground = 0.4 + 3.6 * np.exp(-((x - 6.4) / 1.5) ** 2)
    levels = np.linspace(0, 8, 9)
    for a, b in zip(levels[:-1], levels[1:]):
        ax.axhspan(a, b, color=BLUE, alpha=0.42 * np.exp(-a / 3.2), lw=0)
    ax.fill_between(x, 0, ground, color="0.55", zorder=2)
    for at, c, name, dx in ((2.9, ORANGE, "valley:\nall the air", -1.9), (6.4, GREEN, "summit:\nless air", 0.35)):
        h = np.interp(at, x, ground)
        ax.annotate("", (at, h), (at - (8 - h) * np.tan(i) * 0.45, 8), arrowprops=dict(arrowstyle="->", color=c, lw=2.5), zorder=4)
        ax.text(at + dx, h + (0.5), name, color=c, weight="bold", fontsize=10, zorder=5, ha="left")
    y0, y1 = 0.4, 4.0
    ax.annotate("", (9.3, y0), (9.3, y1), arrowprops=dict(arrowstyle="<->", color="black", lw=1.5), zorder=5)
    ax.text(9.15, 2.1, "the difference comes\nonly from this slice", ha="right", va="center", fontsize=9, zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
    ax.set(xlim=(0, 10), ylim=(0, 8), xticks=[], yticks=[], ylabel="altitude →", title="The mountain is a weather balloon\n(a drawing; darker = higher refractive index)")


def plot_refraction(ifg: Interferogram, trend: HeightTrend):
    """How did the refractive index change with height?"""
    fig, ax = plt.subplots(1, 3, figsize=(17, 6.4), constrained_layout=True, width_ratios=[1, 1, 1.15])
    inc, lam, e = ifg.baseline["incidence_deg"], ifg.meta["wavelength_m"], trend.edges
    _sketch(ax[0], inc)

    mm = -1000 * lam / (4 * np.pi)
    # from the profile, so that both panels say the same (without the part of the orbit)
    unit = float(phase_per_metre(1.0, lam, inc))
    dn = np.where(np.isfinite(trend.layer_dn), trend.layer_dn, trend.dn)
    air = np.concatenate([[0], np.cumsum(dn * np.diff(e))]) * unit * -mm
    ax[1].plot(air - air[-1], e, "o-", color=BLUE, lw=2)
    ax[1].set(xlabel="extra path on the second date, compared with the summits [mm]", ylabel="altitude [m]",
              title="Measured: phase against altitude, on its side.\nWhere the curve is far from vertical, the index changed a lot")
    ax[1].axvline(0, color=GREY, lw=0.8)

    a = ax[2]
    mid = (e[1:] + e[:-1]) / 2
    a.barh(mid, trend.layer_dn, height=0.86 * np.diff(e), color=BLUE, alpha=0.45, label="per layer (slope of the broken line)")
    a.errorbar(trend.layer_dn, mid, xerr=trend.layer_error, fmt="o", color=BLUE, capsize=4, ms=5)
    a.axvspan(trend.dn - trend.dn_error, trend.dn + trend.dn_error, color=ORANGE, alpha=0.25, lw=0)
    a.axvline(trend.dn, color=ORANGE, lw=2, label=f"average (straight line): {trend.dn:+.1f} ± {trend.dn_error:.1f}")
    if trend.truth:
        z = np.linspace(e[0], e[-1], 100)
        a.plot(trend.truth["dn_sea_level"] * np.exp(-z / trend.truth["scale_m"]), z, "--", color="black", lw=1.5, label="truth (simulated air)")
    a.axvline(0, color=GREY, lw=0.8)
    good = np.isfinite(trend.layer_dn)                                    # a very uncertain layer must not squeeze the others
    m = 1.6 * max(np.abs(trend.layer_dn[good]).max() if good.any() else 0, abs(trend.dn) + trend.dn_error, 1)
    known = np.append(trend.layer_dn[good], trend.dn)
    a.set(xlim=(-m if known.min() < 0 else -0.15 * m, m if known.max() > 0 else 0.15 * m), ylabel="altitude [m]",
          xlabel="ΔN = N(second date) − N(first date)      [n = 1 + N / 10⁶]",
          title="The result: change of refractive index with height")
    a.secondary_xaxis("top", functions=(lambda v: v / VAPOUR_N_PER_HPA, lambda v: v * VAPOUR_N_PER_HPA)).set_xlabel(
        "the same, if it is only humidity [hPa of water vapour]", fontsize=9)
    a.legend(loc="best", fontsize=9)
    for q in ax[1:]:
        q.grid(alpha=0.3)
        q.set_ylim(e[0] - 60, e[-1] + 60)
    for q in ax:
        q.title.set_fontsize(11)
    orbit = f"an error of {trend.orbit_bn:+.1f} m on Bn, seen in the tilt of the image, would give {trend.orbit_dn:+.1f}: " + (
        "subtracted" if trend.orbit_removed else "not subtracted")
    warn = "" if trend.clear else "NOT RELIABLE, not to be read as weather.  "
    fig.suptitle(f"{warn}{_days(ifg)}: only the difference between the two dates is seen, not N itself (~300 at sea level).  Orbits: {orbit}", fontsize=11.5)
    return fig
