"""Figures of atmosphere.py: does the phase follow the altitude, and what does it say about the air?"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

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
                    (ax[2], np.exp(1j * model), "the model: a straight line\nphase = a + b × altitude (+ a tilt)"),
                    (ax[3], corrected, "AFTER: before − model\nturbulence, movement, errors")):
        im = a.imshow(_thin(np.angle(v)) if a is ax[2] else _masked(ifg, v), **PHASE)
        a.set_facecolor("0.8")
        _labels(a, ifg, t)
    _phase_bar(top, im, ax[1:], orientation="horizontal", shrink=0.5, pad=0.02)

    ax = bottom.subplots(1, 3)
    from scipy.ndimage import uniform_filter
    ok = (ifg.coherence > MIN_COHERENCE) & (ifg.z != 0)
    if (height[ok] > 1).any():
        ok &= height > 1
    # each pixel compared with its neighbours: nothing is unwrapped, so nothing can follow the line by construction
    y, x = _axes(height.shape)
    tilt = trend.tilt[0] * y[:, None] + trend.tilt[1] * x[None]
    size = min(trend.window, *height.shape)
    mean = lambda v: uniform_filter(v.astype(np.float64), size, mode="nearest")                      # noqa: E731
    dh = height - mean(height * ok) / np.maximum(mean(ok), 1e-9)
    unit = np.where(ok, ifg.filtered / np.maximum(np.abs(ifg.filtered), 1e-30), 0)
    span = np.percentile(np.abs(dh[ok]), 98)
    for a, slope, t in ((ax[0], 0.0, "Each pixel compared with its neighbours (~2 km):\nhigher than them = another phase?"),
                        (ax[1], trend.slope, "The same after the correction:\nshould be flat")):
        z = unit * np.exp(-1j * (tilt + slope * height))
        # the mean of the neighbours, taken where the altitude is their mean too
        near = z * np.exp(1j * (slope - trend.slope) * dh)
        near = mean(near.real) + 1j * mean(near.imag)
        v = np.angle(z * np.conj(near))
        n, ex, ey = np.histogram2d(dh[ok], v[ok], bins=(60, 60), range=((-span, span), (-np.pi, np.pi)))
        n /= np.maximum(n.max(axis=1, keepdims=True), 1)                 # every altitude counts the same
        a.pcolormesh(ex, ey, n.T, cmap="Greys", vmin=0, vmax=1)
        line = (trend.slope - slope) * np.linspace(-span, span, 400)
        wrapped = np.angle(np.exp(1j * line))
        wrapped[1:][np.abs(np.diff(wrapped)) > np.pi] = np.nan
        a.plot(np.linspace(-span, span, 400), wrapped, color=ORANGE, lw=2.5)
        a.set(xlabel="altitude − mean altitude of the neighbours [m]", ylabel="phase − mean phase of the neighbours [rad]", title=t, ylim=(-np.pi, np.pi))
    ax[0].plot([], [], color=ORANGE, lw=2.5, label=f"{1000 * trend.slope:+.2f} rad per 1000 m")
    ax[0].legend(loc="upper right", fontsize=9)
    k = 1000 * trend.slopes
    a = ax[2]
    a.plot(k, 100 * trend.agreement, color=BLUE, lw=2)
    a.axvspan(1000 * (trend.slope - trend.slope_error), 1000 * (trend.slope + trend.slope_error), color=ORANGE, alpha=0.25, lw=0)
    a.axvline(1000 * trend.slope, color=ORANGE, lw=2)
    zero = len(k) // 2
    a.plot(0, 100 * trend.agreement[zero], "o", color=GREY, ms=8)
    a.annotate("no trend", (0, 100 * trend.agreement[zero]), xytext=(8, 4), textcoords="offset points", color=GREY)
    a.set(xlabel="slope tried [rad per 1000 m of altitude]", ylabel="agreement between neighbours [%]", ylim=(0, None),
          title=f"Is another slope just as good? One clear peak = no.\nThe trend helps in {100 * trend.vote:.0f} % of the blocks of the image")
    a.grid(alpha=0.3)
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
