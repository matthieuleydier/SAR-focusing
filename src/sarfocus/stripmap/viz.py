"""Plots for every step of real-data focusing.

Conventions (same as the rest of the project): amplitude in grey dB, phase
with the cyclic red-blue map (colors.py), one accent colour for curves.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from ..colors import PHASE_CMAP
from ..level0.constants import C_LIGHT
from .orbit import ecef_to_geodetic

BLUE = "#2a6fdb"
ORANGE = "#e8743b"
GREY = "0.45"


def db(p, ref=None):
    p = np.asarray(p, float)
    return 10 * np.log10(p / (ref if ref is not None else np.nanmax(p)) + 1e-12)


def show_power(ax, power, extent, title, lo=1, hi=99.7, cmap="gray", aspect="auto", dyn_db=40):
    """Power image in dB with a percentile stretch (robust on real scenes),
    showing at most `dyn_db` of dynamic range below the bright end."""
    d = db(power)
    vmin, vmax = np.percentile(d[np.isfinite(d)], [lo, hi])
    vmin = max(vmin, vmax - dyn_db)
    im = ax.imshow(d, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent, aspect=aspect,
                   interpolation="nearest")
    ax.set_title(title)
    return im


# ----------------------------------------------------------------------------- step 1
def plot_orbit(orb, pvt, t_echoes, geo):
    """Where the satellite flew, how fast, and how consistent the orbit data is."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3), constrained_layout=True)
    lat, lon, h = ecef_to_geodetic(pvt["pos"])
    tt = np.linspace(pvt["t"][0], pvt["t"][-1], 200)
    lat_f, lon_f, h_f = ecef_to_geodetic(orb.position(tt))
    ax[0].plot(lon_f, lat_f, color=GREY, lw=1, label="satellite (orbit fit)")
    ax[0].plot(lon, lat, "o", ms=4, color=BLUE, label="PVT records in the headers")
    ax[0].plot(geo.lon, geo.lat, "-", lw=3, color=ORANGE, label="imaged swath (zero Doppler, mid block)")
    ax[0].set(title="Ground track", xlabel="longitude [deg]", ylabel="latitude [deg]")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].grid(alpha=0.3)

    t0 = pvt["t"][0]
    ax[1].plot(tt - t0, h_f / 1e3, color=BLUE, lw=2)
    ax[1].axvspan(t_echoes[0] - t0, t_echoes[-1] - t0, color="0.9", zorder=0)
    ax[1].set(title="Altitude (shaded: the echoes we focus)", xlabel="time from first PVT [s]", ylabel="km")
    ax[1].ticklabel_format(useOffset=False)
    ax[1].grid(alpha=0.3)

    v_rep = np.linalg.norm(pvt["vel"], axis=1)
    v_fit = np.linalg.norm(orb.velocity(pvt["t"]), axis=1)
    p_res = np.linalg.norm(orb.position(pvt["t"]) - pvt["pos"], axis=1)
    ax[2].plot(pvt["t"] - t0, (v_rep - v_fit) * 1e3, "o-", color=BLUE, ms=4, label="speed: reported - fit [mm/s]")
    ax[2].plot(pvt["t"] - t0, p_res * 1e3, "s-", color=ORANGE, ms=4, label="position: |reported - fit| [mm]")
    ax[2].set(title=f"Orbit fit residuals (speed ~ {v_rep.mean():.1f} m/s)", xlabel="time from first PVT [s]")
    ax[2].legend(frameon=False, fontsize=8)
    ax[2].grid(alpha=0.3)
    fig.suptitle("Step 1 - the orbit, read from the sub-commutated header words")
    return fig


def plot_geometry(geo):
    """Effective velocity and incidence angle across the swath."""
    r = geo.slant_range / 1e3
    fig, ax = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    ax[0].axhline(geo.v_sat, color=GREY, ls="--", lw=1)
    ax[0].text(r[0], geo.v_sat, " satellite speed", va="bottom", fontsize=8, color=GREY)
    ax[0].plot(r, geo.v_ground, color=GREY, lw=1.5)
    ax[0].text(r[0], geo.v_ground[0], " beam speed on the ground", va="bottom", fontsize=8, color=GREY)
    ax[0].plot(r, geo.v_eff, color=BLUE, lw=2.5)
    ax[0].text(r[-1], geo.v_eff[-1], "effective velocity Vr ", va="bottom", ha="right", fontsize=9, color=BLUE)
    ax[0].set(title="Velocities", xlabel="slant range [km]", ylabel="m/s")
    ax[0].grid(alpha=0.3)
    ax[1].plot(r, geo.incidence_deg, color=BLUE, lw=2, label="incidence")
    ax[1].plot(r, geo.look_deg, color=GREY, lw=1.5, ls="--", label="look angle")
    ax[1].set(title="Angles across the swath", xlabel="slant range [km]", ylabel="deg")
    ax[1].legend(frameon=False)
    ax[1].grid(alpha=0.3)
    h = geo.history
    eta = h["eta"]
    ax[2].plot(eta, h["R"] - h["R0"], color=BLUE, lw=2.5, label="true range history (orbit)")
    ax[2].plot(eta, h["R_fit"] - h["R0"], color=ORANGE, lw=1.2, ls="--", label="hyperbola with Vr")
    ax[2].set(title=f"Range migration of a target at {h['R0']/1e3:.1f} km", xlabel="azimuth time [s]",
              ylabel="R(eta) - R0 [m]")
    ax2 = ax[2].inset_axes([0.33, 0.55, 0.34, 0.35])
    ax2.plot(eta, (h["R"] - h["R_fit"]) * 1e3, color=GREY, lw=1)
    ax2.set_title("misfit [mm]", fontsize=8)
    ax2.tick_params(labelsize=7)
    ax[2].legend(frameon=False, fontsize=8, loc="lower center")
    ax[2].grid(alpha=0.3)
    fig.suptitle("Step 1 - geometry: the hyperbola R^2 = R0^2 + Vr^2 eta^2 fits the true orbit to the millimetre")
    return fig


# ----------------------------------------------------------------------------- step 3
def plot_doppler(cols, fdc_blocks, keep, fdc_fit, ranges, prf, spectra):
    """ACCC estimates across the swath, and azimuth spectra showing the beam."""
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.3), constrained_layout=True)
    rb = np.interp(cols, np.arange(ranges.size), ranges) / 1e3
    ax[0].plot(rb[keep], fdc_blocks[keep], "o", color=BLUE, ms=5, label="ACCC estimate per range block")
    if (~keep).any():
        ax[0].plot(rb[~keep], fdc_blocks[~keep], "x", color=ORANGE, ms=7, label="rejected (outlier)")
    ax[0].plot(ranges / 1e3, fdc_fit, color=GREY, lw=2, label="polynomial fit used for focusing")
    ax[0].set(title="Doppler centroid vs range", xlabel="slant range [km]", ylabel="f_dc [Hz]")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].grid(alpha=0.3)
    f = np.fft.fftshift(np.fft.fftfreq(next(iter(spectra.values())).size, 1 / prf))
    shades = [BLUE, GREY, ORANGE]
    for (label, s), c in zip(spectra.items(), shades):
        k = 15
        sm = np.convolve(s, np.ones(k) / k, mode="same")
        ax[1].plot(f, db(sm), color=c, lw=1.8, label=label)
    ax[1].axvline(np.median(fdc_fit), color="0.2", lw=1, ls="--")
    ax[1].text(np.median(fdc_fit), -1, f" f_dc = {np.median(fdc_fit):.0f} Hz", fontsize=9)
    ax[1].set(title="Azimuth spectrum = two-way antenna pattern", xlabel="Doppler frequency [Hz] (modulo PRF)",
              ylabel="dB", ylim=(-12, 1))
    ax[1].legend(frameon=False, fontsize=8, loc="lower center")
    ax[1].grid(alpha=0.3)
    fig.suptitle("Step 3 - Doppler centroid: where the antenna beam points")
    return fig


# ----------------------------------------------------------------------------- overview
def plot_pipeline_overview(ql: dict, extents: dict):
    """One quicklook per step: raw -> range compressed -> range-Doppler -> RCMC -> SLC."""
    titles = {
        "raw": "1. Raw echoes",
        "range_compressed": "2. Range compressed",
        "range_doppler": "3. Range-Doppler domain",
        "rcmc": "4. After RCMC",
        "slc": "5. Focused SLC",
    }
    keys = [k for k in titles if k in ql]
    fig, ax = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 6), constrained_layout=True)
    for a, k in zip(np.atleast_1d(ax), keys):
        show_power(a, ql[k], extents[k], titles[k])
        a.set_xlabel("slant range [km]")
        a.set_ylabel("Doppler [Hz]" if k in ("range_doppler", "rcmc") else "azimuth time [s]")
    fig.suptitle("The whole Range-Doppler Algorithm on the real data (block-averaged quicklooks, dB)")
    return fig


def plot_target_journey(crops: dict, rcm_curve, crop_info):
    """Follow one bright scatterer through every step, at full resolution."""
    fig, ax = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    ax = ax.ravel()
    t_ext, d_ext = crop_info["time_extent"], crop_info["doppler_extent"]
    show_power(ax[0], np.abs(crops["raw"]) ** 2, t_ext, "Raw: the echo is spread over ~1 pulse length\nin range and the whole aperture in azimuth")
    show_power(ax[1], np.abs(crops["range_compressed"]) ** 2, t_ext,
               "Range compressed: sharp in range,\nstill long in azimuth (a slightly curved line)")
    show_power(ax[2], np.abs(crops["range_doppler"]) ** 2, d_ext, "Range-Doppler: the migration curve,\nsame for every target at this range")
    f, px = rcm_curve
    o = np.argsort(f)
    ax[2].plot(crop_info["col_to_km"](crop_info["target_col"] + px[o]), f[o], color=ORANGE, lw=1, ls="--",
               label="predicted R0/D(f) - R0")
    ax[2].legend(frameon=False, fontsize=8, loc="lower right", labelcolor="white")
    show_power(ax[3], np.abs(crops["rcmc"]) ** 2, d_ext, "After RCMC: straight, one range cell")
    z_ext = crop_info["zoom_extent"]
    show_power(ax[4], np.abs(crops["slc_zoom"]) ** 2, z_ext,
               "Focused (zoom, ~square on the ground):\na bright point and its sidelobes", lo=5)
    im = ax[5].imshow(np.angle(crops["slc_zoom"]), cmap=PHASE_CMAP, vmin=-np.pi, vmax=np.pi, extent=z_ext,
                      aspect="auto", interpolation="nearest")
    ax[5].set_title("Focused: phase (random on clutter,\nsmooth around the point)")
    fig.colorbar(im, ax=ax[5], label="rad")
    for k, a in enumerate(ax):
        a.set_xlabel("slant range [km]")
        a.set_ylabel("Doppler [Hz]" if k in (2, 3) else "azimuth time [s]")
    fig.suptitle("One bright scatterer through every step (full resolution crops)")
    return fig


# ----------------------------------------------------------------------------- final products
def ground_extent(ranges, incidence_of_range, t_rows):
    """Image extent in km: ground range (from incidence) x azimuth."""
    inc = np.radians(incidence_of_range(ranges))
    g = np.concatenate([[0], np.cumsum(np.diff(ranges) / np.sin(inc[1:]))]) / 1e3
    return g, [g[0], g[-1], t_rows[-1], t_rows[0]]


def plot_slc(ql_amp: np.ndarray, extent_km, phase_crop, crop_extent, title):
    fig = plt.figure(figsize=(14, 8), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[2, 1, 0.05])
    ax = fig.add_subplot(gs[0])
    show_power(ax, ql_amp, extent_km, f"{title}: amplitude (multi-looked for display)", lo=2, hi=99.5,
               aspect="equal")
    ax.set(xlabel="ground range [km]", ylabel="azimuth [km]")
    ax2 = fig.add_subplot(gs[1])
    im = ax2.imshow(np.angle(phase_crop), cmap=PHASE_CMAP, vmin=-np.pi, vmax=np.pi, extent=crop_extent,
                    aspect="auto", interpolation="nearest")
    ax2.set(title="Phase, full resolution crop\n(speckle: random from pixel to pixel)",
            xlabel="slant range [km]", ylabel="azimuth time [s]")
    fig.colorbar(im, cax=fig.add_subplot(gs[2]), label="rad")
    return fig


def plot_dual_pol(ql: dict, extent_km):
    """HH, HV and a colour composite R = HH, G = HV, B = HH/HV."""
    hh, hv = ql["hh"], ql["hv"]

    def stretch(p, lo=2, hi=98):
        d = db(p)
        a, b = np.percentile(d, [lo, hi])
        return np.clip((d - a) / (b - a), 0, 1)

    rgb = np.dstack([stretch(hh), stretch(hv), stretch(hh / (hv + 1e-12))])
    fig, ax = plt.subplots(1, 3, figsize=(16, 7), constrained_layout=True)
    show_power(ax[0], hh, extent_km, "HH (co-pol)", lo=2, hi=99.5, aspect="equal")
    show_power(ax[1], hv, extent_km, "HV (cross-pol: volume, vegetation)", lo=2, hi=99.5, aspect="equal")
    ax[2].imshow(rgb, extent=extent_km, aspect="equal", interpolation="nearest")
    ax[2].set_title("R = HH, G = HV, B = HH/HV")
    for a in ax:
        a.set(xlabel="ground range [km]", ylabel="azimuth [km]")
    fig.suptitle("Dual polarisation: the two SLCs side by side")
    return fig
