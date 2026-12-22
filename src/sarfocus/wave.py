"""Wave mode (WV): a series of small Stripmap images over the ocean.

Every ~15 s the radar takes a 20 x 20 km "vignette", alternating between a steep beam
(WV1, ~23 deg) and a shallow one (WV2, ~37 deg): 'leapfrog'. During a vignette the beam
does not move, so the Stripmap algorithm applies as it is, once per vignette.

What these images are for: the swell. Its crests modulate the brightness, so the 2-D
spectrum of the *amplitude* shows a pair of peaks, whose distance to the centre is
1 / wavelength and whose direction is the direction of the waves (with a 180 deg
ambiguity: one still image cannot tell which way they travel).
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .level0.bursts import select_bursts
from .stripmap.viz import BLUE, GREY, ORANGE, db, show_power

log = logging.getLogger("sarfocus")


def focus_wave(product, pols, manifest: dict, clock, swaths=None, bursts: int | None = 3,
               range_window="hamming", azimuth_window="hamming", out_dir=None, fig: Path | None = None,
               window=None) -> dict:
    """Focus `bursts` vignettes of each beam, or those that see `window` (a geocode.RadarWindow).
    Returns {"vv_wv1_000": SLC, ...}."""
    from .geocode import acquisition_boxes, clip_to_product
    from .pipeline import focus_stripmap
    slcs: dict = {}
    first_figures = fig                                   # every step is plotted for one vignette
    for pol in pols:
        l0 = product.open(pol)
        every = l0.bursts()
        chosen = select_bursts(every, swaths, bursts if window is None else None)
        if window is not None:
            boxes = {(b.name, b.number): b for b in acquisition_boxes(l0)}
            chosen = [b for b in chosen if (b.swath, b.number) in boxes and boxes[b.swath, b.number].overlap(window) > 0]
        if not chosen:
            raise ValueError(f"no complete vignette in {product.path.name}")
        clock(f"WV {pol.upper()}: {len(every)} vignettes in the file, focusing {len(chosen)}")
        for b in chosen:
            clock(f"--- vignette {b!r}")
            slcs.update(focus_stripmap(
                product, [pol], manifest, clock, packet_index=b.packets, out_dir=out_dir, fig=first_figures,
                suffix=f"_{b.swath.lower()}_{b.number:03d}", range_window=range_window, azimuth_window=azimuth_window,
                extra_meta={"swath": b.swath, "vignette": b.number},
                window=window and clip_to_product(window, [boxes[b.swath, b.number]])))
            first_figures = None
        if fig:
            mine = {k: s for k, s in slcs.items() if s.meta["polarisation"] == pol}
            for f, name in ((plot_leapfrog(every, chosen, mine), "focus_0_leapfrog.png"),
                            (plot_vignettes(mine), f"focus_9_vignettes_{pol}.png")):
                f.savefig(fig / name, dpi=110)
                plt.close(f)
    return slcs


def ground_pixels(slc) -> tuple[float, float]:
    """Size of a pixel on the ground [m]: (azimuth, range)."""
    inc = np.radians(np.mean(slc.meta["incidence_deg"]))
    return slc.meta["azimuth_pixel_m"], slc.meta["range_pixel_m"] / np.sin(inc)


def multilook_square(slc, size_m: float = 25.0) -> tuple[np.ndarray, float, float]:
    """Average power in cells of about size_m x size_m. Returns (power, cell az, cell rg)."""
    da, dr = ground_pixels(slc)
    la, lr = max(1, round(size_m / da)), max(1, round(size_m / dr))
    nr, nc = slc.shape[0] // la, slc.shape[1] // lr
    p = np.abs(slc.data[:nr * la, :nc * lr]) ** 2
    return p.reshape(nr, la, nc, lr).mean(axis=(1, 3)), la * da, lr * dr


def swell_spectrum(slc, size_m: float = 25.0, max_wavelength_m: float = 1500.0):
    """2-D spectrum of the image brightness, averaged with a small Gaussian.
    Returns (spectrum, k_az, k_rg [cycles/m], dominant wavelength [m], direction [deg from range])."""
    from scipy.ndimage import gaussian_filter
    p, da, dr = multilook_square(slc, size_m)
    x = np.minimum(p, np.percentile(p, 99.5))                     # one ship must not hide the waves
    x = x / gaussian_filter(x, (0.6 * max_wavelength_m / da, 0.6 * max_wavelength_m / dr)) - 1
    x = (x - x.mean()) * np.outer(np.hanning(x.shape[0]), np.hanning(x.shape[1]))
    n = (max(512, x.shape[0]), max(512, x.shape[1]))
    S = np.fft.fftshift(np.abs(np.fft.fft2(x, n)) ** 2)
    ka, kr = np.fft.fftshift(np.fft.fftfreq(n[0], da)), np.fft.fftshift(np.fft.fftfreq(n[1], dr))
    S = gaussian_filter(S, (n[0] / x.shape[0] / 2, n[1] / x.shape[1] / 2))
    K = np.hypot(ka[:, None], kr[None, :])
    band = (K > 1 / max_wavelength_m) & (K < 1 / 80) & (kr[None, :] >= 0)
    i, j = np.unravel_index(np.argmax(np.where(band, S, 0)), S.shape)
    return S, ka, kr, float(1 / K[i, j]), float(np.degrees(np.arctan2(ka[i], kr[j])))


# ----------------------------------------------------------------------------- figures
def plot_leapfrog(every, chosen, slcs):
    ids = {(b.swath, b.number) for b in chosen}
    col = {"WV1": BLUE, "WV2": ORANGE}
    t0 = every[0].t_start
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), constrained_layout=True, width_ratios=[1.6, 1])
    inc = {s.meta["swath"]: np.mean(s.meta["incidence_deg"]) for s in slcs.values()}
    for b in every:
        km = np.array([b.t_start - t0, b.t_stop - t0]) * 6.8
        y = 0 if b.swath == "WV1" else 1
        ax[0].barh(y, np.ptp(km), left=km[0], height=0.35, color=col[b.swath],
                   alpha=1 if (b.swath, b.number) in ids else 0.3)
    order = sorted(every, key=lambda b: b.t_mid)
    ax[0].plot([(b.t_mid - t0) * 6.8 for b in order], [0 if b.swath == "WV1" else 1 for b in order], ls="--",
               color=GREY, lw=0.8, zorder=0)
    ax[0].set(yticks=[0, 1], yticklabels=["WV1 (steep)", "WV2 (shallow)"], ylim=(-0.6, 1.6),
              xlabel="distance along track [km]", title="'Leapfrog': one vignette every ~100 km, alternating beams\n"
                                                        "(solid = focused here)")
    ax[0].grid(axis="x", alpha=0.3)
    # the two looking angles
    h = 700.0
    ax[1].plot([-50, 700], [0, 0], color="0.3", lw=2)
    ax[1].plot(0, h, "s", color="0.2", ms=10)
    ax[1].text(15, h, "satellite, 700 km", va="center", fontsize=9)
    for name, a in inc.items():
        x = h * np.tan(np.radians(a * 0.89))                       # look angle < incidence: the Earth is round
        ax[1].plot([0, x], [h, 0], color=col[name], lw=2)
        ax[1].annotate(f"{name}\nincidence {a:.0f} deg", (x, 0), xytext=(-10 if name == "WV1" else 10, 14),
                       textcoords="offset points", ha="right" if name == "WV1" else "left", color=col[name], fontsize=9)
    ax[1].grid(alpha=0.2)
    ax[1].set(xlabel="ground distance from the track [km]", ylabel="km", title="Two looking angles", ylim=(-30, 760))
    fig.suptitle("Step 0 - Wave mode (WV): how the acquisition is organised")
    return fig


def plot_vignettes(slcs, max_n: int = 6):
    """The vignettes (top) and the spectrum of their brightness (bottom): the swell."""
    items = list(slcs.items())[:max_n]
    fig, axes = plt.subplots(2, len(items), figsize=(max(7, 4.3 * len(items)), 8.6), constrained_layout=True,
                             squeeze=False)
    for (key, s), a, b in zip(items, axes[0], axes[1]):
        p, da, dr = multilook_square(s)
        show_power(a, p, [0, p.shape[1] * dr / 1e3, p.shape[0] * da / 1e3, 0],
                   f"{s.meta['swath']} #{s.meta['vignette']}", lo=2, hi=99.5, aspect="equal", dyn_db=20)
        a.set(xlabel="ground range [km]", ylabel="azimuth [km]")
        S, ka, kr, wl, ang = swell_spectrum(s)
        d = db(S)
        lim = 5.0
        b.imshow(d, cmap="magma", vmin=-18, vmax=0, aspect="equal", origin="lower",
                 extent=[kr[0] * 1e3, kr[-1] * 1e3, ka[0] * 1e3, ka[-1] * 1e3])
        for w in (300, 600):
            b.add_patch(plt.Circle((0, 0), 1e3 / w, fill=False, color="white", ls=":", lw=1))
            b.text(0, 1e3 / w, f"{w} m", color="white", fontsize=8, ha="center", va="bottom")
        b.plot(1e3 / wl * np.cos(np.radians(ang)), 1e3 / wl * np.sin(np.radians(ang)), "o", mfc="none", mec=ORANGE,
               ms=14, mew=2)
        b.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="range wavenumber [cycles/km]",
              ylabel="azimuth wavenumber [cycles/km]",
              title=f"strongest period: {wl:.0f} m,\n{ang:+.0f} deg from the range direction")
    fig.suptitle("Wave mode: each vignette and the spectrum of its brightness (a pair of peaks = a swell)")
    return fig
