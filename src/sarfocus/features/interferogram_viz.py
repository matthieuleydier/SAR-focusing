"""Figures of the interferogram: one question per figure. Phase always in cyclic red-blue (colors.py), one colour cycle = one fringe."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ..colors import PHASE_CMAP
from ..stripmap.viz import BLUE, GREY, ORANGE
from .interferogram import Interferogram

GREEN = "#187a3d"
PHASE = dict(cmap=PHASE_CMAP, vmin=-np.pi, vmax=np.pi, interpolation="nearest")


def _thin(x, size: int = 1000):
    f = max(1, -(-max(x.shape) // size))
    return x[::f, ::f]


def _angle(z, size: int = 1000):
    """Phase, grey where there is no common image."""
    z = _thin(z, size)
    return np.ma.masked_where(z == 0, np.angle(z))


def _panels(ifg: Interferogram, n: int, width: float = 16.0, **kw):
    """n images side by side, or on top of each other when they are much wider than high."""
    az, rg = ifg.meta["cell_m"]
    ratio = ifg.z.shape[0] * az / (ifg.z.shape[1] * rg)
    if ratio < 0.4:
        return plt.subplots(n, 1, figsize=(width * 0.8, n * (width * 0.8 * ratio + 0.9) + 0.8), constrained_layout=True, **kw)
    return plt.subplots(1, n, figsize=(width, min(12, width / n * ratio + 1.9)), constrained_layout=True, **kw)


def _phase_bar(fig, im, ax, label="phase [rad]", **kw):
    b = fig.colorbar(im, ax=ax, ticks=[-np.pi, 0, np.pi], label=label, **{"shrink": 0.7, "pad": 0.01, **kw})
    b.set_ticklabels(["-π", "0", "π"])
    return b


def _axes(ax, ifg, title):
    ax.set_title(title, fontsize=11)
    ax.set(xlabel="slant range →", ylabel="azimuth (time) ↓", xticks=[], yticks=[], aspect=ifg.meta["cell_m"][0] / ifg.meta["cell_m"][1])


def _days(ifg):
    return " and ".join(str(ifg.meta[k].get("start_time") or ifg.meta[k].get("product") or "?")[:10] for k in ("ref", "sec"))


# ----------------------------------------------------------------------------- 1. the baselines
def draw_geometry(ax, b: dict):
    """The two satellites, seen along the flight. The angles are right, the lengths are not."""
    inc = np.radians(b["incidence_deg"])
    los, n = np.array([np.sin(inc), -np.cos(inc)]), np.array([np.cos(inc), np.sin(inc)])
    s1, p = np.array([0.0, 0.0]), 3.2 * los
    size = np.hypot(b["bn"], b["bpar"]) or 1.0
    vec = 1.15 * (b["bn"] * n + b["bpar"] * los) / size
    s2 = s1 + vec
    along = (vec @ los) * los
    ax.plot([p[0] - 2.4, p[0] + 1.0], [p[1], p[1]], color="0.35", lw=2)
    ax.fill_between([p[0] - 2.4, p[0] + 1.0], p[1], p[1] - 0.18, color="0.9")
    hill = np.linspace(-0.55, 0.55, 60)
    ax.fill_between(p[0] + hill, p[1], p[1] + 0.28 * np.exp(-(hill / 0.22) ** 2), color="0.75")
    for s, c, name in ((s1, BLUE, "first pass"), (s2, ORANGE, "second pass")):
        ax.plot(*zip(s, p), color=c, lw=1.6)
        ax.plot(*s, "s", color=c, ms=11, zorder=5)
        left = s[0] <= (s1[0] + s2[0]) / 2
        ax.annotate(name, s, xytext=(-12 if left else 12, 8), textcoords="offset points", ha="right" if left else "left", color=c, weight="bold")
    ax.annotate("", s1 + vec, s1 + along, arrowprops=dict(arrowstyle="<->", color=GREEN, lw=2, shrinkA=0, shrinkB=0))
    ax.plot(*zip(s1, s1 + along), color=GREY, lw=2, ls=":")
    mid = s1 + along + (vec - along) / 2
    ax.annotate(f"Bn = {b['bn']:+.0f} m", mid, xytext=(16, -24), textcoords="offset points", ha="left", color=GREEN, weight="bold", fontsize=12,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1), zorder=6)
    ax.plot([p[0]] * 2, [p[1], p[1] + 1.5], color=GREY, lw=1, ls="--")
    a = np.linspace(np.pi / 2, np.pi / 2 + inc, 30)
    ax.plot(p[0] + 1.1 * np.cos(a), p[1] + 1.1 * np.sin(a), color=GREY, lw=1)
    ax.text(p[0] + 0.05, p[1] + 1.2, f"incidence {b['incidence_deg']:.0f}°", color=GREY, fontsize=9)
    ax.text(p[0] - 2.3, p[1] + 0.12, f"{b['range_m'] / 1e3:.0f} km away", color=GREY, fontsize=9)
    ax.set_aspect("equal")
    ax.margins(0.12)
    ax.axis("off")


def plot_baselines(ifg: Interferogram):
    """How far apart were the satellites, and what does it change?"""
    b, lam = ifg.baseline, ifg.meta["wavelength_m"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.6), constrained_layout=True, width_ratios=[1.15, 1, 1])
    draw_geometry(ax[0], b)
    ax[0].set_title("The two passes, seen along the flight\n(angles are right, lengths are not to scale)", fontsize=11)

    k = lam * b["range_m"] * np.sin(np.radians(b["incidence_deg"])) / 2
    x = np.linspace(5, max(400, 1.3 * abs(b["bn"])), 300)
    ax[1].plot(x, k / x, color=GREEN, lw=2)
    top = min(1000, max(400, 1.5 * k / max(abs(b["bn"]), 1)))
    if b["height_of_ambiguity"]:
        ax[1].plot(abs(b["bn"]), b["height_of_ambiguity"], "o", color=GREEN, ms=10, clip_on=False)
        ax[1].annotate(f"this pair: 1 fringe = {b['height_of_ambiguity']:.0f} m", (abs(b["bn"]), b["height_of_ambiguity"]), xytext=(12, 22),
                       textcoords="offset points", weight="bold", color=GREEN)
    ax[1].set(xlabel="|Bn| [m]", ylabel="height that makes one fringe [m]", ylim=(0, top), xlim=(0, x[-1]),
              title="Bn: how sensitive to the relief?\nlarge Bn = many fringes on the mountains")
    ax[1].title.set_fontsize(11)
    ax[1].grid(alpha=0.3)

    d = np.linspace(0, max(60, 1.4 * abs(b["bt_days"])), 200)
    for tau, name, c in ((400, "rock, houses", BLUE), (60, "meadows", GREEN), (12, "crops, forest", ORANGE)):
        ax[2].plot(d, np.exp(-d / tau), color=c, lw=2)
        at = 0.62 * d[-1]
        ax[2].annotate(name, (at, np.exp(-at / tau)), xytext=(0, 5), textcoords="offset points", color=c, fontsize=9)
    ax[2].axvline(abs(b["bt_days"]), color="0.2", lw=1.5)
    ax[2].annotate(f"Bt = {b['bt_days']:+.0f} days", (abs(b["bt_days"]), 0.03), xytext=(6, 0), textcoords="offset points", weight="bold")
    ax[2].set(xlabel="|Bt| [days]", ylabel="coherence", ylim=(0, 1.02), xlim=(0, d[-1]),
              title="Bt: how much did the ground change?\n(an illustration, not measured here)")
    ax[2].title.set_fontsize(11)
    ax[2].grid(alpha=0.3)
    near = f", from {b['bn_near']:+.0f} m at near range to {b['bn_far']:+.0f} m at far range"
    fig.suptitle(f"{_days(ifg)}:  Bn = {b['bn']:+.0f} m{near};  Bpar = {b['bpar']:+.0f} m;  Bt = {b['bt_days']:+.1f} days", fontsize=12)
    return fig


# ----------------------------------------------------------------------------- 2. coregistration
def plot_coregistration(ifg: Interferogram):
    """Do the pixels of both images show the same ground?"""
    o = ifg.offsets
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    c = ax[0].scatter(o.col, o.row, c=o.coherence, cmap="viridis", vmin=0, vmax=1, s=60, edgecolor=np.where(o.used, "black", "none"))
    fig.colorbar(c, ax=ax[0], label="likeness of the patch (coherence)")
    ax[0].invert_yaxis()
    ax[0].set(xlabel="column", ylabel="line", title="Small patches compared in both images\n(black circle: used; the others changed too much, or are water)")
    u = o.used
    ax[1].axhline(0, color=GREY, lw=0.8)
    ax[1].axvline(0, color=GREY, lw=0.8)
    if u.any():
        ax[1].plot(o.d_col[u], o.d_row[u], "o", color=BLUE, ms=5, alpha=0.7)
    ax[1].add_patch(plt.Circle((ifg.meta["shift_px"][1], ifg.meta["shift_px"][0]), 0.1, fill=False, color=ORANGE, lw=2))
    m = max(0.3, 1.2 * np.abs([o.d_col[u], o.d_row[u]]).max()) if u.any() else 1
    ax[1].set(xlim=(-m, m), ylim=(-m, m), aspect="equal", xlabel="columns", ylabel="lines",
              title="Shift left after the prediction from the orbits\n(orange circle: 1/10 pixel, " + ("a first step: see next)" if o.seams else "what we need)"))
    ax[1].grid(alpha=0.3)
    d = np.linspace(-1.5, 1.5, 301)
    f = np.linspace(-0.5, 0.5, 400)
    w = 0.54 + 0.46 * np.cos(2 * np.pi * f)
    loss = np.abs((np.exp(2j * np.pi * np.outer(d * 0.7, f)) * w**2).sum(1)) / (w**2).sum()
    ax[2].plot(d, loss, color=BLUE, lw=2)
    ax[2].axvspan(-0.1, 0.1, color=ORANGE, alpha=0.3)
    ax[2].set(xlabel="error of alignment [pixels]", ylabel="best possible coherence", ylim=(0, 1.02),
              title="Why 1/10 pixel?\n(a band of 0.7 cycle per pixel, Hamming window)")
    ax[2].grid(alpha=0.3)
    for a in ax:
        a.title.set_fontsize(11)
    return fig


# ----------------------------------------------------------------------------- 2b. IW, EW: the seams of the bursts
def plot_seams(ifg: Interferogram, wrong: float = 0.02):
    """Why does IW need 1/1000 line? wrong: error of alignment [lines] shown as an example."""
    s = ifg.offsets.seams
    la, lr = ifg.looks
    n, k = ifg.z.shape
    fig, ax = plt.subplots(1, 4, figsize=(18, 5.8), constrained_layout=True, width_ratios=[0.9, 1, 1, 1.1])
    f = s.doppler[:n]
    y = np.arange(n) * la
    edges = [0, *(int(v) // la for v in s.line), n]
    for a, b in zip(edges[:-1], edges[1:]):
        ax[0].plot(f[a:b], y[a:b], color=BLUE, lw=2)
        if b - a > n / 4:
            ax[0].text(np.mean(f[a:b]) - s.prf, (y[a] + y[b - 1]) / 2, "one burst  ", ha="right", va="center", color=BLUE, fontsize=9)
    ax[0].axvspan(-s.prf / 2, s.prf / 2, color=GREY, alpha=0.2, lw=0)
    ax[0].text(-s.prf / 2, 0.72 * n * la, f"grey: all that \n{s.prf:.0f} lines/s can hold ", ha="right", va="center", color="0.3", fontsize=8)
    ax[0].set(ylim=(n * la, 0), xlabel="Doppler centroid [Hz]", ylabel="line (time) ↓",
              title=f"The beam rotates: the Doppler runs,\nand jumps by {abs(s.doppler_gap):.0f} Hz at each seam")
    error = np.exp(2j * np.pi * f * wrong / s.prf)[:, None]
    for a, z, t in ((ax[1], ifg.filtered * error, f"If the images were {1000 * wrong:.0f}/1000 line apart ({100 * wrong * ifg.meta['cell_m'][0] / la:.0f} cm):\n"
                     f"false slopes, jumps of {2 * np.pi * abs(s.doppler_gap) * wrong / s.prf:.1f} rad"),
                    (ax[2], ifg.filtered, "This interferogram (relief removed):\nthe seams should be invisible")):
        im = a.imshow(_angle(z), extent=[0, k * lr, n * la, 0], **PHASE)
        a.set(xticks=[], yticks=s.line, yticklabels=["seam"] * s.line.size, xlabel="slant range →", title=t, aspect="auto")
    _phase_bar(fig, im, ax[1:3])
    good = s.weight > 0.03
    for v, c, name in ((s.before, ORANGE, "after the patches (step 2)"), (s.after, BLUE, "after the seams (step 2b)")):
        if v is s.after and not s.corrected:
            continue
        for i, row in enumerate(v):
            ax[3].plot(s.col[good[i]], row[good[i]], "o", color=c, ms=5, alpha=0.8, label=name if i == 0 else None)
    m = max(0.3, 1.2 * np.abs(s.before[good]).max()) if good.any() else 0.3
    ax[3].axhline(0, color=GREY, lw=0.8)
    ax[3].set(ylim=(-m, m), xlim=(0, k * lr), xlabel="column", ylabel="phase jump at the seams [rad]",
              title=f"Measured where two bursts saw the same ground\n({s.shared.min()} lines at each seam)")
    ax[3].secondary_yaxis("right", functions=(lambda v: 1000 * v * s.lines_per_radian, lambda v: v / 1000 / s.lines_per_radian)).set_ylabel(
        "error of alignment [1/1000 line]")
    ax[3].legend(loc="lower right", fontsize=9)
    ax[3].grid(alpha=0.3)
    for a in ax:
        a.title.set_fontsize(10.5)
    return fig


# ----------------------------------------------------------------------------- 3. why multiply?
def _good_crop(ifg: Interferogram, size: int):
    """Where to zoom: the most coherent place (in averaged pixels)."""
    from scipy.ndimage import uniform_filter
    la, lr = ifg.looks
    half = [max(1, min(size // (2 * k), n // 2 - 1)) for k, n in zip((la, lr), ifg.z.shape)]
    c = uniform_filter(ifg.coherence, [2 * h for h in half], mode="constant")
    c = c[half[0]:-half[0], half[1]:-half[1]]
    i, j = np.unravel_index(np.argmax(c), c.shape)
    return i, j, half


def plot_why(ifg: Interferogram, ref, sec_aligned):
    """One phase is noise. Why is the difference of two not? sec_aligned(rows, cols): the second image on the first."""
    i, j, half = _good_crop(ifg, 240)
    la, lr = ifg.looks
    rows, cols = np.arange(i * la, (i + 2 * half[0]) * la), np.arange(j * lr, (j + 2 * half[1]) * lr)
    x, y = np.asarray(ref.data[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]), sec_aligned(rows, cols)
    fig, ax = plt.subplots(1, 4, figsize=(17, 5), constrained_layout=True)
    z = x * np.conj(y)
    near = ifg.raw()[i:i + 2 * half[0], j:j + 2 * half[1]]
    for a, v, t in zip(ax, (x, y, z, near),
                       ("phase of the first image\n(speckle: looks like noise)", "phase of the second image\n(looks like another noise)",
                        "their difference, s1 × conj(s2)\nthe noise was the same: fringes!", f"the same, averaged {la} × {lr}\n(step 3)")):
        im = a.imshow(np.angle(v), aspect="auto", **PHASE)
        a.set_title(t, fontsize=11)
        a.set(xticks=[], yticks=[])
    _phase_bar(fig, im, ax)
    fig.suptitle(f"The same {rows.size} × {cols.size} pixels, at full resolution: subtracting two noises gives a measurement of distance", fontsize=12)
    return fig


# ----------------------------------------------------------------------------- 4, 5: peeling the phase
def plot_flat_earth(ifg: Interferogram):
    """Where do most fringes come from?"""
    fig, ax = _panels(ifg, 3)
    flat = np.exp(1j * (ifg.flat + ifg.ramp))
    turns = np.ptp(ifg.flat + ifg.ramp) / (2 * np.pi)
    for a, v, t in zip(ax, (ifg.raw(), flat, ifg.flattened()),
                       ("s1 × conj(s2): all the fringes", f"computed: what a flat sea would give\n({turns:.0f} fringes, nothing to learn from them)",
                        "difference: the relief appears")):
        im = a.imshow(_angle(v), **PHASE)
        _axes(a, ifg, t)
    _phase_bar(fig, im, ax)
    fig.suptitle("Flat earth: the distance to both satellites changes across the image, even without any mountain", fontsize=12)
    return fig


def plot_relief(ifg: Interferogram):
    """Are the fringes really the relief?"""
    fig, ax = _panels(ifg, 3)
    ha = ifg.baseline["height_of_ambiguity"]
    for a, v, t in zip(ax, (ifg.flattened(), np.exp(1j * ifg.topo), ifg.z),
                       ("measured", "computed from the terrain model" + (f"\n(one fringe every {ha:.0f} m of height)" if ha else ""),
                        "difference: what the relief does not explain\n(movement, atmosphere, errors, noise)")):
        im = a.imshow(_angle(v), **PHASE)
        _axes(a, ifg, t)
    _phase_bar(fig, im, ax)
    fig.suptitle("Relief: each colour cycle is a contour line, seen by the radar and predicted by the terrain model", fontsize=12)
    return fig


def plot_coherence(ifg: Interferogram):
    """Where can the phase be trusted? And what does the filter do?"""
    fig, ax = _panels(ifg, 3)
    im = ax[0].imshow(_thin(ifg.coherence), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    _axes(ax[0], ifg, f"coherence ({ifg.meta['coherence_land']:.2f} on average on land)\nwhite: the phase is reliable; black: noise")
    fig.colorbar(im, ax=ax[0], shrink=0.7, pad=0.01)
    for a, v, t in ((ax[1], ifg.z, "phase before the filter"), (ax[2], ifg.filtered, "after (Goldstein): smoother where it is clean,\nstill noise where there is no coherence")):
        im = a.imshow(_angle(v), **PHASE)
        _axes(a, ifg, t)
    _phase_bar(fig, im, ax[2])
    return fig


# ----------------------------------------------------------------------------- 7. the result
def blend(z, power, coherence, limit: float = 0.0) -> np.ndarray:
    """RGB: colour = phase, brightness = amplitude; grey where the coherence is under `limit`."""
    d = 10 * np.log10(np.maximum(np.nan_to_num(power), 1e-30))
    ok = np.isfinite(power) & (power > 0)
    lo, hi = np.percentile(d[ok], [2, 99]) if ok.any() else (0, 1)
    g = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)[..., None]
    rgb = plt.get_cmap(PHASE_CMAP)((np.angle(np.nan_to_num(z)) / (2 * np.pi)) + 0.5)[..., :3]
    out = np.where((coherence > limit)[..., None], rgb * (0.45 + 0.55 * g), g * 0.8)
    return np.where(ok[..., None], out, 1.0)


def plot_result(ifg: Interferogram, on_map=None, limit: float = 0.35):
    """The result, north up. on_map: dict of images on the map (z, topo_z, power, coherence, grid)."""
    b, lam = ifg.baseline, ifg.meta["wavelength_m"]
    if on_map is None:
        fig, ax = _panels(ifg, 2)
        coh, p = ifg.coherence, ifg.power1
        images = (ifg.filtered * np.exp(1j * ifg.topo), ifg.filtered)
    else:
        from ..mapping_viz import _frame
        g = on_map["grid"]
        s = on_map["box"]
        ratio = (s[1] - s[0]) / (s[3] - s[2])
        n = (2, 1) if ratio < 0.4 else (1, 2)
        fig, ax = plt.subplots(*n, figsize=(16, min(14, 16 * n[0] / n[1] * ratio + 1.8)), constrained_layout=True)
        coh, p = np.nan_to_num(on_map["coherence"]), on_map["power"]
        images = (on_map["relief"], on_map["z"])
    ha = b["height_of_ambiguity"]
    names = ("Fringes of the relief" + (f": 1 colour cycle = {ha:.0f} m of height" if ha else ""),
             f"Relief removed: 1 colour cycle = {100 * lam / 2:.1f} cm towards the satellite")
    f = max(1, -(-max(coh.shape) // 1400))
    for a, z, t in zip(ax, images, names):
        rgb = blend(z[::f, ::f], p[::f, ::f], coh[::f, ::f], limit)
        if on_map is None:
            a.imshow(rgb, interpolation="nearest")
            _axes(a, ifg, t)
        else:
            a.imshow(rgb, interpolation="nearest", extent=[-0.5, coh.shape[1] - 0.5, coh.shape[0] - 0.5, -0.5])
            _frame(a, g, s)
            a.set_title(t, fontsize=12)
    im = plt.cm.ScalarMappable(plt.Normalize(-np.pi, np.pi), PHASE_CMAP)
    _phase_bar(fig, im, ax)
    fig.suptitle(f"{_days(ifg)}:  Bn {b['bn']:+.0f} m, Bt {b['bt_days']:+.0f} days.  Brightness = amplitude, grey = coherence under {limit:g}", fontsize=12)
    return fig


# ----------------------------------------------------------------------------- choosing a pair
def plot_network(group: dict):
    """Every image of one orbit, placed by its date and its Bn; a line = a possible pair. group: see pairs.py."""
    im = group["images"]
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    at = {i["product"]: (i["bt_days"], i["bn"]) for i in im}
    for p in group["pairs"]:
        (x0, y0), (x1, y1) = at[p["a"]], at[p["b"]]
        ax.plot([x0, x1], [y0, y1], color=GREY, lw=1, alpha=0.6, zorder=1)
        if len(group["pairs"]) <= 10:
            ax.annotate(f"Bn {p['bn']:+.0f} m, Bt {p['bt_days']:.0f} d", ((x0 + x1) / 2, (y0 + y1) / 2), fontsize=8, ha="center", color="0.3",
                        bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.scatter(*zip(*at.values()), s=90, color=BLUE, zorder=3)
    for i in im:
        ax.annotate(i["date"], at[i["product"]], xytext=(0, 10), textcoords="offset points", ha="center", weight="bold", fontsize=9)
    ax.margins(0.15, 0.25)
    ax.set(xlabel="days after the first image (Bt)", ylabel="Bn, with respect to the first image [m]",
           title=f"{group['name']}: which pair? Close from left to right = little change; close from top to bottom = few relief fringes")
    ax.grid(alpha=0.3)
    return fig


