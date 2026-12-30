"""Figures of ships.py: one question each. `truth` is the list of the simulated ships."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from ..stripmap.viz import BLUE, GREY, ORANGE
from .interferogram_viz import GREEN
from .ships import Detection, bright, measure, score

RED = "#c22f2f"


def _db(x):
    return 10 * np.log10(np.maximum(x, 1e-12))


def _extent(d: Detection):
    n, k = d.intensity.shape
    return (0, k * d.cell_m[1] / 1000, n * d.cell_m[0] / 1000, 0)


def _km(d, row, col):
    """Lines and columns of the SLC -> (x, y) of the figures, in km."""
    return (col + 0.5) * d.cell_m[1] / d.looks[1] / 1000, (row + 0.5) * d.cell_m[0] / d.looks[0] / 1000


def _sea(ax, d, title, f=2, box=None):
    """Amplitude in dB. f: only every f-th pixel for the wide views, keeping the brightest so that no ship is lost."""
    x = d.intensity
    if f > 1:
        n, k = (v // f * f for v in x.shape)
        x = x[:n, :k].reshape(n // f, f, k // f, f).max(axis=(1, 3))
    x = _db(x)
    im = ax.imshow(x, cmap="gray", vmin=np.percentile(x, 1), vmax=np.percentile(x, 99.9) + 4, extent=_extent(d), interpolation="nearest")
    ax.set(title=title, xlabel="across the track, on the ground [km]", ylabel="along the track [km]")
    if box:
        ax.set(xlim=box[:2], ylim=box[2:])
    return im


def _around(d, ship, half_m):
    x, y = _km(d, ship["row"], ship["col"])
    h = half_m / 1000
    return (x - h, x + h, y + h, y - h)


def _calm_and_wind(d):
    """Two columns of the image, far from the front between them."""
    k = d.intensity.shape[1]
    return np.s_[:, k // 12:k // 4], np.s_[:, -k // 4:-k // 12]


def _fixed_threshold(d, part):
    """The best one for this part of the sea: what the detector would use if all the sea was like that."""
    return float(np.nanmedian(d.sea[part])) * d.threshold


def plot_sea(d: Detection, truth):
    """1. Can you see the ships?"""
    fig = plt.figure(figsize=(16, 9), constrained_layout=True)
    left, right = fig.subfigures(1, 2, width_ratios=[1.25, 1])
    ax = left.subplots()
    im = _sea(ax, d, f"{len(truth)} ships are in this image. How many do you see?\ncalm water on the left, wind on the right")
    left.colorbar(im, ax=ax, label="amplitude [dB]", shrink=0.7)
    chosen = [0, 1, 7, 2, 4, 10]
    for a, k in zip(right.subplots(3, 2).ravel(), chosen):
        s = truth[k]
        _sea(a, d, f"{s['length_m']} m, {'wind' if s['sea_db'] > -17 else 'calm'}", 1, _around(d, s, 300))
        a.set(xlabel="", ylabel="", xticks=[], yticks=[])
    right.suptitle("Six of them, 600 m wide windows\na ship = a few very bright points; a small boat = one or two pixels")
    return fig


def plot_fixed(d: Detection, truth):
    """2. Why not one threshold for the whole image?"""
    calm, wind = _calm_and_wind(d)
    t = [_fixed_threshold(d, calm), _fixed_threshold(d, wind)]
    fig = plt.figure(figsize=(16, 10), constrained_layout=True)
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.5])
    ax = top.subplots()
    s = truth[1]
    row = int(np.nanargmax(d.intensity[:, int(s["col"] / d.looks[1])]))       # the line of its brightest point
    x = (np.arange(d.intensity.shape[1]) + 0.5) * d.cell_m[1] / 1000
    ax.plot(x, _db(d.intensity[row]), color=GREY, lw=0.5, label="one line of the image")
    ax.plot(x, _db(d.sea[row]), color=BLUE, lw=2, label="mean of the sea around (ring)")
    ax.plot(x, _db(d.sea[row] * d.threshold), color=ORANGE, lw=2, label="CFAR threshold: follows the sea")
    for v, c, n in ((t[0], GREEN, "fixed threshold, fit for the calm"), (t[1], RED, "fixed threshold, fit for the wind")):
        ax.axhline(_db(v), color=c, ls="--", lw=1.5, label=n)
    ax.set(title="The wind makes the sea brighter: no horizontal line is right everywhere", xlabel="across the track, on the ground [km]",
           ylabel="amplitude [dB]", xlim=(0, x[-1]), ylim=(_db(np.nanmedian(d.sea[calm])) - 12, None))
    ax.legend(loc="lower right", ncols=3, fontsize=9)
    ax = bottom.subplots(1, 3)
    # fit for the calm: in the wind the false ships touch each other, so pixels are counted, not ships
    i, j = np.nonzero((d.intensity > t[0]) & (d.labels == 0))
    _sea(ax[0], d, f"fixed, fit for the calm\n{100 * np.mean(d.intensity[wind] > t[0]):.0f} % of the windy sea is called a ship")
    ax[0].plot((j + 0.5) * d.cell_m[1] / 1000, (i + 0.5) * d.cell_m[0] / 1000, ",", color=RED, alpha=0.5)
    labels, _ = bright(d.intensity / t[1], 1.0, d.threshold_grow / d.threshold)
    for a, ships, name in ((ax[1], measure(labels, d.intensity / t[1], d.looks, d.cell_m), "fixed, fit for the wind"), (ax[2], d.ships, "CFAR")):
        r = _score(d, ships, truth)
        _sea(a, d, f"{name}\nships found: {len(r['found'])} of {len(truth)}, false alarms: {len(r['false'])}")
        _circles(a, d, ships, truth, r)
    _legend(ax[2])
    return fig


def _score(d, ships, truth):
    from ..slc import SLC
    m = {"incidence_deg": [90.0], "azimuth_pixel_m": d.cell_m[0] / d.looks[0], "range_pixel_m": d.cell_m[1] / d.looks[1]}
    return score(ships, truth, SLC(None, m))


def _circles(ax, d, ships, truth, r):
    for which, items, c, mark, size in (("found", [truth[a] for a in r["found"]], GREEN, "o", 13), ("missed", [truth[a] for a in r["missed"]], ORANGE, "s", 13),
                                        ("false", [{"row": ships[b].row, "col": ships[b].col} for b in r["false"]], RED, "x", 6)):
        if items:
            x, y = np.array([_km(d, s["row"], s["col"]) for s in items]).T
            ax.plot(x, y, mark, ms=size, mfc="none", mec=c, mew=1.8, ls="none")


def _legend(ax):
    for c, mark, n in ((GREEN, "o", "found"), (ORANGE, "s", "missed"), (RED, "x", "false alarm")):
        ax.plot([], [], mark, mfc="none", mec=c, mew=1.8, ls="none", label=n)
    ax.legend(loc="lower left", fontsize=9)


def plot_windows(d: Detection, truth):
    """3. Where is the sea measured, and why is there a hole in the middle?"""
    big, small = truth[-2], truth[-1]
    fig, ax = plt.subplots(1, 3, figsize=(17, 6.2), constrained_layout=True)
    box = _around(d, {k: (big[k] + small[k]) / 2 for k in ("row", "col")}, 600)
    _sea(ax[0], d, "The sea is measured between the two squares (small boat)\nThe hole keeps the ship out of its own background", 1, box)
    x, y = _km(d, small["row"], small["col"])
    for half, c in ((d.guard, ORANGE), (d.ring, BLUE)):
        h, w = ((2 * v + 1) * s / 1000 for v, s in zip(half, d.cell_m))
        ax[0].add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fill=False, ec=c, lw=2))
    ax[0].plot(x, y, "+", color=ORANGE, ms=12, mew=2)
    lo = _db(np.nanpercentile(d.sea, 1))
    for a, v, t in ((ax[1], d.first_sea, "Mean of the ring, first pass: the big ship is in\nthe rings of its neighbours, the small boat included"),
                    (ax[2], d.sea, "Second pass, without what the first one found:\nthe sea alone")):
        im = a.imshow(_db(v), cmap="viridis", vmin=lo, vmax=lo + 8, extent=_extent(d), interpolation="nearest")
        a.set(title=t, xlim=box[:2], ylim=box[2:], xlabel="across the track, on the ground [km]")
        a.plot(x, y, "+", color=ORANGE, ms=12, mew=2)
    i, j = int(small["row"] / d.looks[0]), int(small["col"] / d.looks[1])
    peak = np.nanmax(d.intensity[i - 3:i + 4, j - 3:j + 4])
    for a, v in ((ax[1], d.first_sea), (ax[2], d.sea)):
        gain = _db(peak / v[i, j]) - _db(d.threshold)
        a.text(0.03, 0.04, f"small boat: {abs(gain):.0f} dB {'above' if gain > 0 else 'BELOW'} the threshold", transform=a.transAxes, color="w",
               fontsize=11, bbox=dict(fc="k", alpha=0.6, lw=0))
    fig.colorbar(im, ax=ax[1:], label="local mean of the sea [dB]", shrink=0.8)
    return fig


def plot_tail(d: Detection):
    """4. Where to put the threshold?"""
    from copy import copy
    speckle = copy(d.law)
    speckle.nu = np.inf
    r = d.ratio[(d.labels == 0) & np.isfinite(d.ratio)]
    fig, ax = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    t = np.linspace(0, d.threshold * 1.25, 300)
    laws = ((speckle, GREY, f"speckle only ({d.law.enl:.1f} looks)"), (d.law, ORANGE, f"speckle x waves (nu = {d.law.nu:.1f})"))
    ax[0].hist(r, bins=t[::3], density=True, color=BLUE, alpha=0.4, label="the sea of the image")
    for law, c, n in laws:
        ax[0].plot((t[1:] + t[:-1]) / 2, -np.diff(law.tail(t)) / np.diff(t), color=c, lw=2, label=n)
    ax[0].set(title="How bright is a pixel of sea, compared with its surroundings?\nBoth laws look right...", xlabel="r = pixel / mean of the ring",
              ylabel="density", xlim=(0, 6))
    ax[0].legend()
    share = 1 - np.searchsorted(np.sort(r), t, side="right") / r.size
    share[share < 3 / r.size] = np.nan
    ax[1].semilogy(t, share, color=BLUE, lw=4, alpha=0.4, label="the sea of the image")
    for law, c, n in laws:
        ax[1].semilogy(t, law.tail(t), color=c, lw=2, label=n)
    wrong = speckle.threshold(d.pfa)
    ax[1].axhline(d.pfa, color="k", lw=0.8, ls=":")
    ax[1].text(0.2, d.pfa * 0.8, f"chosen false alarm rate: {d.pfa:g}", fontsize=9, va="top")
    for v, c in ((wrong, GREY), (d.threshold, ORANGE)):
        ax[1].axvline(v, color=c, ls="--")
        ax[1].text(v, 0.5, f" T = {v:.1f}", color=c, va="top")
    ax[1].set(title=f"... but ships are searched in the tail, where they differ:\nwith the threshold of speckle alone, {float(d.law.tail(wrong)) / d.pfa:.0f} times "
              "more false alarms", xlabel="threshold T", ylabel="share of the sea above T", ylim=(d.pfa / 10, 1), xlim=(0, t[-1]))
    ax[1].legend(loc=(0.02, 0.25))
    return fig


def plot_grouping(d: Detection, truth):
    """5. From bright pixels to a ship"""
    fig, ax = plt.subplots(2, 4, figsize=(17, 9), constrained_layout=True)
    r = _score(d, d.ships, truth)
    chosen = sorted(r["found"], key=lambda a: -truth[a]["length_m"])
    for line, k in zip(ax, (chosen[1], chosen[len(chosen) // 2])):
        s, found = truth[k], d.ships[r["found"][k]]
        box = _around(d, s, max(60, 0.8 * s["length_m"]))
        _sea(line[0], d, f"a ship of {s['length_m']} m", 1, box)
        im = line[1].imshow(_db(np.nan_to_num(d.ratio)), cmap="magma", vmin=0, vmax=_db(d.threshold) * 2, extent=_extent(d), interpolation="nearest")
        line[1].set_title("ratio to the sea around")
        fig.colorbar(im, ax=line[1], label="dB", shrink=0.7)
        q = np.nan_to_num(d.ratio)
        line[2].imshow((q > d.threshold_grow).astype(int) + (q > d.threshold), cmap="Greys", vmin=0, vmax=2, extent=_extent(d), interpolation="nearest")
        line[2].set_title("black: above the threshold\ngrey: above the low one, for neighbours")
        line[3].imshow(np.where(d.labels > 0, d.labels == r["found"][k] + 1, np.nan), cmap="RdYlGn", vmin=-0.3, vmax=1.3, extent=_extent(d), interpolation="nearest")
        line[3].set_title(f"one group = one ship\nmeasured: {found.length_m:.0f} m x {found.width_m:.0f} m")
        a = np.radians(s["heading_deg"])
        u, v = np.array([[-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1]]) / 2000 * np.array([[s["length_m"]], [s["width_m"]]])
        x, y = _km(d, s["row"], s["col"])
        line[3].plot(x + u * np.sin(a) + v * np.cos(a), y + u * np.cos(a) - v * np.sin(a), color="k", lw=1.5, label="true outline")
        line[3].legend(loc="lower left", fontsize=9)
        for b in line:
            b.set(xlim=box[:2], ylim=box[2:], xlabel="", ylabel="", xticks=[], yticks=[])
    return fig


def plot_score(d: Detection, truth):
    """6. What was found, what was missed, and what does a stricter threshold change?"""
    fig = plt.figure(figsize=(16, 8.5), constrained_layout=True)
    left, right = fig.subfigures(1, 2, width_ratios=[1.2, 1])
    r = _score(d, d.ships, truth)
    a = left.subplots()
    _sea(a, d, f"ships found: {len(r['found'])} of {len(truth)}, false alarms: {len(r['false'])}\n({d.tested * d.pfa:.1f} false pixels expected)")
    _circles(a, d, d.ships, truth, r)
    _legend(a)
    ax = right.subplots(2, 1)
    for windy, c, n in ((False, BLUE, "calm water"), (True, ORANGE, "wind")):
        k = [i for i, s in enumerate(truth) if (s["sea_db"] > -17) == windy]
        size = np.array([truth[i]["length_m"] for i in k])
        hit = np.array([i in r["found"] for i in k])
        got = np.array([d.ships[r["found"][i]].length_m for i in k if i in r["found"]])
        ax[0].loglog(size[hit], got, "o", color=c, ms=8, label=f"{n}: found")
        ax[0].loglog(size[~hit], np.full((~hit).sum(), 6.5), "x", color=c, ms=9, mew=2, label=f"{n}: missed")
    ax[0].plot([8, 400], [8, 400], color=GREY, lw=1)
    ax[0].axhline(np.mean(d.cell_m), color=GREY, lw=0.8, ls=":")
    ax[0].text(400, np.mean(d.cell_m), "one pixel", ha="right", va="bottom", fontsize=9, color=GREY)
    ax[0].set(title="Which ones are missed? The small ones, and the wind hides more", xlabel="true length [m]", ylabel="measured length [m]")
    ax[0].legend(fontsize=9)
    rates = np.logspace(-9, -3, 13)
    hits, false = [], []
    for p in rates:
        labels, _ = bright(d.ratio, d.law.threshold(p), d.threshold_grow)
        q = _score(d, measure(labels, d.ratio, d.looks, d.cell_m), truth)
        hits.append(len(q["found"]))
        false.append(len(q["false"]))
    ax[1].semilogx(rates, hits, "o-", color=GREEN, label="ships found")
    ax[1].axvline(d.pfa, color=GREY, ls="--", lw=1)
    ax[1].set(title="The price of a lower threshold", xlabel="chosen false alarm rate, per pixel (dashed: used here)", ylabel="ships found", ylim=(0, len(truth)))
    b = ax[1].twinx()
    b.semilogx(rates, false, "s-", color=RED, label="false alarms")
    b.set_yscale("symlog", linthresh=1)
    b.set(ylabel="false alarms", ylim=(0, None))
    lines = ax[1].get_lines()[:1] + b.get_lines()
    ax[1].legend(lines, [v.get_label() for v in lines], loc="upper left", fontsize=9)
    return fig


# ----------------------------------------------------------------------------- land and map
def _mask_image(ax, mask, colour, extent, alpha=0.55):
    from matplotlib.colors import to_rgba
    rgba = np.zeros((*mask.shape, 4))
    rgba[mask] = to_rgba(colour, alpha)
    ax.imshow(rgba, extent=extent, interpolation="nearest")


def plot_land(d: Detection, mask, ships, naive=None):
    """7. Where is the land in the radar image? naive: what is found without any mask."""
    # a whole swath is much wider than long: one panel below the other
    wide = d.intensity.shape[1] * d.cell_m[1] > 1.8 * d.intensity.shape[0] * d.cell_m[0]
    fig, ax = plt.subplots(3, 1, figsize=(13, 16), constrained_layout=True) if wide else plt.subplots(1, 3, figsize=(18, 7), constrained_layout=True)
    f = max(1, max(d.intensity.shape) // 1500)
    size = [s * c / n / 1000 for s, c, n in zip(mask.step, d.cell_m, d.looks)]
    extent = (0, mask.land.shape[1] * size[1], mask.land.shape[0] * size[0], 0)
    whole = _extent(d)

    def dots(a, which):
        if which:
            x, y = np.array([_km(d, s.row, s.col) for s in which]).T
            a.plot(x, y, "o", ms=10, mfc="none", mec=ORANGE, mew=1.6, ls="none")
    if naive is None:
        _sea(ax[0], d, "the radar image, near range on the left", f)
    else:
        _sea(ax[0], d, f"Without a mask: {len(naive)} \"ships\"\nthe land is full of bright points", f)
        dots(ax[0], naive)
    _sea(ax[1], d, "The mask, in the geometry of the radar\nthe satellite is on the left: high ground leans towards it", f)
    lean = mask.land & ~mask.flat
    for m, c, n in ((mask.flat, GREEN, "land at the place a map gives"), (lean, RED, "sea on a map, but covered by high ground"),
                    (~mask.water & ~mask.land, ORANGE, f"margin of {mask.margin_m:.0f} m")):
        _mask_image(ax[1], m, c, extent)
        ax[1].plot([], [], "s", color=c, alpha=0.6, label=n)
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.1 if not wide else -0.15), ncols=3 if wide else 1, fontsize=9)
    _sea(ax[2], d, f"With the mask: {len(ships)} ships", f)
    _mask_image(ax[2], ~mask.water, "k", extent, 0.6)
    dots(ax[2], ships)
    for a in ax:
        a.set(xlim=whole[:2], ylim=whole[2:])
    return fig


def plot_map(g, positions, to_land, truth=None, ghosts=None):
    """8. Where are the ships? North up. g: the image on the map (mapping.Geocoded)."""
    from ..mapping_export import grey_range
    from ..mapping_viz import _coast, _content, _scale_bar, _show_image
    box = _content(g)
    fig, ax = plt.subplots(figsize=(12, 12 * min(1.3, max(0.5, (box[1] - box[0]) / (box[3] - box[2])))), constrained_layout=True)
    f = max(1, max(g.grid.shape) // 2000)
    _show_image(ax, g.power, f, grey_range(g.power))
    _coast(ax, g.height, f, box, "#4aa3ff")
    if truth:
        y, x = g.grid.pixel([s["lon"] for s in truth], [s["lat"] for s in truth])
        ax.plot(x, y, "+", color=GREEN, ms=16, mew=2, ls="none", label="true position (simulated)")
    if positions:
        y, x = g.grid.pixel(*np.array(positions).T)
        ghost = np.array([v is not None for v in ghosts or [None] * len(positions)])
        near = (np.array(to_land) < 500) & ~ghost
        for k, c, n in ((~near & ~ghost, ORANGE, "ship"), (near, "#e5c700", "ship less than 500 m from land: check it"),
                        (ghost, "#b5bac0", "perhaps the ghost of a very bright ship")):
            if k.any():
                ax.plot(x[k], y[k], "o", ms=13, mfc="none", mec=c, mew=2, ls="none", label=n)
        for k, (a, b) in enumerate(zip(x, y), 1):
            if len(positions) <= 60:
                ax.annotate(str(k), (a, b), (9, 7), textcoords="offset points", color="w", fontsize=10,
                            bbox=dict(fc="k", alpha=0.5, lw=0, pad=1))
    ax.plot([], [], color="#4aa3ff", label="coastline of the terrain model")
    ax.legend(loc="lower right", fontsize=9)
    _scale_bar(ax, g.grid.ground_step((g.grid.bounds[1] + g.grid.bounds[3]) / 2), box)
    ax.set(xlim=box[2:], ylim=box[1::-1], title=f"{len(positions)} detections on the map, north up")
    ax.set(xticks=np.linspace(*box[2:], 5), yticks=np.linspace(*box[:2], 5))
    ax.set_xticklabels([f"{g.grid.lonlat(0, v)[0]:.2f}°" for v in ax.get_xticks()])
    ax.set_yticklabels([f"{g.grid.lonlat(v, 0)[1]:.2f}°" for v in ax.get_yticks()])
    return fig


def plot_chips(chips, ships, positions, to_land, ghosts=None, most: int = 24):
    """9. Do they look like ships? The numbers are those of the map. chips: see ships_export.chip."""
    from .ships_export import CHIP_M
    ghosts = ghosts or [None] * len(ships)
    k = min(most, len(ships))
    cols = min(6, max(1, k))
    rows = max(1, -(-k // cols))
    fig, ax = plt.subplots(rows, cols, figsize=(2.7 * max(cols, 3), 3.3 * rows + 0.8), constrained_layout=True, squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    im = None
    for n, (a, x, s, (lon, lat), far, g) in enumerate(zip(ax.ravel(), chips, ships, positions, to_land, ghosts), 1):
        im = a.imshow(x, cmap="gray", vmin=-10, vmax=25, aspect=x.shape[1] / x.shape[0], interpolation="nearest")
        a.set_title(f"{n}: ~{s.length_m:.0f} m, {s.contrast_db:.0f} dB\n{lat:.4f}, {lon:.4f}" + (f"\n{far:.0f} m from land" if far < 500 else "")
                    + (f"\nghost of {g + 1}?" if g is not None else ""), fontsize=9)
    if im is not None:
        fig.colorbar(im, ax=ax, label="dB above the sea", shrink=0.8)
    fig.suptitle(f"{k} of {len(ships)} detections, {CHIP_M:.0f} m wide: do they look like ships?" if ships else "no ship found")
    return fig
