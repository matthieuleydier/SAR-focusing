"""Figures of the geocoding: from the radar image to the map, one question per figure."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, ListedColormap
from scipy.ndimage import uniform_filter

from .catalog.geoid import geoid_height
from .geocode import ground_to_radar
from .geocode_viz import AOI_COLOUR, _number
from .mapping import LAYOVER, SHADOW, Geocoded, MapGrid, ReliefCheck, detail_zoom, ground_pixel, read_detail
from .mapping_export import grey_range
from .stripmap.rda import quicklook
from .stripmap.viz import BLUE, ORANGE, show_power

MAX = 900                            # pixels on the longest side of a map, in a figure


# ----------------------------------------------------------------------------- drawing on the map grid
def _thin(g: Geocoded, size: int = MAX) -> int:
    return max(1, -(-max(g.grid.shape) // size))


def _shade(h, step):
    return LightSource(azdeg=315, altdeg=45).hillshade(h, vert_exag=1.5, dx=step, dy=step)


def _frame(ax, grid: MapGrid, box=None):
    """Longitudes and latitudes along the axes. box = (row0, row1, col0, col1)."""
    r0, r1, c0, c1 = box or (0, grid.shape[0], 0, grid.shape[1])
    ax.set_xlim(c0, c1)
    ax.set_ylim(r1, r0)
    w, n = grid.lonlat(r0, c0)
    e, s = grid.lonlat(r1, c1)

    def ticks(a, b, count):
        step = next(k for k in np.outer(10.0 ** np.arange(-4, 2), [1, 2, 5]).ravel() if (b - a) / k <= count)
        return np.arange(np.ceil(a / step), np.floor(b / step) + 1) * step, max(0, int(np.ceil(-np.log10(step) - 1e-9)))
    lon, k = ticks(w, e, 5)
    ax.set_xticks(grid.pixel(lon, np.full(lon.shape, n))[1], [f"{v:.{k}f}" for v in lon])
    lat, k = ticks(s, n, 6)
    ax.set_yticks(grid.pixel(np.full(lat.shape, w), lat)[0], [f"{v:.{k}f}" for v in lat])
    ax.set(xlabel="longitude [deg]", ylabel="latitude [deg]")
    ax.set_aspect("equal")


def _show(ax, x, f, **kw):
    """An array of the map grid, thinned by f."""
    ny, nx = x.shape
    return ax.imshow(x[::f, ::f], extent=[-0.5, nx - 0.5, ny - 0.5, -0.5], interpolation="nearest", **kw)


def _mean(x, f):
    """Average of f x f pixels, ignoring those without image."""
    n0, n1 = x.shape[0] // f, x.shape[1] // f
    b = x[:n0 * f, :n1 * f].reshape(n0, f, n1, f)
    ok = np.isfinite(b)
    n = ok.sum(axis=(1, 3))
    return np.where(n > 0, np.where(ok, b, 0).sum(axis=(1, 3)) / np.maximum(n, 1), np.nan)


def _show_image(ax, power, f, levels):
    p = _mean(power, f)
    ny, nx = power.shape
    with np.errstate(divide="ignore", invalid="ignore"):
        ax.imshow(10 * np.log10(p), cmap="gray", vmin=levels[0], vmax=levels[1], interpolation="nearest",
                  extent=[-0.5, p.shape[1] * f - 0.5, p.shape[0] * f - 0.5, -0.5])


def _coast(ax, h, f, box=None, colour=AOI_COLOUR):
    """The coastline of the terrain, or its contour lines where there is no sea."""
    r0, r1, c0, c1 = box or (0, h.shape[0], 0, h.shape[1])
    s = np.s_[r0:r1:f, c0:c1:f]
    y, x = np.arange(r0, r1, f), np.arange(c0, c1, f)
    z = h[s]
    if min(z.shape) < 2:
        return "terrain"
    if z.min() < 0.5 < z.max():
        ax.contour(x, y, z, [0.5], colors=colour, linewidths=0.9)
        return "coastline"
    if np.ptp(z) > 5:
        ax.contour(x, y, z, np.linspace(z.min(), z.max(), 8)[1:-1], colors=colour, linewidths=0.6)
    return "contour lines"


def _scale_bar(ax, step, box):
    r0, r1, c0, c1 = box
    km = next((k for k in (50, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1) if k * 1000 / step < 0.3 * (c1 - c0)), 0.1)
    n = km * 1000 / step
    x, y = c0 + 0.05 * (c1 - c0), r1 - 0.05 * (r1 - r0)
    ax.plot([x, x + n], [y, y], color="white", lw=6, solid_capstyle="butt", zorder=8)
    ax.plot([x, x + n], [y, y], color="black", lw=3, solid_capstyle="butt", zorder=9)
    ax.text(x + n / 2, y - 0.015 * (r1 - r0), f"{km:g} km", ha="center", va="bottom", fontsize=9, zorder=9,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))


def _content(g: Geocoded, margin: float = 0.03):
    """The part of the grid that has an image."""
    rows, cols = np.flatnonzero(g.inside.any(axis=1)), np.flatnonzero(g.inside.any(axis=0))
    m = int(margin * max(np.ptp(rows), np.ptp(cols)))
    return (max(0, rows[0] - m), min(g.grid.shape[0], rows[-1] + m + 1),
            max(0, cols[0] - m), min(g.grid.shape[1], cols[-1] + m + 1))


def _panels(g: Geocoded, n: int, size, wide_rows: int):
    """n panels side by side; on several rows when the image is much wider than high (a whole Stripmap swath)."""
    b = _content(g)
    ratio = (b[3] - b[2]) / (b[1] - b[0])
    if ratio < 1.6:
        fig, ax = plt.subplots(1, n, figsize=size, constrained_layout=True)
    else:
        cols = -(-n // wide_rows)
        fig, ax = plt.subplots(wide_rows, cols, figsize=(14 if cols == 1 else 20, wide_rows * ((12 if cols == 1 else 9) / ratio + 1.3)),
                               constrained_layout=True)
    return fig, np.ravel(ax)


def _step(g: Geocoded) -> float:
    return g.grid.ground_step((g.grid.bounds[1] + g.grid.bounds[3]) / 2)


def _radar_pixel(g: Geocoded, lon, lat, h):
    t, r, _ = ground_to_radar(g.radar.orbit, lon, lat, h)
    return g.radar.pixel(t, r)


# ----------------------------------------------------------------------------- 1. the question
def _landmarks(g: Geocoded):
    """The highest point, and one low point in each other direction: (row, col) on the map."""
    f = _thin(g, 500)
    h, ok = g.height[::f, ::f], g.inside[::f, ::f]
    edge = np.isfinite(np.pad(g.row[::f, ::f], 8, constant_values=np.nan))
    ok = ok & edge[:-16, 8:-8] & edge[16:, 8:-8] & edge[8:-8, :-16] & edge[8:-8, 16:]
    if not ok.any():
        ok = g.inside[::f, ::f]
    y, x = np.nonzero(ok)
    v = h[ok]
    k = int(np.argmax(v))
    out = [(y[k], x[k])]
    size = np.sqrt(ok.sum())
    land = v > 0.5 if (v > 0.5).mean() > 0.05 else np.ones(v.size, bool)
    for _ in range(3):                                         # far from the others, and low
        d = np.min([np.hypot(y - a, x - b) for a, b in out], axis=0) / size
        out.append((y[(i := int(np.argmax(np.where(land, np.minimum(d, 0.6) - 0.3 * v / max(1, v.max()), -9))))], x[i]))
    return [(int(a) * f, int(b) * f) for a, b in out]


def plot_question(g: Geocoded, slc):
    """Where is each place of the map in the radar image? Four places followed, one cut through the relief."""
    pts = _landmarks(g)
    box, step, f = _content(g), _step(g), _thin(g)
    fig, ax = _panels(g, 3, (19, 6.6), 3)

    # (a) the map
    a = ax[0]
    ny, nx = g.height.shape
    a.imshow(_shade(g.height[::f, ::f], step * f), extent=[-0.5, nx - 0.5, ny - 0.5, -0.5], cmap="gray", vmin=-0.2, vmax=1.1)
    a.imshow(np.where(g.inside, 1.0, np.nan)[::f, ::f], extent=[-0.5, nx - 0.5, ny - 0.5, -0.5], cmap=ListedColormap([BLUE]), alpha=0.13)
    rgb = [g.grid.lonlat(i, j) for i, j in pts]
    lon, lat = (np.array(v, float) for v in zip(*rgb))
    h = np.array([g.height[i, j] for i, j in pts], float)
    for k, (i, j) in enumerate(pts):
        _number(a, j, i, k)
        a.annotate(f"{h[k]:.0f} m", (j, i), xytext=(11, 5), textcoords="offset points", fontsize=9, zorder=7,
                   bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1))
    _frame(a, g.grid, box)
    a.set_title("1. Start from the map: a place and its height\n(blue: what the image covers)")

    # (b) a cut along the wave, through the highest point
    b = ax[1]
    (i0, j0), (e, n) = pts[0], g.away
    half = max(20 * step, 2.4 * h[0] / np.tan(np.radians(g.incidence_deg)))
    s = np.linspace(-half, half, 400)
    ii = np.clip(np.rint(i0 - s * n / step).astype(int), 0, ny - 1)
    jj = np.clip(np.rint(j0 + s * e / step).astype(int), 0, nx - 1)
    z = g.height[ii, jj]
    inc = np.radians(g.incidence_deg)
    low = min(0.0, float(z.min()))
    b.fill_between(s, low, z, color="0.82")
    b.plot(s, z, color="0.35", lw=1.5)
    top = float(h[0])
    x_flat = -top / np.tan(inc)                                 # same distance to the radar, at sea level
    if top > 5:
        for k in (-1, 0, 1):                                    # wave fronts: perpendicular to the ray
            c = k * 0.5 * half
            yy = np.array([0, max(1.5 * top, 1)])
            b.plot(c + x_flat + yy / np.tan(inc), yy, color=BLUE, lw=2 if k == 0 else 0.8, ls="-" if k == 0 else ":",
                   label="same distance to the radar" if k == 0 else None)
        b.annotate("", xy=(x_flat, -0.06 * top), xytext=(0, -0.06 * top),
                   arrowprops=dict(arrowstyle="-|>", color=AOI_COLOUR, lw=2), annotation_clip=False)
        b.text(x_flat / 2, -0.1 * top, f"{abs(x_flat):.0f} m", color=AOI_COLOUR, ha="center", va="top", fontweight="bold")
        b.plot(x_flat, 0, "o", ms=10, mfc="white", mec=AOI_COLOUR, mew=2, zorder=6,
               label="where a flat Earth would put it")
        _number(b, 0, top, 0)
        b.set_ylim(-0.45 * top, 2.3 * top)
        x1, y1, k = -0.75 * half, 1.1 * top, 0.5 * top             # the ray: perpendicular to the fronts
        b.annotate("", xy=(x1, y1), xytext=(x1 - k * np.sin(inc), y1 + k * np.cos(inc)), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.5))
        b.text(x1 + 0.03 * half, y1 + 0.2 * top, "the wave", color=BLUE)
        b.set_aspect("equal")
        b.legend(loc="upper right", fontsize=8, frameon=False)
    b.set(title=f"2. Why the height matters: a summit is as close as\na place at sea level nearer to the radar "
                f"(incidence {g.incidence_deg:.0f} deg)", xlabel="distance on the ground, away from the radar [m]",
          ylabel="height [m]", xlim=(-half, half))
    b.grid(alpha=0.25)

    # (c) the radar image
    c = ax[2]
    rows, cols = slc.shape
    asp = slc.ground_aspect()
    fa = max(1, round(max(rows * asp, cols) / MAX / asp))
    fr = max(1, round(max(rows * asp, cols) / MAX))
    show_power(c, quicklook(slc.data, max_rows=max(1, rows // fa), max_cols=max(1, cols // fr)),
               [-0.5, cols - 0.5, rows - 0.5, -0.5], "", lo=2, hi=99.5, aspect=asp)
    sea = geoid_height(lon, lat)
    i1, j1 = _radar_pixel(g, lon, lat, h + sea)
    i2, j2 = _radar_pixel(g, lon, lat, sea)
    for k in range(len(pts)):
        c.annotate("", xy=(j1[k], i1[k]), xytext=(j2[k], i2[k]), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2))
        c.plot(j2[k], i2[k], "o", ms=9, mfc="none", mec=ORANGE, mew=2)
        _number(c, j1[k], i1[k], k)
    c.set(xlim=(-0.5, cols - 0.5), ylim=(rows - 0.5, -0.5), xlabel="column (distance, near range on the left)", ylabel="line (time)",
          title="3. Where is it in the radar image? Orbit + zero Doppler\n(circle: if it were at sea level)")
    fig.suptitle("Geocoding 1 - For each pixel of the map: which pixel of the radar image?")
    return fig


# ----------------------------------------------------------------------------- 2. the table
def plot_table(g: Geocoded, flat: Geocoded):
    """The answer for every pixel of the map: line, column, and how far the relief moves it."""
    f, box = _thin(g, 700), _content(g)
    fig, ax = _panels(g, 4, (22, 4.9), 2)
    h = np.where(g.inside, g.height, np.nan)
    im = _show(ax[0], h, f, cmap="terrain", vmin=-0.35 * np.nanmax(h) if np.nanmax(h) > 0 else -1)
    fig.colorbar(im, ax=ax[0], shrink=0.8, label="m")
    ax[0].set_title("terrain: height above the sea")
    for a, x, name in ((ax[1], g.row, "line (time)"), (ax[2], g.col, "column (distance)")):
        im = _show(a, x, f, cmap="viridis")
        v = np.nanpercentile(x, [0, 100])
        y = x[::f, ::f]
        a.contour(np.arange(y.shape[1]) * f, np.arange(y.shape[0]) * f, y, np.linspace(*v, 9)[1:-1], colors="white", linewidths=0.8)
        fig.colorbar(im, ax=a, shrink=0.8)
        a.set_title(f"which {name} of the SLC to read")
    # both tables may have different zooms: read the flat one at the pixels of g
    y, x = np.mgrid[0:g.grid.shape[0]:f, 0:g.grid.shape[1]:f]
    i, j = flat.grid.pixel(*g.grid.lonlat(y, x))
    i, j = (np.rint(v).astype(int) for v in (i, j))
    ok = (i >= 0) & (j >= 0) & (i < flat.grid.shape[0]) & (j < flat.grid.shape[1])
    other = np.full(i.shape, np.nan)
    other[ok] = flat.col[i[ok], j[ok]]
    d = (other - g.col[::f, ::f]) * g.radar.dr / np.sin(np.radians(g.incidence_deg))
    ny, nx = g.grid.shape
    im = ax[3].imshow(d, extent=[-0.5, nx - 0.5, ny - 0.5, -0.5], cmap="magma", interpolation="nearest", vmin=0)
    fig.colorbar(im, ax=ax[3], shrink=0.8, label="m on the ground")
    ax[3].set_title("how far the relief moves it\n(what we would get wrong without terrain)")
    for a in ax:
        _frame(a, g.grid, box)
    fig.suptitle("Geocoding 2 - The table: for each pixel of the map, where to read in the radar image")
    return fig


# ----------------------------------------------------------------------------- 3. with and without relief
def plot_relief(g: Geocoded, flat: Geocoded):
    """The same image, placed without and with the terrain; both on the same grid."""
    box, f = _content(g), _thin(g)
    levels = grey_range(g.power)
    # zoom on the highest area: it moves the most
    s = max(40, int(0.13 * max(box[1] - box[0], box[3] - box[2])))
    k = max(1, s // 20)
    high = uniform_filter(np.where(g.inside, g.height, 0)[::k, ::k], 7)
    i, j = (int(v) * k for v in np.unravel_index(np.argmax(high), high.shape))
    i, j = int(np.clip(i, box[0] + s, max(box[0] + s, box[1] - s))), int(np.clip(j, box[2] + s, max(box[2] + s, box[3] - s)))
    zoom = (max(0, i - s), min(g.grid.shape[0], i + s), max(0, j - s), min(g.grid.shape[1], j + s))
    fig, ax = plt.subplots(2, 2, figsize=(13, 12), constrained_layout=True)
    for c, (x, name) in enumerate(((flat, "without the terrain (everything at sea level)"), (g, "with the terrain"))):
        for r, b in enumerate((box, zoom)):
            fb = max(1, -(-max(b[1] - b[0], b[3] - b[2]) // MAX))
            _show_image(ax[r, c], x.power, fb, levels)
            lines = _coast(ax[r, c], g.height, fb, b, ORANGE if r else AOI_COLOUR)
            if r == 0:
                ax[r, c].set_title(f"{name}\nlines: {lines} of the terrain")
            _frame(ax[r, c], g.grid, b)
            _scale_bar(ax[r, c], _step(g), b)
        ax[0, c].add_patch(plt.Rectangle((zoom[2], zoom[0]), zoom[3] - zoom[2], zoom[1] - zoom[0], fill=False, ec=ORANGE, lw=2))
        ax[1, c].set_title("zoom on the highest area")
    # the same contour lines in the zoom, denser
    z = g.height[zoom[0]:zoom[1], zoom[2]:zoom[3]]
    if np.ptp(z) > 20:
        for c in (0, 1):
            ax[1, c].contour(np.arange(zoom[2], zoom[3]), np.arange(zoom[0], zoom[1]), z, np.linspace(z.min(), z.max(), 8)[1:-1],
                             colors=ORANGE, linewidths=0.7)
    fig.suptitle("Geocoding 3 - Ridges lean towards the radar; the terrain puts them back on their contour lines")
    return fig


# ----------------------------------------------------------------------------- 4. the result
def plot_result(g: Geocoded, slc):
    """Before, after; and where the relief hides the ground."""
    box, f, levels = _content(g), _thin(g, 1200), grey_range(g.power)
    fig, ax = _panels(g, 3, (21, 7.4), 3)
    rows, cols = slc.shape
    asp = slc.ground_aspect()
    size = max(rows * asp, cols) / 1000
    fa, fr = max(1, round(size / asp)), max(1, round(size))
    show_power(ax[0], quicklook(slc.data, max_rows=max(1, rows // fa), max_cols=max(1, cols // fr)),
               [-0.5, cols - 0.5, rows - 0.5, -0.5], "", lo=2, hi=99.7, aspect=asp)
    ax[0].set(title="before: radar geometry\n(first line on top, near range on the left)", xlabel="column", ylabel="line")
    ny, nx = g.height.shape
    shade = _shade(g.height[::f, ::f], _step(g) * f)
    for a in ax[1:]:
        a.imshow(shade, extent=[-0.5, nx - 0.5, ny - 0.5, -0.5], cmap="gray", vmin=-0.6, vmax=1.0)
        _show_image(a, g.power, f, levels)
        _frame(a, g.grid, box)
        _scale_bar(a, _step(g), box)
    m = np.where(g.mask > 0, g.mask, np.nan)[::f, ::f]
    ax[2].imshow(m, extent=[-0.5, nx - 0.5, ny - 0.5, -0.5], cmap=ListedColormap([ORANGE, BLUE]), vmin=LAYOVER, vmax=SHADOW, interpolation="nearest")
    share = [100 * np.count_nonzero(g.mask == k) / max(1, np.count_nonzero(g.inside)) for k in (LAYOVER, SHADOW)]
    ring = (g.meta.get("aoi") or {}).get("ring")
    if ring and len(ring) > 2:
        i, j = g.grid.pixel(*np.array(ring, float).T)
        ax[1].plot(j, i, color=AOI_COLOUR, lw=1.8)
    # directions of the satellite, from the corner
    e, n = g.away
    x0, y0, k = box[2] + 0.9 * (box[3] - box[2]), box[1] - 0.08 * (box[1] - box[0]), 0.05 * max(box[1] - box[0], box[3] - box[2])
    for (u, v), text in (((-n, e), "flight"), ((e, n), "look")):
        ax[1].annotate("", xy=(x0 + k * u, y0 - k * v), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.2))
        ax[1].text(x0 + 1.35 * k * u, y0 - 1.35 * k * v, text, color=ORANGE, ha="center", va="center", fontweight="bold",
                   bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1))
    ax[1].set_title(f"after: north up, {_step(g):.1f} m per pixel, averaged {g.looks[0]} x {g.looks[1]}\n(around it: the terrain, shaded)")
    ax[2].set_title(f"what the relief hides\norange: layover, slopes folded over ({share[0]:.1f} %); blue: shadow ({share[1]:.1f} %)")
    fig.suptitle(f"Geocoding 4 - {slc.pol.upper()} {slc.meta.get('swath', '')}: the image on the map")
    return fig


# ----------------------------------------------------------------------------- 5. the check
def plot_check(g: Geocoded, c: ReliefCheck):
    """The image against what its terrain predicts, and the shift between them."""
    box = _content(g)
    fig, ax = _panels(g, 3, (20, 6.6), 3)
    f = _thin(g)
    _show_image(ax[0], g.power, f, grey_range(g.power))
    ax[0].set_title("our image")
    k = g.height.shape[0] / c.expected.shape[0]
    inside = g.inside[::max(1, round(k)), ::max(1, round(k))][:c.expected.shape[0], :c.expected.shape[1]]
    e = np.where(inside, c.expected, np.nan)
    ax[1].imshow(e, extent=[-0.5, e.shape[1] * k - 0.5, e.shape[0] * k - 0.5, -0.5], cmap="gray",
                 vmin=np.nanpercentile(e, 1), vmax=np.nanpercentile(e, 99.5), interpolation="nearest")
    ax[1].set_title("what the relief alone predicts\n(terrain + direction of the wave, without the image)")
    for a in ax[:2]:
        _frame(a, g.grid, box)
    m = c.correlation.shape[0] // 2 * c.step
    im = ax[2].imshow(c.correlation, extent=[-m, m, -m, m], cmap="magma")
    fig.colorbar(im, ax=ax[2], shrink=0.8, label="correlation")
    ax[2].axhline(0, color="white", lw=0.8, ls=":")
    ax[2].axvline(0, color="white", lw=0.8, ls=":")
    ax[2].plot(c.east, c.north, "o", ms=16, mfc="none", mec=BLUE, mew=2.5)
    ax[2].set(xlabel="shift towards the east [m]", ylabel="shift towards the north [m]",
              title=(f"they agree best shifted by {c.east:+.0f} m east, {c.north:+.0f} m north"
                     if c.reliable else "no clear peak: impossible to tell") + "\n(centre = perfectly placed)")
    fig.suptitle("Geocoding 5 - Is it in the right place? The image against its own relief")
    return fig



# ----------------------------------------------------------------------------- 6. the details
def plot_detail(g: Geocoded, slc, size_m: float = 1000.0):
    """The same place with the pixels of the whole map, then with those of the deepest zoom."""
    ny, nx = g.power.shape
    step, zoom = _step(g), detail_zoom(g, slc)
    n = max(8, min(round(size_m / 2 / step), ny // 2, nx // 2))
    # around the brightest place whose surroundings are in the image
    f = max(1, n // 4)
    p = _mean(np.where(g.mask > 0, np.nan, g.power), f)         # not a slope folded over: nothing to see there
    whole = uniform_filter(np.isfinite(p).astype(np.float32), 2 * (n // f) + 1, mode="constant") > 0.999
    p = np.where(whole if whole.any() else np.isfinite(p), np.nan_to_num(p), -1)
    i, j = (int(k) * f + f // 2 for k in np.unravel_index(np.argmax(p), p.shape))
    i, j = min(max(i, n), ny - n), min(max(j, n), nx - n)
    rows, cols = slice(i - n, i + n), slice(j - n, j + n)
    fine = read_detail(g, slc, zoom, rows, cols)
    levels = grey_range(fine)                                  # the same greys on both sides

    fig, ax = plt.subplots(1, 3, figsize=(21, 7.4), constrained_layout=True)
    _show_image(ax[0], g.power, _thin(g, 1200), grey_range(g.power))
    _frame(ax[0], g.grid, _content(g))
    ax[0].add_patch(plt.Rectangle((cols.start, rows.start), 2 * n, 2 * n, fill=False, ec=ORANGE, lw=2.5))
    ax[0].set_title("the whole image, and the place to look at")
    k = 2 ** (zoom - g.grid.zoom)
    extent = [cols.start - 0.5, cols.stop - 0.5, rows.stop - 0.5, rows.start - 0.5]
    for a, x, text in ((ax[1], g.power[rows, cols], f"pixels of the whole map: {step:.1f} m"),
                       (ax[2], fine, f"deepest zoom: {step / k:.1f} m, {k * k} times more pixels")):
        with np.errstate(divide="ignore", invalid="ignore"):
            a.imshow(10 * np.log10(x), cmap="gray", vmin=levels[0], vmax=levels[1], interpolation="nearest", extent=extent)
        _frame(a, g.grid, (rows.start, rows.stop, cols.start, cols.stop))
        _scale_bar(a, step, (rows.start, rows.stop, cols.start, cols.stop))
        a.set_title(text)
    az, rg = ground_pixel(slc)
    ax[2].set_xlabel(f"a radar sample is {az:.1f} m along the flight x {rg:.1f} m across: smaller pixels would show nothing more.\n"
                     "The grain is speckle: averaging hides it, and the small objects with it")
    fig.suptitle("Geocoding 6 - What do we gain by zooming in?")
    return fig
