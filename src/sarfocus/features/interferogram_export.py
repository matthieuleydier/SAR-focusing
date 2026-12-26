"""The interferogram as files, and as a page to explore it.

    ifg.npz        everything (interferogram.Interferogram.load)
    index.html     the viewer: one image at a time, steps on top, coherence slider. Works without the app
    fringes.png    the filtered fringes, north up, transparent where the coherence is low: for the map of the app
    ifg.json       Bn, Bt, dates, and the corners of fringes.png

The viewer holds the *values* (phase, coherence, amplitude in 8 bits), not pictures: the colours are made in
the browser, so the coherence limit and the brightness can be changed while looking.
"""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from ..colors import PHASE_CMAP
from ..mapping import Geocoded, MapGrid, build_table, map_bounds
from ..mapping_export import grey_range
from .interferogram import Interferogram

MAX_SIDE = 1800                # pixels of the longest side in the viewer
STATIC = Path(__file__).parents[1] / "app" / "static"
NOTHING = 255                  # "no image here"


def on_the_map(ifg: Interferogram, radar, terrain, corrected=None) -> dict:
    """The averaged images, read on the grid of web maps (mapping.py)."""
    bounds = map_bounds(radar, terrain)
    lat = (bounds[1] + bounds[3]) / 2
    for zoom in range(16, 0, -1):
        grid = MapGrid.around(bounds, zoom)
        if grid.ground_step(lat) >= 0.8 * max(ifg.meta["cell_m"]) and grid.shape[0] * grid.shape[1] <= 12e6:
            break
    g: Geocoded = build_table(radar, grid, terrain)

    def read(x):
        return g.read(np.ascontiguousarray(x, np.complex64 if np.iscomplexobj(x) else np.float32), *ifg.looks)
    coh = read(ifg.coherence)
    if not g.inside.any():
        raise ValueError("no pixel of the map falls in this interferogram")
    rows, cols = np.flatnonzero(g.inside.any(axis=1)), np.flatnonzero(g.inside.any(axis=0))
    out = {"grid": grid, "box": (int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1), "coherence": coh, "power": read(ifg.power1),
           "z": read(ifg.filtered), "residual": read(ifg.z), "height": np.where(g.inside, g.height, np.nan)}
    if corrected is not None:
        out["corrected"] = read(corrected)
    # the known phases vary smoothly: read them as numbers, not as fringes that averaging would blur
    topo, flat = read(ifg.topo), read(ifg.flat + ifg.ramp)
    out["relief"] = out["z"] * np.exp(1j * topo)
    out["flattened"] = out["residual"] * np.exp(1j * topo)
    out["raw"] = out["residual"] * np.exp(1j * (topo + flat))
    return out


def _png(x: np.ndarray) -> str:
    from PIL import Image
    f = io.BytesIO()
    Image.fromarray(x).save(f, "png", compress_level=6)
    return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()


def _bytes(v, empty):
    return np.where(empty, NOTHING, np.clip(np.nan_to_num(v), 0, 254)).astype(np.uint8)


def _view(layers: dict, aspect: float, max_side: int) -> dict:
    """8-bit images of one geometry. Phases: 0..254 for -pi..pi."""
    shape = layers["coherence"].shape
    f = max(1, math.ceil(max(shape) / max_side))
    s = np.s_[f // 2::f, f // 2::f]                              # one pixel in f: averaging would blur tight fringes
    p, coh = layers["power"][s], layers["coherence"][s]
    empty = ~np.isfinite(p) | (p <= 0)
    lo, hi = grey_range(np.where(empty, np.nan, p))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {"amplitude": _png(_bytes(254 * (10 * np.log10(p) - lo) / (hi - lo), empty)), "coherence": _png(_bytes(254 * coh, empty))}
    for name in (n for n in ("raw", "flattened", "residual", "filtered", "corrected") if n in layers):
        out[name] = _png(_bytes((np.angle(np.nan_to_num(layers[name][s])) / (2 * np.pi) + 0.5) * 254, empty))
    h = np.nan_to_num(layers["height"][s])
    low, span = float(h.min()), float(max(np.ptp(h), 1))
    out["height"] = _png(_bytes(254 * (h - low) / span, empty))
    return {"nx": p.shape[1], "ny": p.shape[0], "aspect": aspect, "h0": low, "h1": low + span, "images": out}


def summary(ifg: Interferogram) -> dict:
    m = ifg.meta
    return {"baseline": m["baseline"], "wavelength_m": m["wavelength_m"], "polarisation": m["polarisation"], "swath": m.get("swath"), "coherence_land": m["coherence_land"],
            "date_a": str(m["ref"].get("start_time") or "")[:10], "date_b": str(m["sec"].get("start_time") or "")[:10],
            "a": str(m["ref"].get("product")).removesuffix(".SAFE"), "b": str(m["sec"].get("product")).removesuffix(".SAFE"), "ramp_turns": m["ramp_turns"], "shift_px": m["shift_px"],
            "cell_m": m["cell_m"], "terrain": m["terrain"], "atmosphere": m.get("atmosphere")}


def export(ifg: Interferogram, folder, mapped: dict | None = None, corrected=None) -> Path:
    """Write the files listed above. corrected: filtered interferogram without the altitude trend (atmosphere.py). Returns the page."""
    from matplotlib import colormaps
    from PIL import Image
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ifg.save(folder / "ifg.npz")
    info = summary(ifg)
    radar = {"power": np.where(ifg.z == 0, np.nan, ifg.power1), "coherence": ifg.coherence, "raw": ifg.raw(), "flattened": ifg.flattened(),
             "residual": ifg.z, "filtered": ifg.filtered, "height": ifg.height - ifg.meta["sea_level_m"]}
    if corrected is not None:
        radar["corrected"] = corrected
    views = {"radar": _view(radar, ifg.meta["cell_m"][0] / ifg.meta["cell_m"][1], MAX_SIDE)}
    if mapped is not None:
        r0, r1, c0, c1 = mapped["box"]
        cut = {k: v[r0:r1, c0:c1] for k, v in mapped.items() if k not in ("grid", "box")}
        cut["filtered"] = cut["z"]
        views["map"] = _view(cut, 1.0, MAX_SIDE)
        coh = uniform_filter(np.nan_to_num(cut["coherence"]), 5)            # no isolated specks on the map
        rgba = colormaps[PHASE_CMAP]((np.angle(np.nan_to_num(cut["z"])) / (2 * np.pi)) + 0.5, bytes=True)
        rgba[..., 3] = np.where(np.isfinite(cut["power"]), 255 * np.clip((coh - 0.25) / 0.15, 0, 1), 0).astype(np.uint8)
        Image.fromarray(rgba).save(folder / "fringes.png", compress_level=6)
        w, n = mapped["grid"].lonlat(r0 - 0.5, c0 - 0.5)
        e, s = mapped["grid"].lonlat(r1 - 0.5, c1 - 0.5)
        info["bounds"] = [float(w), float(s), float(e), float(n)]
    (folder / "ifg.json").write_text(json.dumps(info), encoding="utf-8")
    lut = {k: (colormaps[c](np.arange(255) / 254)[:, :3] * 255).round().astype(int).tolist() for k, c in (("redblue", PHASE_CMAP), ("hsv", "hsv"))}
    data = json.dumps({**info, "views": views, "lut": lut}).replace("<", "\\u003c")
    page = folder / "index.html"
    page.write_text((STATIC / "interferogram.html").read_text(encoding="utf-8").replace("__INFO__", data), encoding="utf-8")
    return page
