"""The SLC as a picture, without losing a pixel.

The figures of the other steps are averaged to fit on the screen. Here one pixel of the
picture is one sample of the SLC:

    fullres/slc_hh.png       amplitude in dB, 8-bit grey: open it in any image software
    fullres/slc_hh.html      the same in a browser page where you can zoom, like on a map,
                             with the AOI outline and the position under the mouse
    fullres/slc_hh/z/x_y.jpg what this page loads: small tiles, at several zoom levels

The complex values (amplitude *and* phase, 32-bit floats) stay in slc_hh.npz.
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

TILE = 512


def grey_levels(slc, lo: float = 1.0, hi: float = 99.8, max_dyn_db: float = 45.0) -> tuple[float, float]:
    """dB values shown in black and white: percentiles of a sample of the image."""
    x = slc.data[::max(1, slc.shape[0] // 1500), ::max(1, slc.shape[1] // 1500)]
    p = np.abs(x) ** 2
    p = p[p > 0]
    if p.size == 0:
        return -1.0, 0.0
    a, b = np.percentile(10 * np.log10(p), [lo, hi])
    return float(max(a, b - max_dyn_db)), float(max(b, a + 1))


def to_grey(power: np.ndarray, levels) -> np.ndarray:
    d = 10 * np.log10(np.maximum(power, 1e-30))
    return np.clip(np.rint(255 * (d - levels[0]) / (levels[1] - levels[0])), 0, 255).astype(np.uint8)


def _halve(p: np.ndarray) -> np.ndarray:
    """Average 2 x 2 pixels; an odd last line or column is repeated."""
    p = np.pad(p, ((0, p.shape[0] % 2), (0, p.shape[1] % 2)), mode="edge")
    return (p[::2, ::2] + p[1::2, ::2] + p[::2, 1::2] + p[1::2, 1::2]) / 4


def export_fullres(slc, folder, name: str) -> Path:
    """Write folder/<name>.png, its tiles and its page. Returns the path of the page."""
    from PIL import Image
    folder = Path(folder)
    tiles = folder / name
    if tiles.exists():
        shutil.rmtree(tiles)
    tiles.mkdir(parents=True)
    levels = grey_levels(slc)
    ny, nx = slc.shape
    n_zoom = 0
    while TILE * 2**n_zoom < max(ny, nx):
        n_zoom += 1

    def save_tile(z, i, j, block):
        full = np.zeros((TILE, TILE), np.uint8)
        full[:block.shape[0], :block.shape[1]] = block
        Image.fromarray(full).save(tiles / str(z) / f"{j}_{i}.jpg", quality=92)

    def save_level(pool, z, get_rows, shape):
        (tiles / str(z)).mkdir()
        for i in range(0, -(-shape[0] // TILE)):
            row = get_rows(i * TILE, min(shape[0], (i + 1) * TILE))
            list(pool.map(lambda j: save_tile(z, i, j, row[:, j * TILE:(j + 1) * TILE]), range(-(-shape[1] // TILE))))

    grey = np.empty((ny, nx), np.uint8)
    half = np.empty((-(-ny // 2), -(-nx // 2)), np.float32)
    for a in range(0, ny, 1024):                               # by blocks of lines, to keep the memory low
        p = np.abs(slc.data[a:a + 1024]) ** 2
        grey[a:a + 1024] = to_grey(p, levels)
        h = _halve(p)
        half[a // 2:a // 2 + h.shape[0]] = h
    Image.fromarray(grey).save(folder / f"{name}.png", compress_level=1)
    with ThreadPoolExecutor() as pool:
        save_level(pool, n_zoom, lambda a, b: grey[a:b], grey.shape)      # 1 pixel = 1 sample
        for z in range(n_zoom - 1, -1, -1):
            save_level(pool, z, lambda a, b: to_grey(half[a:b], levels), half.shape)
            half = _halve(half)

    page = folder / f"{name}.html"
    page.write_text(_page(slc, name, n_zoom), encoding="utf-8")
    return page


def _page(slc, name: str, n_zoom: int) -> str:
    m = slc.meta
    info = {"name": name, "tile": TILE, "zooms": n_zoom, "ny": slc.shape[0], "nx": slc.shape[1],
            "aspect": slc.ground_aspect(), "az_m": m.get("azimuth_pixel_m"), "r0": m.get("r_first_m"),
            "dr": m.get("range_pixel_m"), "grid": m.get("geolocation_grid"), "outline": None, "corners": [],
            "title": " ".join(str(x) for x in (m.get("polarisation", "").upper(), m.get("swath", ""),
                                               m.get("product", "")) if x)}
    if "aoi" in m:
        from .geocode_viz import aoi_pixels
        (row, col), (vr, vc) = aoi_pixels(slc)
        ok = np.isfinite(row) & np.isfinite(col)
        info["outline"] = np.column_stack([row[ok], col[ok]]).round(1).tolist()
        info["corners"] = [[k + 1, round(float(y), 1), round(float(x), 1)] for k, (y, x) in enumerate(zip(vr, vc))
                           if np.isfinite(y)]
        info["title"] = m["aoi"]["name"] + " · " + info["title"]
    data = json.dumps(info).replace("<", "\\u003c")            # the name of a place can't break the page
    return (Path(__file__).with_name("app") / "static" / "viewer.html").read_text(encoding="utf-8").replace("__INFO__", data)
