"""The image on the map, as files.

    map/hh/12/2131/1530.png   small tiles, like those of OpenStreetMap: what the web page and the app load.
                              The deepest zoom has every detail of the SLC
    map/mask/...              where the relief hides the ground: layover in orange, shadow in blue
    map/flat/...              the same image placed as if there was no relief, to see the difference
    map/index.html            a page with the image over a map
    map/hh.tif                GeoTIFF in dB, for QGIS and others
    map/map.json              the list of layers
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .mapping import EARTH_M, LAYOVER, SHADOW, TILE, Geocoded, MapGrid, detail_zoom, read_detail
from .slc import SLC

FORMAT = 2                            # 2: tiles down to the detail of the SLC. The app makes older maps again
MASK_COLOURS = {LAYOVER: (232, 116, 59, 170), SHADOW: (42, 111, 219, 190)}


def grey_range(power, lo: float = 2.0, hi: float = 99.7, max_dyn_db: float = 40.0) -> tuple[float, float]:
    """dB values shown in black and white."""
    p = power[::max(1, power.shape[0] // 1500), ::max(1, power.shape[1] // 1500)]
    p = p[np.isfinite(p) & (p > 0)]
    if p.size == 0:
        return -1.0, 0.0
    a, b = np.percentile(10 * np.log10(p), [lo, hi])
    return float(max(a, b - max_dyn_db)), float(max(b, a + 1))


def to_grey(power, levels) -> np.ndarray:
    """1 (black) to 255 (white); 0 is kept for "no image here"."""
    with np.errstate(invalid="ignore"):
        d = 10 * np.log10(np.maximum(power, 1e-30))
        g = 1 + 254 * np.clip((d - levels[0]) / (levels[1] - levels[0]), 0, 1)
    return np.where(np.isfinite(power), np.nan_to_num(g), 0).astype(np.uint8)


def _coarser(x: np.ndarray, grid: MapGrid) -> tuple[np.ndarray, MapGrid]:
    """The next zoom out: 2 x 2 pixels averaged, on whole tiles. NaN = no image."""
    top, left = grid.ty % 2 * TILE, grid.tx % 2 * TILE
    low, right = (grid.ty + grid.nty) % 2 * TILE, (grid.tx + grid.ntx) % 2 * TILE
    x = np.pad(x, ((top, low), (left, right)), constant_values=np.nan)
    n = np.zeros((x.shape[0] // 2, x.shape[1] // 2), np.float32)
    s = np.zeros_like(n)
    for i in (0, 1):
        for j in (0, 1):
            v = x[i::2, j::2]
            ok = np.isfinite(v)
            n += ok
            s += np.where(ok, v, 0)
    out = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return out, MapGrid(grid.zoom - 1, grid.tx // 2, grid.ty // 2, x.shape[1] // TILE // 2, x.shape[0] // TILE // 2)


def write_tiles(x: np.ndarray, grid: MapGrid, folder: Path, draw) -> tuple[int, int]:
    """Tiles of `x` for every zoom, from its own to the one where it is a single small tile.
    draw(block) -> a PIL image. Returns (first zoom, last zoom)."""
    last = grid.zoom
    with ThreadPoolExecutor() as pool:
        while True:
            def one(ij, x=x, grid=grid):
                i, j = ij
                block = x[i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE]
                if np.isfinite(block).any():
                    f = folder / str(grid.zoom) / str(grid.tx + j) / f"{grid.ty + i}.png"
                    f.parent.mkdir(parents=True, exist_ok=True)
                    draw(block).save(f, compress_level=4)
            list(pool.map(one, [(i, j) for i in range(grid.nty) for j in range(grid.ntx)]))
            if grid.zoom <= 1 or (grid.ntx <= 2 and grid.nty <= 2 and grid.zoom <= last - 3):
                return grid.zoom, last
            x, grid = _coarser(x, grid)


def write_detail(g: Geocoded, slc, folder: Path, draw) -> int:
    """The zooms finer than `g`, down to the pixels of the SLC. One tile of `g` at a time: the image at full
    resolution is never in memory. Returns the last zoom."""
    last = detail_zoom(g, slc)
    todo = [(i, j) for i in range(g.grid.nty) for j in range(g.grid.ntx)
            if g.inside[i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE].any()]
    with ThreadPoolExecutor() as pool:
        for zoom in range(g.grid.zoom + 1, last + 1):
            f = 2 ** (zoom - g.grid.zoom)
            n = TILE // f                                      # a small tile = n x n pixels of g

            def one(ij, zoom=zoom, f=f, n=n):
                for i in range(ij[0] * f, (ij[0] + 1) * f):
                    for j in range(ij[1] * f, (ij[1] + 1) * f):
                        block = read_detail(g, slc, zoom, slice(i * n, (i + 1) * n), slice(j * n, (j + 1) * n))
                        if np.isfinite(block).any():
                            p = folder / str(zoom) / str(g.grid.tx * f + j) / f"{g.grid.ty * f + i}.png"
                            p.parent.mkdir(parents=True, exist_ok=True)
                            draw(block).save(p, compress_level=4)
            list(pool.map(one, todo))
    return last


def write_image(g: Geocoded, folder: Path, levels=None, slc=None) -> dict:
    """`slc`: also write the finer zooms, read in it."""
    from PIL import Image
    levels = levels or grey_range(g.power)

    def draw(block):
        im = Image.fromarray(to_grey(block, levels))
        im.info["transparency"] = 0
        return im
    z0, z1 = write_tiles(g.power, g.grid, folder, draw)
    if slc is not None:
        z1 = write_detail(g, slc, folder, draw)
    return {"zmin": z0, "zmax": z1}


def write_mask(g: Geocoded, folder: Path) -> dict | None:
    from PIL import Image
    if not g.mask.any():
        return None

    def draw(block):
        # averaged codes: rounding is enough for a drawing
        code = np.nan_to_num(np.rint(block)).astype(np.uint8)
        rgba = np.zeros((*code.shape, 4), np.uint8)
        for k, c in MASK_COLOURS.items():
            rgba[code == k] = c
        return Image.fromarray(rgba)
    z0, z1 = write_tiles(np.where(g.mask > 0, g.mask, np.nan).astype(np.float32), g.grid, folder, draw)
    return {"zmin": z0, "zmax": z1}


def write_geotiff(g: Geocoded, path: Path) -> Path:
    """Amplitude in dB (not calibrated), 32-bit floats, Web Mercator (EPSG:3857), NaN = no image."""
    from PIL import Image, TiffImagePlugin
    step = g.grid.mercator_step
    west, north = g.grid.tx * TILE * step - EARTH_M / 2, EARTH_M / 2 - g.grid.ty * TILE * step
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    for tag, kind, value in (
            (33550, 12, (step, step, 0.0)),                                       # size of a pixel
            (33922, 12, (0.0, 0.0, 0.0, west, north, 0.0)),                       # pixel (0, 0) is there
            (34735, 3, (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 3857)),      # projection
            (42113, 2, "nan")):
        tags.tagtype[tag] = kind
        tags[tag] = value
    with np.errstate(invalid="ignore"):
        db = 10 * np.log10(np.maximum(g.power, 1e-12)).astype(np.float32)
    Image.fromarray(db).save(path, tiffinfo=tags)
    return path


def write_map(folder, images: dict[str, Geocoded], flat: Geocoded | None = None, title: str = "", tif: bool = True,
              slcs: dict | None = None) -> Path:
    """Everything in `folder` (emptied first). `images`: {"hh": Geocoded, ...}. `slcs`: the images they come from
    (or their files), to zoom in at full resolution. Returns the page."""
    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    layers, first = [], next(iter(images.values()))
    levels = {}
    for key, g in images.items():
        levels[key] = grey_range(g.power)
        slc = (slcs or {}).get(key)
        if slc is not None and not isinstance(slc, SLC):
            slc = SLC.load(slc)                                # one at a time in memory
        layers.append({"id": key, "kind": "image", "label": key.replace("_", " ").upper(), "bounds": g.grid.bounds,
                       **write_image(g, folder / key, levels[key], slc)})
        del slc
        if tif:
            write_geotiff(g, folder / f"{key}.tif")
    if flat is not None:
        key = next(iter(images))
        layers.append({"id": "flat", "kind": "flat", "label": f"{key.replace('_', ' ').upper()} without the relief",
                       "bounds": flat.grid.bounds, **write_image(flat, folder / "flat", levels[key])})
    seen = []
    for key, g in images.items():                              # one mask per geometry (sub-swath)
        if any(g.mask is m for m in seen):
            continue
        seen.append(g.mask)
        name = "mask" if len(seen) == 1 else f"mask_{key}"
        zooms = write_mask(g, folder / name)
        if zooms:
            layers.append({"id": name, "kind": "mask", "label": "hidden by the relief" + (
                f" ({key.replace('_', ' ').upper()})" if len(seen) > 1 else ""), "bounds": g.grid.bounds, **zooms})
    m = first.meta
    info = {"title": title or m.get("product", ""), "product": m.get("product", ""), "date": str(m.get("start_time") or "")[:16],
            "format": FORMAT, "layers": layers, "aoi": (m.get("aoi") or {}).get("ring"),
            "pixel_m": round(first.grid.ground_step((first.grid.bounds[1] + first.grid.bounds[3]) / 2)
                             / 2 ** (layers[0]["zmax"] - first.grid.zoom), 1)}
    (folder / "map.json").write_text(json.dumps(info), encoding="utf-8")
    page = folder / "index.html"
    html = (Path(__file__).with_name("app") / "static" / "map.html").read_text(encoding="utf-8")
    page.write_text(html.replace("__INFO__", json.dumps(info).replace("<", "\\u003c")), encoding="utf-8")
    return page
