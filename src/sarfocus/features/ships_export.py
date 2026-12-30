"""The ships as files: ships.geojson (QGIS), and a web page where a click on a ship shows its picture."""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

import numpy as np

CHIP_M = 400.0
MAX_CHIPS = 300            # the page would become too heavy

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>sarfocus: ships</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html, body { margin: 0; height: 100%; font: 13px/1.4 system-ui, -apple-system, sans-serif; }
  body { display: flex; flex-direction: column; }
  #bar { padding: 6px 12px; background: #f7f7f5; border-bottom: 1px solid #ddd; } #map { flex: 1; }
  .chip { width: 200px; height: 200px; image-rendering: pixelated; display: block; margin-top: 4px; }
</style></head><body>
<div id="bar"><b>__TITLE__</b> &middot; <span id="n"></span> &middot; orange: ship; yellow: less than 500 m from the masked land, check it; grey: perhaps the ghost of a very bright ship; dashed purple: too long to be a ship, not counted</div>
<div id="map"></div>
<script>
const D = __DATA__;
const map = L.map('map');
const osm = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 19, attribution: '&copy; OpenStreetMap contributors' }).addTo(map);
const over = {};
D.layers.forEach((d, k) => {
  const [w, s, e, n] = d.bounds;
  const t = L.tileLayer(`../map/${d.id}/{z}/{x}/{y}.png`, { minNativeZoom: d.zmin, maxNativeZoom: d.zmax, maxZoom: 19, bounds: [[s, w], [n, e]], zIndex: 10 });
  over['radar image ' + d.id.toUpperCase()] = t; if (!k) t.addTo(map);
});
const ships = L.layerGroup().addTo(map); over.ships = ships;
D.ships.features.forEach((f) => {
  const p = f.properties, [lon, lat] = f.geometry.coordinates, near = p.to_land_m !== null && p.to_land_m < 500;
  const chip = D.chips[p.id] ? `<img class="chip" alt="radar picture" src="data:image/png;base64,${D.chips[p.id]}">radar geometry, ${D.chip_m} m wide` : '';
  L.circleMarker([lat, lon], { radius: 8, color: p.ghost_of ? '#9aa0a6' : near ? '#e5c700' : '#ff6a1f', weight: 2.5, fillOpacity: 0.1 }).addTo(ships)
    .bindPopup(`<b>ship ${p.id}</b><br>about ${p.length_m} m long<br>${p.contrast_db} dB above the sea<br>${lat.toFixed(5)}, ${lon.toFixed(5)}`
      + (p.to_land_m === null ? '' : `<br>${p.to_land_m} m from land`) + (p.ghost_of ? `<br>perhaps a ghost of ship ${p.ghost_of}` : '') + chip);
});
D.too_large.features.forEach((f) => {
  const p = f.properties, [lon, lat] = f.geometry.coordinates;
  L.circleMarker([lat, lon], { radius: 11, color: '#c26bff', weight: 2, dashArray: '4 4', fillOpacity: 0 }).addTo(ships)
    .bindPopup(`<b>too long to be a ship</b>: about ${p.length_m} m<br>${p.contrast_db} dB above the sea<br>land that the terrain model does not know?`);
});
L.control.layers({ 'OpenStreetMap': osm }, over, { collapsed: false }).addTo(map);
L.control.scale({ imperial: false }).addTo(map);
document.getElementById('n').textContent = D.ships.features.length + ' ships';
const [w, s, e, n] = D.bounds; map.fitBounds([[s, w], [n, e]]);
</script></body></html>
"""


def chip(d, ship, size_m: float = CHIP_M) -> np.ndarray:
    """The averaged image around a ship, in dB above the sea. Edges of the image: NaN."""
    half = [round(size_m / 2 / c) for c in d.cell_m]
    i, j = (int(v / n) for v, n in zip((ship.row, ship.col), d.looks))
    out = np.full((2 * half[0] + 1, 2 * half[1] + 1), np.nan, np.float32)
    a, b = max(0, i - half[0]), max(0, j - half[1])
    part = d.intensity[a:i + half[0] + 1, b:j + half[1] + 1]
    sea = d.sea[min(i, d.sea.shape[0] - 1), min(j, d.sea.shape[1] - 1)]
    with np.errstate(divide="ignore", invalid="ignore"):
        out[a - i + half[0]:a - i + half[0] + part.shape[0], b - j + half[1]:b - j + half[1] + part.shape[1]] = 10 * np.log10(part / sea)
    return out


def _png(x) -> str:
    from PIL import Image
    f = io.BytesIO()
    Image.fromarray((255 * np.clip((np.nan_to_num(x, nan=-10) + 10) / 35, 0, 1)).astype(np.uint8)).save(f, "PNG")
    return base64.b64encode(f.getvalue()).decode()


def as_geojson(ships, positions, to_land, ghosts=None, sources=None) -> dict:
    """ghosts: for each ship, the index of the bright one it may be a copy of. sources: the image it was found in ("vv_iw1")."""
    ghosts, sources = ghosts or [None] * len(ships), sources or [None] * len(ships)
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]},
         "properties": {"id": k, "length_m": round(s.length_m), "width_m": round(s.width_m), "contrast_db": round(s.contrast_db, 1),
                        "to_land_m": round(far) if np.isfinite(far) else None, "row": round(s.row, 1), "col": round(s.col, 1),
                        "ghost_of": g + 1 if g is not None else None, "image": src}}
        for k, (s, (lon, lat), far, g, src) in enumerate(zip(ships, positions, to_land, ghosts, sources), 1)]}


def write_ships(folder, collection: dict, chips, bounds, title: str, too_large: dict | None = None) -> Path:
    """folder/ships.geojson (see as_geojson), folder/index.html, and folder/ships.json for the app. chips: one small image per ship; the radar image comes from ../map/ if `sarfocus map` has made it.
    too_large: the groups too long to be a ship, as_geojson too. Only drawn on the maps, so that nothing disappears without a word."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ships.geojson").write_text(json.dumps(collection, indent=1), encoding="utf-8")
    info = folder.parent / "map" / "map.json"
    layers = [v for v in json.loads(info.read_text(encoding="utf-8"))["layers"] if v["kind"] == "image"] if info.is_file() else []
    data = {"ships": collection, "too_large": too_large or as_geojson([], [], []), "layers": layers, "bounds": list(bounds), "chip_m": round(CHIP_M),
            "chips": {k: _png(x) for k, x in enumerate(chips[:MAX_CHIPS], 1)}}
    (folder / "ships.json").write_text(json.dumps(data), encoding="utf-8")
    page = folder / "index.html"
    page.write_text(PAGE.replace("__TITLE__", html.escape(title)).replace("__DATA__", json.dumps(data).replace("</", "<\\/")), encoding="utf-8")
    return page
