"""Pictures of a catalogue search, to choose an acquisition with your eyes.

    plot_timeline(products, aoi)     when: every acquisition on a time axis, one row per
                                     relative orbit (= same viewing geometry, repeats every 12 days
                                     per satellite), colour = ascending / descending
    plot_footprints(products, aoi)   where: the footprints over your AOI (lon/lat)
    write_map_html(products, aoi)    the same on an interactive OpenStreetMap (open in a browser)
"""

from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from .cdse import fill_opacities

ASC, DESC, UNKNOWN = "#2a6fdb", "#e8743b", "0.55"
AOI_COLOUR = "#c0392b"


def _colour(p):
    return {"ASCENDING": ASC, "DESCENDING": DESC}.get(p.orbit_direction or "", UNKNOWN)


def plot_timeline(products, aoi=None, title=None):
    fig, ax = plt.subplots(2, 1, figsize=(13, 6.5), height_ratios=[3, 1.2], sharex=True,
                           constrained_layout=True)
    if not products:
        ax[0].text(0.5, 0.5, "no acquisition found", ha="center", va="center", transform=ax[0].transAxes)
        return fig
    keys = sorted({(p.relative_orbit or 0, p.orbit_direction or "") for p in products})
    row = {k: i for i, k in enumerate(keys)}
    for i, p in enumerate(products):
        y = row[(p.relative_orbit or 0, p.orbit_direction or "")]
        cov = p.coverage if p.coverage is not None else 1.0
        ax[0].scatter(p.start_dt, y, s=30 + 170 * cov, color=_colour(p), alpha=0.85,
                      marker="o" if p.focusable else "s", edgecolor="k", lw=0.4, zorder=3)
        ax[0].annotate(str(i), (p.start_dt, y), xytext=(0, 9), textcoords="offset points",
                       ha="center", fontsize=7, color="0.25")
    ax[0].set_yticks(range(len(keys)))
    short = {"ASCENDING": "asc", "DESCENDING": "desc"}
    ax[0].set_yticklabels([f"rel. orbit {r or '?'} {short.get(d, '?')}" for r, d in keys], fontsize=8)
    ax[0].set_ylim(-0.7, len(keys) - 0.3)
    ax[0].grid(alpha=0.3)
    for c, lab in [(ASC, "ascending (flying north, evening for S1)"), (DESC, "descending (morning)")]:
        ax[0].scatter([], [], color=c, s=60, label=lab)
    ax[0].scatter([], [], color="w", edgecolor="k", s=30, label="marker size = share of the AOI covered")
    ax[0].legend(loc="upper left", fontsize=8, frameon=False, ncols=3)
    span = (products[-1].start_dt - products[0].start_dt).days
    ax[0].set_title(title or f"{len(products)} acquisitions over {aoi.name if aoi else 'the area'}"
                    f" in {span} days (numbers = index for `sarfocus download`)")

    months = Counter((p.start_dt.year, p.start_dt.month, p.orbit_direction) for p in products)
    import datetime as _dt
    for d, c, off in [("ASCENDING", ASC, -4), ("DESCENDING", DESC, 4)]:
        xs = sorted({(y, m) for y, m, dd in months if dd == d})
        ax[1].bar([_dt.datetime(y, m, 15) + _dt.timedelta(days=off) for y, m in xs],
                  [months[(y, m, d)] for y, m in xs], width=8, color=c)
    ax[1].set(ylabel="per month")
    ax[1].grid(alpha=0.3, axis="y")
    ax[1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax[1].xaxis.get_major_locator()))
    return fig


def plot_footprints(products, aoi=None, title=None, max_labels=40):
    fig, ax = plt.subplots(figsize=(8, 8), constrained_layout=True)
    for i, (p, fill) in enumerate(zip(products, fill_opacities(products))):
        if not p.footprint:
            continue
        x, y = np.array(p.footprint).T
        ax.plot(x, y, color=_colour(p), lw=1, alpha=0.7)
        ax.fill(x, y, color=_colour(p), alpha=fill, lw=0)
        if i < max_labels:
            ax.text(x.mean(), y.mean(), str(i), fontsize=7, color=_colour(p), ha="center", va="center")
    if aoi is not None:
        if aoi.is_point:
            ax.plot(*aoi.ring[0], "*", ms=16, color=AOI_COLOUR, mec="k", label=aoi.name)
        else:
            x, y = np.array(aoi.ring).T
            ax.fill(x, y, color=AOI_COLOUR, alpha=0.35, label=aoi.name)
            ax.plot(x, y, color=AOI_COLOUR, lw=2)
        ax.legend(loc="upper right", fontsize=8)
    lat0 = aoi.centre[1] if aoi is not None else 45
    ax.set_aspect(1 / max(np.cos(np.radians(lat0)), 0.1))
    ax.set(xlabel="longitude [deg]", ylabel="latitude [deg]",
           title=title or "Footprints (blue = ascending, orange = descending)")
    ax.grid(alpha=0.3)
    return fig


_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 body{{margin:0;font:13px system-ui,sans-serif;display:flex;height:100vh}}
 #map{{flex:1}} #side{{width:430px;overflow:auto;border-left:1px solid #ccc}}
 h1{{font-size:15px;margin:10px}} .hint{{margin:0 10px 8px;color:#555}}
 table{{border-collapse:collapse;width:100%}} td,th{{padding:3px 6px;text-align:left;white-space:nowrap}}
 tr:hover,tr.sel{{background:#fff3c4;cursor:pointer}} th{{position:sticky;top:0;background:#f4f4f4}}
 .leaflet-popup-content{{word-break:break-all}} .asc{{color:{asc}}} .desc{{color:{desc}}} code{{background:#eee;padding:1px 3px}}
</style></head><body>
<div id="map"></div>
<div id="side"><h1>{title}</h1>
<p class="hint">Click a row or a footprint. Download with <code>sarfocus download N</code>.
Blue = ascending, orange = descending. Red = your area.</p>
<table><thead><tr><th>#</th><th>date (UTC)</th><th>sat</th><th>beam</th><th>pass</th><th>rel</th><th>cover</th></tr></thead>
<tbody id="rows"></tbody></table></div>
<script>
const P = {products};
const AOI = {aoi};
const map = L.map('map');
L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',
  {{maxZoom: 18, attribution: '&copy; OpenStreetMap contributors'}}).addTo(map);
const layers = [];
const rows = document.getElementById('rows');
function pick(i) {{
  layers.forEach((l, j) => l && l.setStyle({{weight: j === i ? 4 : 1, fillOpacity: j === i ? 0.15 : P[j].fill}}));
  document.querySelectorAll('#rows tr').forEach((r, j) => r.classList.toggle('sel', j === i));
  if (layers[i]) {{ layers[i].bringToFront(); layers[i].openPopup(); }}
}}
P.forEach((p, i) => {{
  const c = p.dir === 'ASCENDING' ? '{asc}' : (p.dir === 'DESCENDING' ? '{desc}' : '#888');
  if (p.ring.length) {{
    const l = L.polygon(p.ring.map(([x, y]) => [y, x]), {{color: c, weight: 1, opacity: 0.6, fillOpacity: p.fill}})
      .bindPopup(`<b>#${{i}}</b> ${{p.date}}<br>${{p.name}}<br>${{p.dir || ''}} rel. orbit ${{p.rel ?? '?'}}<br>` +
                 `AOI covered: ${{p.cov}}<br><code>sarfocus download ${{i}}</code>`)
      .on('click', () => pick(i)).addTo(map);
    layers.push(l);
  }} else layers.push(null);
  const tr = document.createElement('tr');
  tr.innerHTML = `<td>${{i}}</td><td>${{p.date}}</td><td>${{p.sat}}</td><td>${{p.beam}}</td>` +
    `<td class="${{p.dir === 'ASCENDING' ? 'asc' : 'desc'}}">${{p.dir === 'ASCENDING' ? 'asc' : (p.dir === 'DESCENDING' ? 'desc' : '?')}}</td>` +
    `<td>${{p.rel ?? '?'}}</td><td>${{p.cov}}</td>`;
  tr.onclick = () => pick(i);
  rows.appendChild(tr);
}});
let bounds;
if (AOI) {{
  const g = L.geoJSON(AOI, {{style: {{color: '{aoi_colour}', weight: 3, fillOpacity: 0.3}}}}).addTo(map);
  bounds = g.getBounds();
}}
const all = layers.filter(Boolean);
if (all.length) {{ const b = L.featureGroup(all).getBounds(); bounds = bounds ? bounds.extend(b) : b; }}
if (bounds) map.fitBounds(bounds.pad(0.1)); else map.setView([45, 5], 4);
</script></body></html>
"""


def write_map_html(products, aoi, path, title=None) -> Path:
    """Interactive Leaflet map. Needs internet in the browser (OpenStreetMap tiles, Leaflet from unpkg)."""
    rows = [{"name": p.name, "date": f"{p.start_dt:%Y-%m-%d %H:%M}", "sat": p.platform, "beam": p.beam,
             "dir": p.orbit_direction, "rel": p.relative_orbit, "ring": [list(q) for q in p.footprint], "fill": fill,
             "cov": "?" if p.coverage is None else f"{100 * p.coverage:.0f}%"} for p, fill in zip(products, fill_opacities(products))]
    title = title or f"Sentinel-1 over {aoi.name if aoi else 'the area'}: {len(products)} acquisitions"
    page = _HTML.format(title=html.escape(title), products=json.dumps(rows),
                        aoi=json.dumps(aoi.to_geojson() if aoi else None),
                        asc=ASC, desc=DESC, aoi_colour=AOI_COLOUR)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page)
    return path
