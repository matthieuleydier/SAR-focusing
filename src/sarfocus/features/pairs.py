"""Which of the focused images can make an interferogram together?

    groups = find_pairs(workspace)         # one group per orbit: its images, its possible pairs, with Bn and Bt

Only the metadata of the SLCs are read (orbit, times), so it is fast even with many images."""

from __future__ import annotations

import logging
import zipfile

import numpy as np

from ..geocode import radar_to_ground
from ..mapping import RadarGrid
from ..slc import SLC
from .baseline import baseline_at, overlap, pair_baseline

log = logging.getLogger("sarfocus")
MIN_OVERLAP = 0.2


def _height(meta) -> float:
    return float(meta.get("aoi", {}).get("mean_height_m") or 0.0)


def focused_images(ws) -> list[dict]:
    """The images in outputs/ that could interfere: one entry per product. Its `files` and `grids` are per image: "hh" in Stripmap,
    "vv_iw1", "vv_iw2"... in IW and EW, where each sub-swath is an image of its own."""
    found: dict[str, dict] = {}
    for path in sorted(ws.outputs.glob("*/slc_*.npz")):
        try:
            head = SLC.peek(path)
            if head.meta.get("mode", "SM") not in ("SM", "IW", "EW") or "orbit" not in head.meta or head.meta.get("looks", [1, 1]) != [1, 1]:
                continue
            grid = RadarGrid.from_slc(head)
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as e:
            log.debug(f"  {path}: {e}")
            continue
        m = head.meta
        entry = found.setdefault(path.parent.name, {
            "product": path.parent.name, "date": str(m.get("start_time") or "")[:10] or f"t = {grid.t0:.0f} s", "files": {}, "grids": {}, "grid": grid, "meta": m})
        key = path.stem.removeprefix("slc_") if m.get("swath") else m.get("polarisation", "?")
        entry["files"][key], entry["grids"][key] = path, grid
    return list(found.values())


def find_pairs(ws) -> list[dict]:
    groups: dict[tuple, list] = {}
    for im in focused_images(ws):
        m = im["meta"]
        demo = im["product"].startswith("S1X_DEMO")
        if demo and not im["product"].startswith("S1X_DEMO_IFG"):
            continue                                              # the other synthetic products are alone in their orbit
        key = ("demo", m.get("mode", "SM")) if demo else (m.get("relative_orbit"), m.get("orbit_direction"), m.get("mode", "SM"))
        groups.setdefault(key, []).append(im)
    out = []
    for key, images in groups.items():
        images.sort(key=lambda im: im["grid"].t0)
        first, rows, pairs = images[0], [], []
        for a, im in enumerate(images):
            for b in range(a + 1, len(images)):
                other, h = images[b], _height(im["meta"])
                try:
                    share = {q: overlap(im["grids"][q], other["grids"][q], h) for q in sorted(set(im["files"]) & set(other["files"]))}
                    both = [q for q in share if share[q] >= MIN_OVERLAP]
                    if not both:
                        continue
                    base = pair_baseline(im["grids"][both[0]], other["grids"][both[0]], h, im["meta"]["wavelength_m"], im["meta"].get("range_bandwidth_hz"))
                except (ValueError, np.linalg.LinAlgError):
                    continue
                pairs.append({"a": im["product"], "b": other["product"], "date_a": im["date"], "date_b": other["date"], "pols": both,
                              "mode": key[-1],
                              "overlap": max(share.values()), **base.to_dict()})
            rows.append({"product": im["product"], "date": im["date"], "pols": sorted(im["files"]),
                         "bt_days": (im["grid"].t0 - first["grid"].t0) / 86400, "bn": _bn_from(first, im)})
        # an image too far from the first one has no Bn: it is not drawn on the chart
        known = {r["product"] for r in rows if r["bn"] is not None}
        name = ("Simulated pair" if key[0] == "demo" else f"Relative orbit {key[0] or '?'}, {str(key[1] or '?').lower()}") \
            + ("" if key[-1] == "SM" else f", {key[-1]}")
        out.append({"name": name, "images": [r for r in rows if r["product"] in known],
                    "pairs": [p for p in pairs if p["a"] in known and p["b"] in known]})
    return sorted(out, key=lambda g: (g["name"].startswith("Simulated pair"), -len(g["pairs"])))


def _bn_from(first, im) -> float | None:
    if im is first:
        return 0.0
    g, h = first["grid"], _height(first["meta"])
    t, r = g.time_range(g.shape[0] / 2, g.shape[1] / 2)
    try:
        return baseline_at(g.orbit, im["grid"].orbit, *radar_to_ground(g.orbit, float(t), float(r), h), h)[0]
    except ValueError:
        return None
