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
    """The Stripmap images in outputs/: one entry per product, with its polarisations."""
    found: dict[str, dict] = {}
    for path in sorted(ws.outputs.glob("*/slc_*.npz")):
        try:
            head = SLC.peek(path)
            if head.meta.get("mode", "SM") != "SM" or "orbit" not in head.meta or head.meta.get("looks", [1, 1]) != [1, 1]:
                continue
            grid = RadarGrid.from_slc(head)
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as e:
            log.debug(f"  {path}: {e}")
            continue
        m = head.meta
        entry = found.setdefault(path.parent.name, {
            "product": path.parent.name, "date": str(m.get("start_time") or "")[:10] or f"t = {grid.t0:.0f} s", "files": {}, "grid": grid, "meta": m})
        entry["files"][m.get("polarisation", "?")] = path
    return list(found.values())


def find_pairs(ws) -> list[dict]:
    groups: dict[tuple, list] = {}
    for im in focused_images(ws):
        m = im["meta"]
        demo = im["product"].startswith("S1X_DEMO")
        if demo and not im["product"].startswith("S1X_DEMO_IFG"):
            continue                                              # the other synthetic products are alone in their orbit
        key = ("demo",) if demo else (m.get("relative_orbit"), m.get("orbit_direction"))
        groups.setdefault(key, []).append(im)
    out = []
    for key, images in groups.items():
        images.sort(key=lambda im: im["grid"].t0)
        first, rows, pairs = images[0], [], []
        pols = [set(im["files"]) for im in images]
        for a, im in enumerate(images):
            for b in range(a + 1, len(images)):
                other, h = images[b], _height(im["meta"])
                both = sorted(pols[a] & pols[b])
                try:
                    share = overlap(im["grid"], other["grid"], h)
                    if not both or share < MIN_OVERLAP:
                        continue
                    base = pair_baseline(im["grid"], other["grid"], h, im["meta"]["wavelength_m"], im["meta"].get("range_bandwidth_hz"))
                except (ValueError, np.linalg.LinAlgError):
                    continue
                pairs.append({"a": im["product"], "b": other["product"], "date_a": im["date"], "date_b": other["date"], "pols": both,
                              "overlap": share, **base.to_dict()})
            rows.append({"product": im["product"], "date": im["date"], "pols": sorted(im["files"]),
                         "bt_days": (im["grid"].t0 - first["grid"].t0) / 86400, "bn": _bn_from(first, im)})
        # an image too far from the first one has no Bn: it is not drawn on the chart
        known = {r["product"] for r in rows if r["bn"] is not None}
        name = "Simulated pair" if key == ("demo",) else f"Relative orbit {key[0] or '?'}, {str(key[1] or '?').lower()}"
        out.append({"name": name, "images": [r for r in rows if r["product"] in known],
                    "pairs": [p for p in pairs if p["a"] in known and p["b"] in known]})
    return sorted(out, key=lambda g: (g["name"] == "Simulated pair", -len(g["pairs"])))


def _bn_from(first, im) -> float | None:
    if im is first:
        return 0.0
    g, h = first["grid"], _height(first["meta"])
    t, r = g.time_range(g.shape[0] / 2, g.shape[1] / 2)
    try:
        return baseline_at(g.orbit, im["grid"].orbit, *radar_to_ground(g.orbit, float(t), float(r), h), h)[0]
    except ValueError:
        return None
