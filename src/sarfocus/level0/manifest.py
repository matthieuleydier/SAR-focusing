"""What the .SAFE `manifest.safe` (XML) says about the acquisition: when, where,
which orbit. The packets themselves don't give the footprint on the ground.

    info = read_manifest("data/S1A_S3_RAW__0SDV_....SAFE")
    info["start_time"], info["orbit_direction"], info["relative_orbit"], info["footprint"]

Parsed with regular expressions on purpose: the tags are stable across
processing baselines, and we don't need to deal with the XML namespaces.
Missing fields are simply absent from the dict (e.g. the synthetic --demo product).
"""

from __future__ import annotations

import re
from pathlib import Path


def _tag(xml: str, name: str, attr: str | None = None):
    a = rf'[^>]*{attr}' if attr else r"[^>]*"
    m = re.search(rf"<(?:\w+:)?{name}{a}>\s*([^<]+?)\s*</(?:\w+:)?{name}>", xml)
    return m[1] if m else None


def read_manifest(safe_dir) -> dict:
    path = Path(safe_dir) / "manifest.safe"
    if not path.exists():
        return {}
    xml = path.read_text(errors="replace")
    out = {}
    for key, tag, attr in [("start_time", "startTime", None), ("stop_time", "stopTime", None),
                           ("orbit_direction", "pass", None), ("mode", "mode", None), ("swath", "swath", None),
                           ("absolute_orbit", "orbitNumber", 'type="start"'),
                           ("relative_orbit", "relativeOrbitNumber", 'type="start"'),
                           ("platform_number", "number", None)]:
        v = _tag(xml, tag, attr)
        if v is not None:
            out[key] = int(v) if key.endswith("orbit") and v.isdigit() else v
    coords = _tag(xml, "coordinates")
    if coords:   # Sentinel-1 manifests list "lat,lon lat,lon ..."
        pts = []
        for pair in coords.split():
            lat, lon = map(float, pair.split(",")[:2])
            pts.append((lon, lat))
        if pts and pts[0] != pts[-1]:
            pts.append(pts[0])
        out["footprint"] = pts
    return out


def describe(info: dict) -> str:
    if not info:
        return "  (no manifest.safe: footprint and orbit unknown)"
    lines = []
    if "start_time" in info:
        lines.append(f"  acquired      {info['start_time']} .. {info.get('stop_time', '?')} UTC")
    if "mode" in info or "swath" in info:
        lines.append(f"  mode / beam   {info.get('mode', '?')} / {info.get('swath', '?')}")
    if "orbit_direction" in info:
        lines.append(f"  orbit         {info['orbit_direction'].lower()}, relative {info.get('relative_orbit', '?')}, "
                     f"absolute {info.get('absolute_orbit', '?')}")
    if "footprint" in info:
        lons, lats = zip(*info["footprint"])
        lines.append(f"  footprint     lat {min(lats):.3f} .. {max(lats):.3f}, lon {min(lons):.3f} .. {max(lons):.3f}")
    return "\n".join(lines)
