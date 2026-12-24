"""Area Of Interest (AOI): *where* you want to look.

One string is enough, the type is guessed:

    "Toulouse"                    a place name, looked up on OpenStreetMap (Nominatim)
    "43.60,1.44"                  a point: latitude,longitude (Google Maps order)
    "43.60,1.44,20km"             a point with a radius -> a circle of 20 km
    "1.2,43.4,1.7,43.8"           a box: west,south,east,north (lon/lat, degrees)
    "POLYGON((1 43, 2 43, ...))"  WKT, lon/lat
    "my_area.geojson"             a GeoJSON file (first polygon found)

Everything becomes a polygon ring of (lon, lat) vertices, which is what the
Copernicus catalogue wants (as WKT) and what we draw on the maps.
"""

from __future__ import annotations

import json
import math
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from ..net import NetworkError, with_retries

EARTH_RADIUS_KM = 6371.0
NOMINATIM = "https://nominatim.openstreetmap.org/search"
PHOTON = "https://photon.komoot.io/api/"
USER_AGENT = "sarfocus (educational SAR processor)"

_NUM = r"[-+]?\d+(?:\.\d*)?"


@dataclass
class AOI:
    ring: list[tuple[float, float]]   # closed ring of (lon, lat); a single vertex for a point
    name: str = "AOI"

    # ------------------------------------------------------------------ builders
    @classmethod
    def from_point(cls, lat: float, lon: float, radius_km: float = 0.0, name: str | None = None) -> "AOI":
        name = name or f"{lat:.4f},{lon:.4f}"
        if radius_km <= 0:
            return cls([(lon, lat)], name)
        # circle on the sphere, 36 vertices
        ring = []
        for k in range(36):
            az = 2 * math.pi * k / 36
            dlat = radius_km / EARTH_RADIUS_KM * math.cos(az)
            dlon = radius_km / EARTH_RADIUS_KM * math.sin(az) / max(math.cos(math.radians(lat)), 1e-6)
            ring.append((lon + math.degrees(dlon), lat + math.degrees(dlat)))
        return cls(ring + [ring[0]], f"{name} (r={radius_km:g} km)")

    @classmethod
    def from_bbox(cls, west: float, south: float, east: float, north: float, name: str | None = None) -> "AOI":
        if west >= east or south >= north:
            raise ValueError(f"bbox must be west,south,east,north with west<east and south<north, got "
                             f"{west},{south},{east},{north}")
        ring = [(west, south), (east, south), (east, north), (west, north), (west, south)]
        return cls(ring, name or f"bbox {west:g},{south:g},{east:g},{north:g}")

    @classmethod
    def from_wkt(cls, wkt: str, name: str = "WKT") -> "AOI":
        w = wkt.strip().upper()
        nums = [float(x) for x in re.findall(_NUM, wkt)]
        pairs = list(zip(nums[0::2], nums[1::2]))
        if w.startswith("POINT") and len(pairs) == 1:
            return cls(pairs, name)
        if not w.startswith(("POLYGON", "MULTIPOLYGON")) or len(pairs) < 4:
            raise ValueError(f"unsupported WKT (POINT or POLYGON expected): {wkt[:60]}")
        ring = _first_ring_of_wkt(wkt)
        return cls(_close(ring), name)

    @classmethod
    def from_geojson(cls, obj, name: str = "GeoJSON") -> "AOI":
        if isinstance(obj, (str, Path)):
            name = Path(obj).stem
            obj = json.loads(Path(obj).read_text())
        geom = _find_geometry(obj)
        if geom is None:
            raise ValueError("no Point / Polygon / MultiPolygon geometry in the GeoJSON")
        t, c = geom["type"], geom["coordinates"]
        if t == "Point":
            return cls([(float(c[0]), float(c[1]))], name)
        ring = c[0] if t == "Polygon" else c[0][0]
        return cls(_close([(float(x), float(y)) for x, y, *_ in ring]), name)

    @classmethod
    def from_place(cls, query: str, timeout: float = 20) -> "AOI":
        """Geocode a place name (OpenStreetMap); uses the best match's bounding box."""
        return geocode(query, limit=1, timeout=timeout)[0]

    # ------------------------------------------------------------------ properties
    @property
    def is_point(self) -> bool:
        return len(self.ring) == 1

    @property
    def wkt(self) -> str:
        if self.is_point:
            lon, lat = self.ring[0]
            return f"POINT({lon:.6f} {lat:.6f})"
        return "POLYGON((" + ",".join(f"{x:.6f} {y:.6f}" for x, y in self.ring) + "))"

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        xs, ys = zip(*self.ring)
        return min(xs), min(ys), max(xs), max(ys)

    @property
    def centre(self) -> tuple[float, float]:
        w, s, e, n = self.bounds
        return (w + e) / 2, (s + n) / 2

    def area_km2(self) -> float:
        return 0.0 if self.is_point else polygon_area_km2(self.ring)

    def to_geojson(self) -> dict:
        if self.is_point:
            return {"type": "Point", "coordinates": list(self.ring[0])}
        return {"type": "Polygon", "coordinates": [[list(p) for p in self.ring]]}

    def to_dict(self) -> dict:
        return {"name": self.name, "ring": self.ring}

    @classmethod
    def from_dict(cls, d) -> "AOI":
        return cls([tuple(p) for p in d["ring"]], d.get("name", "AOI"))

    def __str__(self):
        a = self.area_km2()
        return f"{self.name}  [{self.wkt if len(self.wkt) < 70 else self.wkt[:67] + '...'}]" + \
            (f"  {a:,.0f} km²" if a else "")


def _get(url: str, timeout: float):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Language": "en"})
    def get():
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    return with_retries(get, urllib.parse.urlsplit(url).netloc, waits=(1,))      # there are two services to try


def _box_or_point(label, west, south, east, north, lat, lon) -> AOI:
    if east - west < 1e-3 or north - south < 1e-3:          # a node (a summit, a village): a small circle
        return AOI.from_point(lat, lon, 5.0, label)
    return AOI.from_bbox(west, south, east, north, label)


def geocode(query: str, limit: int = 5, timeout: float = 20) -> list[AOI]:
    """Places matching `query`, best first: OpenStreetMap Nominatim, else Photon (also OSM data)."""
    errors = []
    try:
        hits = _get(NOMINATIM + "?" + urllib.parse.urlencode({"q": query, "format": "jsonv2", "limit": limit}),
                    timeout)
        out = []
        for h in hits:
            south, north, west, east = map(float, h["boundingbox"])
            parts = [x.strip() for x in h.get("display_name", query).split(",")]
            label = ", ".join(dict.fromkeys([parts[0]] + parts[-1:]))       # "Toulouse, France"
            out.append(_box_or_point(label, west, south, east, north, float(h["lat"]), float(h["lon"])))
        if out:
            return out
    except (OSError, ValueError, KeyError) as e:
        errors.append(f"Nominatim: {e}")
    try:
        feats = _get(PHOTON + "?" + urllib.parse.urlencode({"q": query, "limit": limit}), timeout).get("features", [])
        out = []
        for f in feats:
            pr, (lon, lat) = f.get("properties", {}), f["geometry"]["coordinates"][:2]
            label = ", ".join(x for x in dict.fromkeys([pr.get("name") or query, pr.get("country")]) if x)
            if pr.get("extent"):
                west, north, east, south = map(float, pr["extent"])
                out.append(_box_or_point(label, west, south, east, north, lat, lon))
            else:
                out.append(AOI.from_point(lat, lon, 5.0, label))
        if out:
            return out
    except (OSError, ValueError, KeyError) as e:
        errors.append(f"Photon: {e}")
        if isinstance(e, NetworkError):                     # not "place not found": we could not ask
            raise
    raise ValueError(f"place not found: {query!r}" + (f" ({'; '.join(errors)})" if errors else ""))


def parse_aoi(text: str, geocode: bool = True) -> AOI:
    """Guess what `text` is (see the module docstring) and build the AOI."""
    t = text.strip()
    if Path(t).suffix.lower() in (".json", ".geojson") and Path(t).exists():
        return AOI.from_geojson(t)
    if t.upper().startswith(("POINT", "POLYGON", "MULTIPOLYGON")):
        return AOI.from_wkt(t)
    m = re.fullmatch(rf"\s*({_NUM})\s*,\s*({_NUM})\s*(?:,\s*({_NUM})\s*km)?\s*", t, re.I)
    if m:
        lat, lon = float(m[1]), float(m[2])
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError(f"point must be latitude,longitude: got {t}")
        return AOI.from_point(lat, lon, float(m[3] or 0))
    nums = re.fullmatch(rf"\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*", t)
    if nums:
        return AOI.from_bbox(*(float(nums[i]) for i in range(1, 5)))
    if not geocode:
        raise ValueError(f"cannot read {text!r} as a point, a box, WKT or GeoJSON")
    return AOI.from_place(t)


# ---------------------------------------------------------------------------- geometry helpers
def _close(ring):
    ring = [tuple(map(float, p)) for p in ring]
    return ring if ring[0] == ring[-1] else ring + [ring[0]]


def _first_ring_of_wkt(wkt: str):
    inner = wkt[wkt.index("(") :]
    first = re.search(r"\(\s*\(+([^()]*)\)", inner)
    pts = [tuple(float(v) for v in p.split()[:2]) for p in first[1].split(",")]
    return pts


def _find_geometry(obj):
    if not isinstance(obj, dict):
        return None
    if obj.get("type") in ("Point", "Polygon", "MultiPolygon"):
        return obj
    if obj.get("type") == "Feature":
        return _find_geometry(obj.get("geometry"))
    for f in obj.get("features", []):
        g = _find_geometry(f)
        if g is not None:
            return g
    return None


def _project(ring, lat0):
    """Local equirectangular projection to km (good enough for areas and overlaps)."""
    k = math.pi / 180 * EARTH_RADIUS_KM
    c = math.cos(math.radians(lat0))
    return [(x * k * c, y * k) for x, y in ring]


def _shoelace(pts) -> float:
    return 0.5 * sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]))


def polygon_area_km2(ring) -> float:
    lat0 = sum(p[1] for p in ring) / len(ring)
    pts = _project(_open(ring), lat0)
    return abs(_shoelace(pts))


def _open(ring):
    ring = list(ring)
    return ring[:-1] if len(ring) > 1 and ring[0] == ring[-1] else ring


def _convex_hull(pts):
    pts = sorted(set(pts))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]        # counter-clockwise


def _clip(subject, clip_ccw):
    """Sutherland-Hodgman: part of polygon `subject` inside the convex polygon `clip_ccw`."""
    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0

    def cut(p, q, a, b):
        x1, y1, x2, y2 = *p, *q
        x3, y3, x4, y4 = *a, *b
        d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if d == 0:
            return q
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / d
        return x1 + t * (x2 - x1), y1 + t * (y2 - y1)

    out = list(subject)
    for a, b in zip(clip_ccw, clip_ccw[1:] + clip_ccw[:1]):
        if not out:
            break
        inp, out = out, []
        for p, q in zip(inp, inp[1:] + inp[:1]):
            if inside(q, a, b):
                if not inside(p, a, b):
                    out.append(cut(p, q, a, b))
                out.append(q)
            elif inside(p, a, b):
                out.append(cut(p, q, a, b))
    return out


def coverage(aoi: AOI, footprint_ring) -> float:
    """Fraction of the AOI inside a (convex) footprint: 0..1. For a point AOI, 0 or 1."""
    if not footprint_ring:
        return float("nan")
    lat0 = aoi.centre[1]
    hull = _convex_hull(_project(_open(footprint_ring), lat0))
    if aoi.is_point:
        p = _project(aoi.ring, lat0)[0]
        return 1.0 if len(_clip([p, p, p], hull)) == 3 else 0.0
    subj = _project(_open(aoi.ring), lat0)
    if _shoelace(subj) < 0:
        subj = subj[::-1]
    a = abs(_shoelace(subj))
    inter = _clip(subj, hull)
    return min(1.0, abs(_shoelace(inter)) / a) if len(inter) >= 3 and a > 0 else 0.0
