"""Read ESA's own SLC: the reference we compare our image with.

A Sentinel-1 SLC product is a .SAFE folder with, for each polarisation,

    annotation/s1c-s1-slc-hh-....xml     what the image means: time of each line, range of each
                                         column, orbit, Doppler, bandwidths, lat/lon grid
    measurement/s1c-s1-slc-hh-....tiff   the image: complex numbers, two 16-bit integers each

    esa = EsaSLC.open("data/S1C_S1_SLC__1SDH_....SAFE", "hh")
    esa.t_first, esa.dt      GPS time of line 0 [s], time between two lines
    esa.r_first, esa.dr      slant range of column 0 [m], between two columns
    esa.data[1000:1100]      the lines you ask for (nothing else is read)

Times: ESA writes UTC, the packets carry GPS time. GPS time has no leap seconds, so the two
have drifted apart by 18 s since 2017 (no new leap second announced up to the end of 2026).
"""

from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from ..level0.constants import C_LIGHT
from ..stripmap.orbit import Orbit

GPS_EPOCH = datetime(1980, 1, 6)
GPS_MINUS_UTC = 18                 # [s] since 2017-01-01


# ----------------------------------------------------------------------------- time
def utc_to_gps(s: str) -> float:
    """'2026-12-19T12:10:33.123456' (UTC) -> GPS seconds, as in the packet headers."""
    return (datetime.fromisoformat(s.strip().removesuffix("Z")) - GPS_EPOCH).total_seconds() + GPS_MINUS_UTC


def gps_to_utc(t: float) -> str:
    return (GPS_EPOCH + timedelta(seconds=float(t) - GPS_MINUS_UTC)).isoformat(timespec="microseconds")


# ----------------------------------------------------------------------------- the image
class ComplexTiff:
    """The lines of an ESA measurement TIFF, read only when asked for.

    A TIFF starts with a table of (tag, type, count, value): 256 = width, 257 = height,
    273 = where each strip of lines starts in the file. ESA does not compress the pixels: they are
    int16 real, int16 imaginary, real, imaginary... so once we know where the strips are,
    reading is just "go there and take the numbers"."""

    TYPES = {1: "B", 3: "H", 4: "I", 16: "Q"}

    def __init__(self, path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            head = f.read(16)
            e = {b"II": "<", b"MM": ">"}.get(head[:2])
            magic = struct.unpack(e + "H", head[2:4])[0] if e else None
            if magic not in (42, 43):
                raise ValueError(f"{self.path.name} is not a TIFF file")
            big = magic == 43                                  # BigTIFF: for files over 4 GB
            at = struct.unpack(e + ("Q" if big else "I"), head[8:16] if big else head[4:8])[0]
            f.seek(at)
            n = struct.unpack(e + ("Q" if big else "H"), f.read(8 if big else 2))[0]
            size, inline = (20, 8) if big else (12, 4)
            table, tags = f.read(n * size), {}
            for k in range(n):
                row = table[k * size:(k + 1) * size]
                tag, kind, count = struct.unpack(e + ("HHQ" if big else "HHI"), row[:size - inline])
                if kind not in self.TYPES:
                    continue
                code = np.dtype(e + self.TYPES[kind])
                raw = row[size - inline:]
                if count * code.itemsize > inline:             # too long for the table: stored elsewhere
                    f.seek(struct.unpack(e + ("Q" if big else "I"), raw)[0])
                    raw = f.read(count * code.itemsize)
                tags[tag] = np.frombuffer(raw, code, count)
        compression = int(tags.get(259, [1])[0])
        bits = int(np.sum(tags.get(258, [0])))
        if compression != 1 or bits != 32:
            raise ValueError(f"{self.path.name}: expected uncompressed 16-bit complex pixels, "
                             f"found compression {compression}, {bits} bits per pixel")
        self.shape = (int(tags[257][0]), int(tags[256][0]))
        rows = int(tags.get(278, [self.shape[0]])[0])
        i = np.arange(self.shape[0])
        self.line_at = tags[273].astype(np.int64)[i // rows] + (i % rows) * self.shape[1] * 4
        if self.path.stat().st_size < self.line_at.max() + self.shape[1] * 4:
            raise ValueError(f"{self.path.name} is truncated: unzip or download it again")
        self._bytes = np.memmap(self.path, np.uint8, "r")
        self._int16 = np.dtype(e + "i2")

    def __getitem__(self, key) -> np.ndarray:
        """tiff[lines] or tiff[lines, columns], slices with step 1 -> complex64."""
        rows, cols = key if isinstance(key, tuple) else (key, slice(None))
        r0, r1, _ = rows.indices(self.shape[0])
        c0, c1, _ = cols.indices(self.shape[1])
        out = np.empty((max(0, r1 - r0), max(0, c1 - c0)), np.complex64)
        for k, r in enumerate(range(r0, r1)):
            a = self.line_at[r]
            v = self._bytes[a + 4 * c0:a + 4 * c1].view(self._int16)
            out[k].real, out[k].imag = v[0::2], v[1::2]
        return out


# ----------------------------------------------------------------------------- the product
@dataclass
class EsaSLC:
    data: ComplexTiff | np.ndarray
    name: str
    pol: str
    t_first: float                 # GPS time of line 0 [s] (zero Doppler)
    dt: float                      # time between lines [s]
    r_first: float                 # slant range of column 0 [m]
    dr: float                      # between columns [m]
    prf: float
    orbit: Orbit
    doppler: list = field(default_factory=list)      # (GPS time, t0, polynomial) of the Doppler centroid
    bandwidth: dict = field(default_factory=dict)    # range_hz, azimuth_hz, range_window, azimuth_window
    grid: dict = field(default_factory=dict)         # time, range, lat, lon, height: 1-D arrays
    info: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.data.shape

    @classmethod
    def open(cls, safe, pol: str) -> "EsaSLC":
        safe, pol = Path(safe), pol.lower()
        xml = sorted((safe / "annotation").glob(f"s1?-*-slc-{pol}-*.xml"))
        if not xml:
            raise FileNotFoundError(f"no {pol.upper()} annotation in {safe}")
        tiff = [p for ext in ("tiff", "tif") for p in (safe / "measurement").glob(f"{xml[0].stem}.{ext}")]
        if not tiff:
            raise FileNotFoundError(f"no {pol.upper()} image in {safe / 'measurement'}")
        a = read_annotation(xml[0])
        data = ComplexTiff(tiff[0])
        if data.shape != a["info"].pop("shape"):
            raise ValueError(f"{tiff[0].name}: size {data.shape} differs from its annotation")
        return cls(data=data, name=safe.name, pol=pol, **a)

    def doppler_at(self, t: float, r) -> np.ndarray:
        """ESA's Doppler centroid at the slant ranges r, from the estimate nearest in time."""
        _, t0, poly = min(self.doppler, key=lambda d: abs(d[0] - t))
        return np.polyval(poly[::-1], 2 * np.asarray(r) / C_LIGHT - t0)


def read_annotation(path) -> dict:
    """The few numbers we need among the thousands of an annotation file."""
    root = ET.parse(path).getroot()
    text = lambda p, at=root: at.findtext(p).strip()           # noqa: E731
    num = lambda p, at=root: float(text(p, at))                # noqa: E731
    img = "imageAnnotation/imageInformation/"
    proc = "imageAnnotation/processingInformation/"
    swath = root.find(proc + "swathProcParamsList/swathProcParams")
    down = "generalAnnotation/downlinkInformationList/downlinkInformation/"

    states = root.findall("generalAnnotation/orbitList/orbit")
    xyz = lambda s, k: [num(f"{k}/{c}", s) for c in "xyz"]     # noqa: E731
    orbit = Orbit.from_pvt({"t": np.array([utc_to_gps(text("time", s)) for s in states]),
                            "pos": np.array([xyz(s, "position") for s in states]),
                            "vel": np.array([xyz(s, "velocity") for s in states])})
    points = root.findall("geolocationGrid/geolocationGridPointList/geolocationGridPoint")
    grid = {k: np.array([num(tag, p) for p in points])
            for k, tag in (("lat", "latitude"), ("lon", "longitude"), ("height", "height"))}
    grid["time"] = np.array([utc_to_gps(text("azimuthTime", p)) for p in points])
    grid["range"] = np.array([num("slantRangeTime", p) for p in points]) * C_LIGHT / 2
    return dict(
        t_first=utc_to_gps(text(img + "productFirstLineUtcTime")), dt=num(img + "azimuthTimeInterval"),
        r_first=num(img + "slantRangeTime") * C_LIGHT / 2,
        dr=C_LIGHT / 2 / num("generalAnnotation/productInformation/rangeSamplingRate"),
        prf=num(down + "prf"), orbit=orbit, grid=grid,
        doppler=[(utc_to_gps(text("azimuthTime", d)), num("t0", d),
                  np.array(text("dataDcPolynomial", d).split(), float))
                 for d in root.findall("dopplerCentroid/dcEstimateList/dcEstimate")],
        bandwidth={f"{ax}_{k}": f(f"{ax}Processing/{tag}", swath) for ax in ("range", "azimuth") for k, tag, f in
                   (("hz", "processingBandwidth", num), ("window", "windowType", text), ("coef", "windowCoefficient", num))},
        info={"shape": (int(num(img + "numberOfLines")), int(num(img + "numberOfSamples"))),
              "mode": text("adsHeader/mode"), "rank": int(num(down + "downlinkValues/rank")),
              "internal_delay_s": float(root.findtext(".//replicaInformation/referenceReplica/timeDelay") or "nan"),
              "bistatic_corrected": text(proc + "bistaticDelayCorrectionApplied") == "true"})


# ----------------------------------------------------------------------------- which product?
def _key(name: str):
    """S1C_S1_RAW__0SDH_<start>_<stop>_<orbit>_<datatake>_<id>.SAFE -> what the raw data and the SLC
    of one acquisition share: satellite and beam, polarisations, orbit, datatake."""
    p = name.removesuffix(".SAFE").split("_")
    return (p[0], p[1], p[4][-2:], p[-3], p[-2]) if len(p) == 10 else None


def _overlap_s(a: str, b: str) -> float:
    t = [datetime.strptime(s, "%Y%m%dT%H%M%S") for n in (a, b) for s in n.split("_")[5:7]]
    return (min(t[1], t[3]) - max(t[0], t[2])).total_seconds()


def best_match(raw_name: str, names, t_gps: float | None = None) -> str | None:
    """The SLC of the same datatake that contains the time t_gps (the middle of our image), or
    else the one sharing the most seconds with the raw product. ESA cuts a datatake in slices,
    and the SLC slices do not start exactly where the raw ones do."""
    key = _key(raw_name)
    same = [n for n in names if key and "_SLC_" in n and _key(n) == key]
    if t_gps is not None and same:
        # names are in whole UTC seconds
        t = GPS_EPOCH + timedelta(seconds=t_gps - GPS_MINUS_UTC)

        def outside(n):
            a, b = (datetime.strptime(s, "%Y%m%dT%H%M%S") for s in n.split("_")[5:7])
            return max((a - t).total_seconds(), (t - b).total_seconds())
        n = min(same, key=outside)
        return n if outside(n) <= 1 else None
    same = [n for n in same if _overlap_s(raw_name, n) > 0]
    return max(same, key=lambda n: _overlap_s(raw_name, n), default=None)


def find_in_catalogue(raw_name: str, t_gps: float | None = None):
    """Ask Copernicus for the SLC made from this raw product (no account needed)."""
    import urllib.parse

    from ..catalog import cdse
    p = raw_name.removesuffix(".SAFE").split("_")
    if len(p) != 10:
        raise ValueError(f"{raw_name} does not look like a Sentinel-1 product name")
    day = datetime.strptime(p[5], "%Y%m%dT%H%M%S")
    flt = (f"Collection/Name eq 'SENTINEL-1' and startswith(Name,'{p[0]}_{p[1]}_SLC_') "
           f"and contains(Name,'_{p[-3]}_{p[-2]}_') "
           f"and ContentDate/Start gt {day - timedelta(hours=1):%Y-%m-%dT%H:%M:%S.000Z} "
           f"and ContentDate/Start lt {day + timedelta(hours=1):%Y-%m-%dT%H:%M:%S.000Z}")
    url = cdse.CATALOGUE + "?" + urllib.parse.urlencode({"$filter": flt, "$top": "50"}, quote_via=urllib.parse.quote)
    found = {v["Name"]: v for v in cdse._get_json(url).get("value", [])}
    name = best_match(raw_name, found, t_gps)
    return cdse.Product.from_odata(found[name]) if name else None
