"""Search and download Sentinel-1 products on the Copernicus Data Space Ecosystem (CDSE).

    from sarfocus.catalog import parse_aoi, search
    aoi = parse_aoi("Toulouse")
    products = search(aoi, start="2025-01-01", end="2025-06-30", level="raw", mode="sm")
    for p in products: print(p.line())
    path = download(products[0], "data/")        # needs a free CDSE account

Searching needs no account. Downloading does: the credentials are read from
CDSE_USER / CDSE_PASS (and CDSE_TOTP for two-factor accounts), else from
~/.netrc (machine identity.dataspace.copernicus.eu), else asked for.

How the catalogue (OData API) is queried
----------------------------------------
* where:   OData.CSC.Intersects(area=geography'SRID=4326;POLYGON((lon lat, ...))')
* when:    ContentDate/Start gt <start> and ContentDate/Start lt <end>
* what:    the product *name* carries mission, mode, level and polarisations:

      S1A_S3_RAW__0SDV_20250101T171504_..._057187_070A2B_1234
      │   │  │     ││└┴ polarisations: DV = dual VV+VH, DH = HH+HV, SV/SH = single
      │   │  │     │└ class S (standard)
      │   │  │     └ level 0
      │   │  └ product type RAW (also SLC, GRDH, OCN)
      │   └ mode: S1..S6 = Stripmap beams, IW, EW, WV
      └ satellite S1A / S1B / S1C / S1D

* orbit direction and relative orbit are product *attributes*.
"""

from __future__ import annotations

import getpass
import http.client
import json
import logging
import netrc
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..net import PATIENT, SERVER_BUSY, NetworkError, explain, is_temporary, pause, with_retries
from .aoi import AOI, coverage

CATALOGUE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
DOWNLOAD = "https://download.dataspace.copernicus.eu/odata/v1/Products({id})/$value"
TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
NETRC_HOST = "identity.dataspace.copernicus.eu"
USER_AGENT = "sarfocus (educational SAR processor)"

LEVELS = {"raw": "_RAW__0", "slc": "_SLC__1", "grd": "_GRD", "ocn": "_OCN__2"}
MODES = {"sm": [f"_S{i}_" for i in range(1, 7)], "iw": ["_IW_"], "ew": ["_EW_"], "wv": ["_WV_"]}
log = logging.getLogger("sarfocus")
PAGE = 1000          # largest $top the catalogue accepts


# ============================================================================ products
@dataclass
class Product:
    """One catalogue entry, with what you need to choose it."""
    id: str
    name: str
    start: str                              # ISO 8601 UTC
    end: str
    size_mb: float = 0.0
    online: bool = True
    footprint: list = field(default_factory=list)     # ring of (lon, lat)
    orbit_direction: str | None = None      # ASCENDING / DESCENDING
    relative_orbit: int | None = None
    coverage: float | None = None           # fraction of the AOI inside the footprint

    # --- everything below is read from the name
    @property
    def platform(self) -> str:
        return self.name[:3]

    @property
    def mode(self) -> str:
        m = self.name[4:6]
        return "SM" if m.startswith("S") and m[1].isdigit() else m

    @property
    def beam(self) -> str:
        return self.name[4:6]

    @property
    def product_type(self) -> str:
        return self.name[7:10]

    @property
    def level(self) -> int:
        return int(self.name[12]) if self.name[12].isdigit() else -1

    @property
    def polarisation(self) -> str:
        code = self.name[14:16]
        return {"DV": "VV+VH", "DH": "HH+HV", "SV": "VV", "SH": "HH", "HH": "HH", "VV": "VV"}.get(code, code)

    @property
    def absolute_orbit(self) -> int | None:
        parts = self.name.split("_")
        try:
            return int(parts[-3])
        except (IndexError, ValueError):
            return None

    @property
    def start_dt(self) -> datetime:
        return _parse_time(self.start)

    @property
    def focusable(self) -> bool:
        """What sarfocus can focus: Level-0 products, in every mode."""
        return self.mode in ("SM", "IW", "EW", "WV") and self.product_type == "RAW"

    def line(self, index: int | None = None) -> str:
        d = {"ASCENDING": "asc", "DESCENDING": "desc"}.get(self.orbit_direction or "", "?")
        cov = "" if self.coverage is None else f"{100 * self.coverage:5.0f}%"
        rel = f"{self.relative_orbit:3d}" if self.relative_orbit else "  ?"
        num = f"{index:3d}  " if index is not None else ""
        return (f"{num}{self.start_dt:%Y-%m-%d %H:%M}  {self.platform}  {self.beam}  {self.product_type}  "
                f"{self.polarisation:<6} {d:<4} rel {rel}  {cov:>5}  {self.size_mb / 1e3:5.1f} GB"
                f"{'' if self.online else '  (offline)'}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d) -> "Product":
        d = dict(d)
        d["footprint"] = [tuple(p) for p in d.get("footprint", [])]
        return cls(**d)

    @classmethod
    def from_odata(cls, v: dict, aoi: AOI | None = None) -> "Product":
        attrs = {a.get("Name"): a.get("Value") for a in v.get("Attributes", []) or []}
        rel = attrs.get("relativeOrbitNumber")
        p = cls(
            id=v["Id"], name=v["Name"],
            start=v.get("ContentDate", {}).get("Start", ""), end=v.get("ContentDate", {}).get("End", ""),
            size_mb=(v.get("ContentLength") or 0) / 1e6, online=bool(v.get("Online", True)),
            footprint=footprint_ring(v),
            orbit_direction=attrs.get("orbitDirection"),
            relative_orbit=int(rel) if rel not in (None, "") else None,
        )
        if aoi is not None and p.footprint:
            p.coverage = coverage(aoi, p.footprint)
        return p


def fill_opacities(products: list[Product], total: float = 0.12) -> list[float]:
    """How much to fill each footprint on a map so that the ground stays visible.

    Transparent layers add up: 200 footprints at 3 % hide 1 - 0.97^200 = 99.8 % of the map.
    The acquisitions of one track (relative orbit + pass) see the same ground, so one footprint
    per track is enough to show it: the best placed is filled, the others keep only their outline.
    All the fills together stay under `total`."""
    best: dict = {}
    for i, p in enumerate(products):
        k = (p.relative_orbit, p.orbit_direction)
        if p.footprint and (k not in best or (p.coverage or 0) > (products[best[k]].coverage or 0)):
            best[k] = i
    each = round(min(0.06, total / max(len(best), 1)), 4)
    return [each if best.get((p.relative_orbit, p.orbit_direction)) == i else 0.0 for i, p in enumerate(products)]


def footprint_ring(v: dict) -> list:
    """Outer ring of the product footprint, from GeoFootprint (GeoJSON) or Footprint (WKT)."""
    g = v.get("GeoFootprint")
    if isinstance(g, dict) and g.get("coordinates"):
        c = g["coordinates"]
        ring = c[0] if g["type"] == "Polygon" else c[0][0]
        return [(float(x), float(y)) for x, y, *_ in ring]
    w = v.get("Footprint")
    if isinstance(w, str) and "POLYGON" in w.upper():
        from .aoi import _first_ring_of_wkt
        return _first_ring_of_wkt(w.split(";", 1)[-1])
    return []


def _parse_time(s: str) -> datetime:
    s = s.replace("Z", "+00:00")
    if "." in s:                                   # trim to microseconds for fromisoformat
        head, rest = s.split(".", 1)
        frac, tz = rest[:6], rest[rest.find("+"):] if "+" in rest else ""
        s = f"{head}.{frac.ljust(6, '0')}{tz}"
    dt = datetime.fromisoformat(s)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def parse_date(s, default: datetime | None = None, end_of_day: bool = False) -> datetime:
    """'2025-03-01', '2025-03-01T12:00', 'today', '-30d' (30 days ago), or a datetime."""
    if s is None:
        return default
    if isinstance(s, datetime):
        return s if s.tzinfo else s.replace(tzinfo=timezone.utc)
    s = str(s).strip().lower()
    now = datetime.now(timezone.utc)
    if s in ("today", "now"):
        return now
    if s.startswith("-") and s[-1] in "dwmy" and s[1:-1].isdigit():
        n = int(s[1:-1]) * {"d": 1, "w": 7, "m": 30, "y": 365}[s[-1]]
        return now - timedelta(days=n)
    dt = _parse_time(s.upper() if "t" in s else s)
    if end_of_day and len(s) == 10:
        dt += timedelta(days=1)
    return dt


# ============================================================================ search
def build_filter(aoi: AOI | None, start: datetime, end: datetime, level: str | None = "raw",
                 mode: str | None = "sm", orbit_direction: str | None = None,
                 relative_orbit: int | None = None, platforms=None, polarisation: str | None = None) -> str:
    """The OData $filter string (printed with --verbose, handy to learn the API)."""
    f = ["Collection/Name eq 'SENTINEL-1'",
         f"ContentDate/Start gt {start:%Y-%m-%dT%H:%M:%S.000Z}",
         f"ContentDate/Start lt {end:%Y-%m-%dT%H:%M:%S.000Z}"]
    if aoi is not None:
        f.append(f"OData.CSC.Intersects(area=geography'SRID=4326;{aoi.wkt}')")
    if level and level != "any":
        f.append(f"contains(Name,'{LEVELS[level.lower()]}')")
    if mode and mode != "any":
        f.append("(" + " or ".join(f"contains(Name,'{m}')" for m in MODES[mode.lower()]) + ")")
    if platforms:
        f.append("(" + " or ".join(f"startswith(Name,'{p.upper()}_')" for p in platforms) + ")")
    if polarisation:
        f.append(f"contains(Name,'{polarisation.upper()}_')")          # DV, DH, SV, SH
    if orbit_direction:
        d = {"asc": "ASCENDING", "desc": "DESCENDING"}.get(orbit_direction.lower(), orbit_direction.upper())
        f.append("Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'orbitDirection' and "
                 f"att/OData.CSC.StringAttribute/Value eq '{d}')")
    if relative_orbit:
        f.append("Attributes/OData.CSC.IntegerAttribute/any(att:att/Name eq 'relativeOrbitNumber' and "
                 f"att/OData.CSC.IntegerAttribute/Value eq {int(relative_orbit)})")
    return " and ".join(f)


def _host(url: str) -> str:
    return urllib.parse.urlsplit(url).netloc


def _get_json(url: str, timeout: float = 60) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})

    def get():
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    try:
        return with_retries(get, _host(url))
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:500]
        raise RuntimeError(f"catalogue answered HTTP {e.code}: {body}") from None


def search(aoi: AOI | None, start="-365d", end="today", level: str | None = "raw", mode: str | None = "sm",
           orbit_direction=None, relative_orbit=None, platforms=None, polarisation=None,
           min_coverage: float = 0.0, limit: int = 500, verbose: bool = False) -> list[Product]:
    """Products intersecting `aoi` acquired between `start` and `end`, oldest first."""
    t0 = parse_date(start)
    t1 = parse_date(end, end_of_day=True)
    if t1 <= t0:
        raise ValueError(f"empty date window: {t0:%Y-%m-%d} .. {t1:%Y-%m-%d}")
    flt = build_filter(aoi, t0, t1, level, mode, orbit_direction, relative_orbit, platforms, polarisation)
    if verbose:
        print("OData $filter:", flt, file=sys.stderr)
    q = {"$filter": flt, "$orderby": "ContentDate/Start asc", "$top": str(min(PAGE, limit)),
         "$expand": "Attributes"}
    url = CATALOGUE + "?" + urllib.parse.urlencode(q, quote_via=urllib.parse.quote)
    out: list[Product] = []
    while url and len(out) < limit:
        page = _get_json(url)
        out += [Product.from_odata(v, aoi) for v in page.get("value", [])]
        url = page.get("@odata.nextLink")
    out = out[:limit]
    if min_coverage > 0:
        out = [p for p in out if p.coverage is None or p.coverage >= min_coverage]
    return out


def get_product(id_or_name: str) -> Product:
    """Look one product up by its Id (UUID) or its name."""
    s = id_or_name.strip()
    if len(s) == 36 and s.count("-") == 4:
        flt = f"Id eq {s}"
    else:
        flt = f"Name eq '{s if s.endswith('.SAFE') else s + '.SAFE'}'"
    url = CATALOGUE + "?" + urllib.parse.urlencode({"$filter": flt, "$expand": "Attributes"},
                                                   quote_via=urllib.parse.quote)
    vals = _get_json(url).get("value", [])
    if not vals:
        raise LookupError(f"no product {s!r} in the catalogue")
    return Product.from_odata(vals[0])


# ============================================================================ search results on disk
def save_results(path, products: list[Product], aoi: AOI | None = None, query: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"aoi": aoi.to_dict() if aoi else None, "query": query or {},
                                "products": [p.to_dict() for p in products]}, indent=1))


def load_results(path) -> tuple[list[Product], AOI | None, dict]:
    d = json.loads(Path(path).read_text())
    aoi = AOI.from_dict(d["aoi"]) if d.get("aoi") else None
    return [Product.from_dict(p) for p in d["products"]], aoi, d.get("query", {})


# ============================================================================ download
def credentials(interactive: bool = True) -> tuple[str, str, str | None]:
    user, pw = os.environ.get("CDSE_USER"), os.environ.get("CDSE_PASS")
    if not (user and pw):
        try:
            auth = netrc.netrc().authenticators(NETRC_HOST)
        except (FileNotFoundError, netrc.NetrcParseError):
            auth = None
        if auth:
            user, _, pw = auth
    if not (user and pw):
        if not (interactive and sys.stdin.isatty()):
            raise RuntimeError("no CDSE credentials: set CDSE_USER and CDSE_PASS, or add "
                               f"'machine {NETRC_HOST} login ... password ...' to ~/.netrc")
        print("Copernicus Data Space account (free: https://dataspace.copernicus.eu)")
        user = user or input("  e-mail: ").strip()
        pw = getpass.getpass("  password: ")
    return user, pw, os.environ.get("CDSE_TOTP")


def access_token(user: str, password: str, totp: str | None = None, **retry) -> str:
    """Log in: a token, valid about 10 minutes. `retry`: waits, on_wait of net.with_retries."""
    form = {"client_id": "cdse-public", "grant_type": "password", "username": user, "password": password}
    if totp:
        form["totp"] = totp
    req = urllib.request.Request(TOKEN_URL, data=urllib.parse.urlencode(form).encode(),
                                 headers={"User-Agent": USER_AGENT})

    def post():
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r).get("access_token")
    try:
        tok = with_retries(post, _host(TOKEN_URL), **retry)
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read()).get("error_description", "")
        except Exception:  # noqa: BLE001
            msg = ""
        raise RuntimeError(f"CDSE login failed (HTTP {e.code}) {msg}. Check CDSE_USER / CDSE_PASS; "
                           "log in once at https://dataspace.copernicus.eu to be sure.") from None
    if not tok:
        raise RuntimeError("CDSE login answered without an access token")
    return tok


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def _open_authorised(url: str, token: str, first_byte: int = 0, max_hops: int = 5):
    """GET with the bearer token, following redirects by hand so the token is
    sent on every hop (the download service redirects to another host).
    first_byte > 0 asks for the rest of the file only (the server may ignore it)."""
    headers = {"Authorization": f"Bearer {token}", "User-Agent": USER_AGENT}
    if first_byte:
        headers["Range"] = f"bytes={first_byte}-"
    opener = urllib.request.build_opener(_NoRedirect)
    for _ in range(max_hops):
        req = urllib.request.Request(url, headers=headers)
        try:
            return opener.open(req, timeout=120)
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
                url = urllib.parse.urljoin(url, e.headers["Location"])
                continue
            if e.code in SERVER_BUSY or (e.code == 416 and first_byte):
                raise                              # 416: the server can't continue our partial file
            raise RuntimeError(f"download failed: HTTP {e.code} {e.read()[:300]!r}") from None
    raise RuntimeError("too many redirects")


class TokenSource:
    """source() -> a valid token: logs in again when the last one is too old."""
    LIFETIME = 8 * 60                              # CDSE tokens last ~10 min

    def __init__(self, user: str, password: str, totp: str | None = None):
        self.login = (user, password, totp)
        self.token, self.time = None, 0.0

    def __call__(self, waits=PATIENT, on_wait=None) -> str:
        if self.token is None or time.time() - self.time > self.LIFETIME:
            if self.token is not None and self.login[2]:
                raise RuntimeError("the session expired, and a two-factor code works only once: log in again")
            self.token, self.time = access_token(*self.login, waits=waits, on_wait=on_wait), time.time()
        return self.token

    @property
    def usable(self) -> bool:
        """False when only a new two-factor code can help."""
        return not (self.login[2] and self.token and time.time() - self.time > self.LIFETIME)


def _progress(done: int, total: int, t0: float, start: int = 0):
    rate = (done - start) / max(time.time() - t0, 1e-3) / 1e6
    if total:
        frac = done / total
        bar = "#" * int(30 * frac)
        eta = (total - done) / max(rate * 1e6, 1)
        print(f"\r  [{bar:<30}] {100 * frac:5.1f}%  {done / 1e9:5.2f}/{total / 1e9:.2f} GB  "
              f"{rate:5.1f} MB/s  {eta / 60:4.1f} min left", end="", flush=True)
    else:
        print(f"\r  {done / 1e9:5.2f} GB  {rate:5.1f} MB/s", end="", flush=True)


def _fetch(url: str, part: Path, get_token, progress, on_wait=None, waits=PATIENT):
    """Download url into the file `part`. When the connection is cut: wait, then ask for the
    missing bytes only. `part` stays on disk after a failure, so the next call continues it."""
    host, failures, best = _host(url), 0, 0
    while True:
        have = start = part.stat().st_size if part.exists() else 0
        best = max(best, have)
        try:
            with _open_authorised(url, get_token(), have) as r:
                size = int(r.headers.get("Content-Length") or 0)
                # 206 = the rest of the file, from the byte we asked for. Otherwise: the whole file again
                resumed = have > 0 and getattr(r, "status", 200) == 206 and \
                    (r.headers.get("Content-Range") or "").startswith(f"bytes {have}-")
                if resumed:
                    log.info(f"  continuing after the first {have / 1e9:.2f} GB")
                else:
                    have = start = 0
                total, t0 = have + size if size else 0, time.time()
                with open(part, "ab" if resumed else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        have += len(chunk)
                        progress(have, total, t0, start)
            if total and have < total:             # read() just stops when the server hangs up
                raise ConnectionError(f"received {have / 1e9:.2f} of {total / 1e9:.2f} GB")
            return
        except urllib.error.HTTPError as e:
            if e.code == 416:
                part.unlink()                      # start again from zero
                continue
            error = e
        except NetworkError:                       # the login already did its own retries
            raise
        except (OSError, http.client.HTTPException) as e:
            if not is_temporary(e):                # e.g. disk full
                raise
            error = e
        if have > best:                            # further than ever: not the same failure again
            failures = 0
        if failures == len(waits):
            kept = part.stat().st_size / 1e9 if part.exists() else 0
            raise NetworkError(explain(error, host) + (
                f" The {kept:.2f} GB already received are kept: the next download continues from there."
                if kept >= 0.01 else "")) from error
        pause(error, host, failures, waits, on_wait)
        failures += 1


def download(product: Product | str, dest_dir="data", unzip: bool = True, keep_zip: bool = False,
             token=None, progress=None, on_wait=None) -> Path:
    """Download one product (zipped .SAFE) into dest_dir and unzip it. Returns the .SAFE path
    (or the zip if unzip=False). Already downloaded products are not fetched again, and an
    interrupted download continues where it stopped.

    token: a token, or a function that returns a fresh one (they expire after 10 minutes).
    progress(done, total, t0, start): bytes on disk, file size, and the time and byte where this
    connection started. on_wait(message): called when the connection is lost, before trying again."""
    if isinstance(product, str):
        product = get_product(product)
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    stem = product.name.removesuffix(".SAFE")
    safe = dest / (stem + ".SAFE")
    if safe.exists():
        print(f"  already here: {safe}")
        return safe
    zpath = dest / (stem + ".zip")
    if not zpath.exists():
        if not product.online:
            print("  note: product is offline (long-term archive); the server may take a while to restore it")
        if progress is None:
            progress, on_wait = _progress, on_wait or (lambda message: print())    # leave the bar's line
        if token is None:
            token = TokenSource(*credentials())
        part = zpath.with_suffix(".zip.part")
        _fetch(DOWNLOAD.format(id=product.id), part, token if callable(token) else lambda: token,
               progress, on_wait)
        print()
        part.rename(zpath)
    if not unzip:
        return zpath
    if progress not in (None, _progress):
        progress(-1, 0, 0, 0)                 # -1: unzipping
    new = []
    try:
        with zipfile.ZipFile(zpath) as z:
            tops = {n.split("/")[0] for n in z.namelist()}
            new = [dest / t for t in tops if not (dest / t).exists()]
            z.extractall(dest)
    except zipfile.BadZipFile as e:           # every file in a zip has a checksum
        zpath.unlink()
        for folder in new:                    # do not leave half a product behind
            shutil.rmtree(folder, ignore_errors=True)
        raise RuntimeError(f"the downloaded file is damaged ({e}). It was deleted: download it again.") from None
    if not keep_zip:
        zpath.unlink()
    if not safe.exists():                     # name inside the zip differs: find it
        found = sorted(dest.glob(stem[:40] + "*.SAFE"))
        safe = found[0] if found else safe
    return safe


def disk_free_gb(path) -> float:
    return shutil.disk_usage(Path(path).resolve() if Path(path).exists() else Path.cwd()).free / 1e9
