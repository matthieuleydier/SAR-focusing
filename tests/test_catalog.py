"""Catalogue search, AOI parsing and the `sarfocus` command, without network:
the Copernicus catalogue is replaced by a fake that answers like the real OData API."""

import json
import math
import urllib.parse
from datetime import datetime, timedelta, timezone

import pytest

from sarfocus import cli
from sarfocus.catalog import AOI, Product, coverage, load_results, parse_aoi
from sarfocus.catalog import cdse


# ----------------------------------------------------------------------------- AOI
def test_parse_point_bbox_wkt_geojson(tmp_path):
    p = parse_aoi("43.6,1.44")
    assert p.is_point and p.ring == [(1.44, 43.6)] and p.wkt == "POINT(1.440000 43.600000)"
    c = parse_aoi("43.6, 1.44, 20km")
    assert c.area_km2() == pytest.approx(math.pi * 20**2, rel=0.02)
    b = parse_aoi("1.2,43.4,1.7,43.8")
    assert b.bounds == (1.2, 43.4, 1.7, 43.8) and b.wkt.startswith("POLYGON((1.2")
    w = parse_aoi("POLYGON((1 43, 2 43, 2 44, 1 44, 1 43))")
    assert w.ring[0] == w.ring[-1] and len(w.ring) == 5
    f = tmp_path / "zone.geojson"
    f.write_text(json.dumps({"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": {
        "type": "Polygon", "coordinates": [[[1, 43], [2, 43], [2, 44], [1, 43]]]}}]}))
    g = parse_aoi(str(f))
    assert g.name == "zone" and len(g.ring) == 4
    with pytest.raises(ValueError):
        parse_aoi("95,1")                     # latitude out of range
    with pytest.raises(ValueError):
        parse_aoi("Toulouse", geocode=False)


def test_coverage():
    fp = [(1, 43), (2, 43), (2, 44), (1, 44), (1, 43)]
    assert coverage(AOI.from_bbox(1.2, 43.2, 1.8, 43.8), fp) == pytest.approx(1)
    assert coverage(AOI.from_bbox(1.5, 43.2, 2.5, 43.8), fp) == pytest.approx(0.5, abs=1e-6)
    assert coverage(AOI.from_bbox(3, 43, 4, 44), fp) == 0
    assert coverage(AOI.from_point(43.5, 1.5), fp) == 1
    assert coverage(AOI.from_point(43.5, 2.5), fp) == 0


# ----------------------------------------------------------------------------- fake catalogue
def fake_footprint(lon, lat, ascending, length_km=170, width_km=80):
    """A Stripmap-like footprint: a long strip along the (tilted) ground track."""
    k = 111.0
    head = math.radians(-12 if ascending else 192)          # roughly the S1 ground track heading
    ux, uy = math.sin(head) / math.cos(math.radians(lat)), math.cos(head)
    vx, vy = math.cos(head) / math.cos(math.radians(lat)), -math.sin(head)
    L, W = length_km / 2 / k, width_km / 2 / k
    pts = [(lon + sa * L * ux + sb * W * vx, lat + sa * L * uy + sb * W * vy)
           for sa, sb in [(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]]
    return {"type": "Polygon", "coordinates": [[list(p) for p in pts]]}


def fake_products(n=14, lon=1.44, lat=43.6):
    t0 = datetime(2025, 1, 3, 17, 50, tzinfo=timezone.utc)
    out = []
    for i in range(n):
        asc = i % 3 != 0
        t = t0 + timedelta(days=6 * i, hours=0 if asc else -11.5)
        sat = "S1C" if i % 2 else "S1A"
        beam = ["S3", "S4", "S1"][i % 3]
        name = (f"{sat}_{beam}_RAW__0SDH_{t:%Y%m%dT%H%M%S}_{t + timedelta(seconds=25):%Y%m%dT%H%M%S}"
                f"_0{57000 + i}_07{i:04X}_ABCD.SAFE")
        out.append({
            "Id": f"00000000-0000-0000-0000-{i:012d}", "Name": name, "ContentLength": 1_600_000_000,
            "Online": True, "ContentDate": {"Start": t.strftime("%Y-%m-%dT%H:%M:%S.123000Z"),
                                            "End": (t + timedelta(seconds=25)).strftime("%Y-%m-%dT%H:%M:%S.000Z")},
            "GeoFootprint": fake_footprint(lon + 0.3 * ((i % 4) - 1.5), lat + 0.2 * ((i % 5) - 2), asc),
            "Attributes": [
                {"@odata.type": "#OData.CSC.StringAttribute", "Name": "orbitDirection",
                 "Value": "ASCENDING" if asc else "DESCENDING", "ValueType": "String"},
                {"@odata.type": "#OData.CSC.IntegerAttribute", "Name": "relativeOrbitNumber",
                 "Value": 30 if asc else 110, "ValueType": "Integer"},
            ],
        })
    return out


@pytest.fixture
def fake_catalogue(monkeypatch):
    calls = []
    values = fake_products()

    def get_json(url, timeout=60):
        calls.append(url)
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        if "$skip" in q:                                    # second page
            return {"value": values[8:]}
        if q["$filter"][0].startswith("Name eq") or q["$filter"][0].startswith("Id eq"):
            return {"value": values[:1]}
        return {"value": values[:8], "@odata.nextLink": url + "&$skip=8"}

    monkeypatch.setattr(cdse, "_get_json", get_json)
    return calls


def test_search_builds_query_and_follows_pages(fake_catalogue):
    aoi = parse_aoi("1.2,43.4,1.7,43.8")
    res = cdse.search(aoi, start="2025-01-01", end="2025-04-30", orbit_direction="asc", relative_orbit=30)
    assert len(res) == 14 and len(fake_catalogue) == 2
    flt = urllib.parse.parse_qs(urllib.parse.urlsplit(fake_catalogue[0]).query)["$filter"][0]
    assert "OData.CSC.Intersects(area=geography'SRID=4326;POLYGON((1.200000 43.400000" in flt
    assert "ContentDate/Start gt 2025-01-01T00:00:00.000Z" in flt
    assert "ContentDate/Start lt 2025-05-01T00:00:00.000Z" in flt          # end date is inclusive
    assert "contains(Name,'_RAW__0')" in flt and "contains(Name,'_S3_')" in flt
    assert "Value eq 'ASCENDING'" in flt and "IntegerAttribute/Value eq 30" in flt
    p = res[0]
    assert p.focusable and p.mode == "SM" and p.beam == "S3" and p.polarisation == "HH+HV"
    assert p.orbit_direction == "DESCENDING" and p.relative_orbit == 110 and p.absolute_orbit == 57000
    assert 0 < p.coverage <= 1 and p.start_dt.year == 2025
    assert all(a.start_dt <= b.start_dt for a, b in zip(res, res[1:]))


def test_product_roundtrip(tmp_path):
    p = Product.from_odata(fake_products(1)[0], parse_aoi("43.6,1.44"))
    cdse.save_results(tmp_path / "s.json", [p], parse_aoi("43.6,1.44"), {"where": "x"})
    q, aoi, query = load_results(tmp_path / "s.json")
    assert q[0] == p and aoi.is_point and query == {"where": "x"}


def test_parse_date():
    assert cdse.parse_date("2025-03-01").isoformat() == "2025-03-01T00:00:00+00:00"
    assert cdse.parse_date("2025-03-01", end_of_day=True).day == 2
    ago = datetime.now(timezone.utc) - cdse.parse_date("-30d")
    assert abs(ago.total_seconds() - 30 * 86400) < 60


# ----------------------------------------------------------------------------- the command
def test_cli_search_list_and_plots(fake_catalogue, tmp_path, capsys):
    ws = ["--workspace", str(tmp_path)]
    assert cli.main(ws + ["search", "43.6,1.44,15km", "--start", "2025-01-01", "--end", "2025-04-30"]) == 0
    out = capsys.readouterr().out
    assert "14 products" in out and "sarfocus download N" in out
    for f in ("search_map.html", "search_timeline.png", "search_footprints.png"):
        assert (tmp_path / "outputs" / "search" / f).stat().st_size > 1000
    html = (tmp_path / "outputs" / "search" / "search_map.html").read_text()
    assert "leaflet" in html and "S1A_S3_RAW__0SDH" in html
    assert cli.main(ws + ["list"]) == 0
    assert "14 products" in capsys.readouterr().out


def test_cli_errors_are_short(tmp_path, capsys):
    assert cli.main(["--workspace", str(tmp_path), "focus"]) == 1
    assert "no .SAFE folder" in capsys.readouterr().out
    assert cli.main(["--workspace", str(tmp_path), "download", "3"]) == 1
    assert "sarfocus search" in capsys.readouterr().out


def test_download_follows_redirect_with_token(monkeypatch, tmp_path):
    """The token must be sent again after the redirect to the storage host."""
    import io
    import zipfile
    import urllib.error

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("S1A_TEST.SAFE/manifest.safe", "<xml/>")
    seen = []

    class Resp(io.BytesIO):
        headers = {"Content-Length": str(len(buf.getvalue()))}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class Opener:
        def open(self, req, timeout=0):
            seen.append((req.full_url, req.get_header("Authorization")))
            if "download.dataspace" in req.full_url:
                raise urllib.error.HTTPError(req.full_url, 302, "Found", {"Location": "https://zipper.example/f"}, None)
            return Resp(buf.getvalue())

    monkeypatch.setattr(cdse.urllib.request, "build_opener", lambda *a: Opener())
    p = Product(id="abc", name="S1A_TEST.SAFE", start="2025-01-01T00:00:00Z", end="")
    safe = cdse.download(p, tmp_path, token="TOKEN")
    assert safe == tmp_path / "S1A_TEST.SAFE" and (safe / "manifest.safe").exists()
    assert [a for _, a in seen] == ["Bearer TOKEN", "Bearer TOKEN"]
    assert not (tmp_path / "S1A_TEST.zip").exists()


def test_read_manifest(tmp_path):
    from sarfocus.level0.manifest import describe, read_manifest
    safe = tmp_path / "S1A_S3_RAW__0SDH_X.SAFE"
    safe.mkdir()
    (safe / "manifest.safe").write_text("""<xfdu:XFDU><metadataSection>
      <safe:acquisitionPeriod><safe:startTime>2025-01-03T17:50:00.123456</safe:startTime>
      <safe:stopTime>2025-01-03T17:50:25.000000</safe:stopTime></safe:acquisitionPeriod>
      <safe:orbitNumber type="start">57000</safe:orbitNumber><safe:orbitNumber type="stop">57000</safe:orbitNumber>
      <safe:relativeOrbitNumber type="start">30</safe:relativeOrbitNumber>
      <s1:pass>ASCENDING</s1:pass><s1sar:mode>SM</s1sar:mode><s1sar:swath>S3</s1sar:swath>
      <gml:coordinates>43.1,1.0 43.2,2.0 44.1,2.1 44.0,1.1</gml:coordinates>
    </metadataSection></xfdu:XFDU>""")
    m = read_manifest(safe)
    assert m["orbit_direction"] == "ASCENDING" and m["relative_orbit"] == 30 and m["absolute_orbit"] == 57000
    assert m["swath"] == "S3" and m["start_time"].startswith("2025-01-03T17:50")
    assert m["footprint"][0] == (1.0, 43.1) and m["footprint"][0] == m["footprint"][-1]
    assert "ascending, relative 30" in describe(m)
    assert read_manifest(tmp_path) == {}


def test_cli_accepts_values_starting_with_minus():
    a = cli.build_parser().parse_args(["search", "-1.2,43,0.5,44", "--start", "-3y", "--end", "-1m"])
    assert (a.where, a.start, a.end) == ("-1.2,43,0.5,44", "-3y", "-1m")
