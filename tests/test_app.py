"""`sarfocus app`: the local web server, with the Copernicus catalogue faked."""

import json
import os
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from sarfocus.app.server import App, make_handler
from sarfocus.catalog import cdse
from sarfocus.workspace import Workspace
from test_catalog import fake_products


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(cdse, "_get_json", lambda url, timeout=60: {"value": fake_products()})
    monkeypatch.delenv("CDSE_USER", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))                  # no ~/.netrc
    app = App(Workspace.default(tmp_path))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), None)
    httpd.RequestHandlerClass = make_handler(app, httpd.server_port)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", app
    httpd.shutdown()
    httpd.server_close()


def call(url, body=None, headers=None):
    h = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers=h)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_page_state_and_search(server, tmp_path):
    base, _ = server
    code, page = call(base + "/")
    assert code == 200 and b"leaflet" in page and b"/api/search" in page
    code, st = call(base + "/api/state")
    assert code == 200 and json.loads(st)["credentials"] is False
    ring = [[1.3, 43.5], [1.6, 43.5], [1.6, 43.7], [1.3, 43.7], [1.3, 43.5]]
    code, r = call(base + "/api/search", {"ring": ring, "name": "box", "start": "2025-01-01", "end": "2025-04-30"})
    r = json.loads(r)
    assert code == 200 and len(r["products"]) == 14 and r["products"][3]["index"] == 3
    assert r["products"][0]["focusable"] and r["products"][0]["date"].startswith("2025-01")
    assert (tmp_path / "data" / "search.json").exists()
    st = json.loads(call(base + "/api/state")[1])                # the page restores the last search
    assert len(st["last_search"]["products"]) == 14 and st["last_search"]["aoi"]["type"] == "Polygon"
    # a point with a radius becomes a circle
    r = json.loads(call(base + "/api/search", {"ring": [[1.44, 43.6]], "radius_km": 10})[1])
    assert r["aoi"]["type"] == "Polygon" and 300 < r["aoi_km2"] < 330


def test_errors_and_guards(server, tmp_path):
    base, _ = server
    code, r = call(base + "/api/search", {})
    assert code == 400 and b"draw an area" in r
    code, _ = call(base + "/api/search", {"ring": [[1, 43]]}, {"Origin": "https://evil.example"})
    assert code == 403                                           # other web sites can't drive the app
    (tmp_path / "secret.txt").write_text("x")
    code, _ = call(base + "/files/../secret.txt")
    assert code == 404                                           # only files under outputs/
    code, r = call(base + "/api/focus", {"product": "nothing"})
    assert code == 404
    call(base + "/api/search", {"ring": [[1.44, 43.6]], "radius_km": 10})
    code, r = call(base + "/api/download", {"index": 0})          # no credentials anywhere
    assert code == 400 and b"CDSE" in r


def test_focus_job(server, tmp_path):
    pytest.importorskip("numba", reason="needs numba: uv sync --extra fast")
    from sarfocus.stripmap.simulate import write_fake_product
    import time
    base, app = server
    name = fake_products()[0]["Name"]
    write_fake_product(tmp_path / "data" / name, n_az=2048, n_rg=2048, n_clutter=8, pols=("hh",))
    call(base + "/api/search", {"ring": [[1.44, 43.6]], "radius_km": 10})
    code, job = call(base + "/api/focus", {"index": 0, "count": 2048, "plots": False})
    job = json.loads(job)
    assert code == 200 and job["state"] == "running"
    for _ in range(120):
        j = json.loads(call(base + f"/api/jobs/{job['id']}")[1])
        if j["state"] != "running":
            break
        time.sleep(0.5)
    assert j["state"] == "done", j["log"][-5:]
    assert any("azimuth compressed" in line for line in j["log"])
    figs = j["result"]["figures"]
    assert figs and figs[0].startswith("/files/")
    assert call(base + figs[0])[0] == 200                        # the quick look is served


def test_modes_and_demo(server, monkeypatch):
    import time
    base, app = server
    modes = json.loads(call(base + "/api/modes")[1])["modes"]
    assert [m["key"] for m in modes] == ["SM", "IW", "EW", "WV"] and modes[1]["swaths"] == ["IW1", "IW2", "IW3"]
    assert call(base + "/api/demo", {"mode": "xx"})[0] == 400

    # the job itself is tested in test_modes.py: here, only what the page receives
    def fake_demo(ws, mode):
        out = ws.output_dir(f"S1X_DEMO_{mode}_RAW.SAFE")
        (out / "figures" / "focus_4_unfolding.png").write_bytes(b"png")
        return out
    monkeypatch.setattr("sarfocus.pipeline.run_demo", fake_demo)
    job = json.loads(call(base + "/api/demo", {"mode": "iw"})[1])
    for _ in range(50):
        j = json.loads(call(base + f"/api/jobs/{job['id']}")[1])
        if j["state"] != "running":
            break
        time.sleep(0.1)
    assert j["state"] == "done", j["log"]
    (fig,) = j["result"]["figures"]
    assert "unfolding the Doppler" in j["result"]["captions"][fig] and call(base + fig)[1] == b"png"


# ----------------------------------------------------------------------------- fixes for Matthieu's report
def wait(base, job, timeout=30):
    import time
    for _ in range(int(timeout / 0.1)):
        j = json.loads(call(base + f"/api/jobs/{job['id']}")[1])
        if j["state"] != "running":
            return j
        time.sleep(0.1)
    raise AssertionError("job still running")


def test_typing_in_the_place_box_is_not_blocked(server):
    """An inline `onkeydown = e => e.key === 'Enter' && ...` returns false for every other key,
    which cancels the key press: nothing could be typed."""
    page = call(server[0] + "/")[1].decode()
    assert "onkeydown" not in page and "addEventListener('keydown'" in page


def test_geocode_lists_several_matches(server, monkeypatch):
    from sarfocus.catalog import aoi
    monkeypatch.setattr(aoi, "geocode", lambda q, limit=5, timeout=20: [
        aoi.AOI.from_bbox(1.3, 43.5, 1.6, 43.7, "Toulouse, France"), aoi.AOI.from_point(30, -80, 5, "Toulouse, USA")])
    r = json.loads(call(server[0] + "/api/geocode?q=Toulouse")[1])
    assert [h["name"] for h in r["results"]] == ["Toulouse, France", "Toulouse, USA (r=5 km)"]
    assert r["name"] == "Toulouse, France" and len(r["ring"]) == 5


def test_geocode_falls_back_to_photon(monkeypatch):
    from sarfocus.catalog import aoi
    def get(url, timeout):
        if "nominatim" in url:
            raise OSError("blocked")
        return {"features": [{"geometry": {"coordinates": [1.44, 43.6]},
                              "properties": {"name": "Toulouse", "country": "France", "extent": [1.35, 43.67, 1.52, 43.53]}}]}
    monkeypatch.setattr(aoi, "_get", get)
    hit = aoi.geocode("Toulouse")[0]
    assert hit.name == "Toulouse, France" and hit.bounds == (1.35, 43.53, 1.52, 43.67)


def test_reset_forgets_the_search(server, tmp_path):
    base, _ = server
    call(base + "/api/search", {"ring": [[1.44, 43.6]], "radius_km": 10})
    assert (tmp_path / "data" / "search.json").exists()
    assert call(base + "/api/reset", {})[0] == 200
    st = json.loads(call(base + "/api/state")[1])
    assert st["last_search"]["products"] == [] and not (tmp_path / "data" / "search.json").exists()


def test_download_several_then_focus_is_possible(server, tmp_path, monkeypatch):
    base, app = server
    monkeypatch.setattr(cdse, "access_token", lambda *a, **k: "TOKEN")
    monkeypatch.setenv("CDSE_USER", "u")
    monkeypatch.setenv("CDSE_PASS", "p")
    got = []

    def fake_download(p, dest, unzip=True, keep_zip=False, token=None, progress=None, on_wait=None):
        # the folder inside the zip ends with another product id than the catalogue name
        safe = dest / (p.name.removesuffix(".SAFE").rsplit("_", 1)[0] + "_FFFF.SAFE")
        safe.mkdir(parents=True)
        progress(50, 100, 0, 0)
        got.append(p.name)
        return safe

    monkeypatch.setattr(cdse, "download", fake_download)
    rows = json.loads(call(base + "/api/search", {"ring": [[1.44, 43.6]], "radius_km": 10})[1])["products"]
    code, job = call(base + "/api/download", {"indexes": [2, 5, 2]})
    assert code == 200
    j = wait(base, json.loads(job))
    assert j["state"] == "done" and got == [rows[2]["name"], rows[5]["name"]]           # once each, in order
    assert [d["index"] for d in j["result"]["downloaded"]] == [2, 5]
    st = json.loads(call(base + "/api/state")[1])["last_search"]["products"]
    assert [p["downloaded"] for p in st[:6]] == [False, False, True, False, False, True]
    assert st[2]["safe"].endswith("_FFFF.SAFE")
    assert app.ws.find_product("2").name.endswith("_FFFF.SAFE")                       # what Focus uses
    # downloading them again does nothing
    j = wait(base, json.loads(call(base + "/api/download", {"indexes": [2, 5]})[1]))
    assert j["state"] == "done" and len(got) == 2
    # focusing one that is not downloaded says why, at once
    code, r = call(base + "/api/focus", {"indexes": [2, 3]})
    assert code == 404 and b"#3 is not downloaded yet" in r


def test_workspace_safe_for(tmp_path):
    ws = Workspace.default(tmp_path)
    name = "S1A_IW_RAW__0SDV_20250101T171504_20250101T171529_057187_070A2B_1234.SAFE"
    assert ws.safe_for(name) is None
    (ws.data / "S1A_IW_RAW__0SDV_20250101T171504_20250101T171529_057187_070A2B_9F3C.SAFE").mkdir(parents=True)
    assert ws.safe_for(name).name.endswith("_9F3C.SAFE")
    (ws.data / name).mkdir()
    assert ws.safe_for(name).name == name                                             # exact match first


def test_a_figure_drawn_again_gets_a_new_address(server, tmp_path):
    """Same file name after a second focusing: with the same address, the page kept the old picture."""
    base, _ = server
    fig = tmp_path / "outputs" / "P" / "figures" / "focus_7_slc_hh.png"
    fig.parent.mkdir(parents=True)
    seen = []
    for k, content in enumerate((b"first area", b"second area")):
        fig.write_bytes(content)
        os.utime(fig, (1000 + k, 1000 + k))
        r = json.loads(call(base + "/api/figures?product=P")[1])
        (url,) = r["figures"]
        assert call(base + url) == (200, content)
        assert r["captions"][url] == "The focused image, amplitude and phase"
        seen.append(url)
    assert seen[0] != seen[1]
    assert json.loads(call(base + "/api/figures?product=P")[1])["figures"] == [seen[1]]      # unchanged file: same address


def test_ships_of_a_focused_image(server, tmp_path, monkeypatch):
    """The button needs a focused image, then gives the ships with their pictures."""
    import time
    from sarfocus import mapping
    from sarfocus.features.ships_demo import simulate_coast
    from sarfocus.mapping_demo import ISCHIA, island_terrain
    base, _ = server
    name = "S1C_S1_RAW__0SDH_TEST"
    (tmp_path / "data" / f"{name}.SAFE").mkdir(parents=True)
    code, r = call(base + "/api/ships", {"product": name})
    assert code == 404 and b"focus" in r
    slc, terrain, _ = simulate_coast(island_terrain(ISCHIA))
    slc.save(tmp_path / "outputs" / name / "slc_hh.npz")
    monkeypatch.setattr(mapping, "map_bounds", lambda radar, t=None: ISCHIA.bounds)
    monkeypatch.setattr(mapping, "terrain_for_map", lambda bounds, height=None: terrain)
    job = json.loads(call(base + "/api/ships", {"product": name})[1])
    for _ in range(120):
        j = json.loads(call(base + f"/api/jobs/{job['id']}")[1])
        if j["state"] != "running":
            break
        time.sleep(0.5)
    assert j["state"] == "done", j["log"][-5:]
    s = j["result"]["ships"]
    assert len(s["ships"]["features"]) >= 5 and s["chips"]["1"] and any("ships_8" in f for f in j["result"]["figures"])
    assert json.loads(call(base + f"/api/figures?product={name}.SAFE")[1])["ships"]["version"] == s["version"]


def test_a_page_opened_again_finds_its_images(server, tmp_path):
    """Closing the window must not cost a focusing: images in outputs/ are listed, even out of the last search."""
    base, app = server
    old, new = "S1C_S1_RAW__0SDH_20261219T171504_20261219T171529_005000_00AB12_9F3C", "S1X_DEMO_IW_RAW"
    for k, (name, f) in enumerate([(old, "slc_hh.npz"), (new, "slc_vv_iw1.npz"), ("S1X_DEMO_IFG_REF", "slc_hh.npz"), ("empty", "note.txt")]):
        (tmp_path / "outputs" / name).mkdir(parents=True)
        (tmp_path / "outputs" / name / f).write_bytes(b"")
        os.utime(tmp_path / "outputs" / name / f, (1000 + k, 1000 + k))
    (tmp_path / "data" / f"{old}.SAFE").mkdir(parents=True)
    a, b = json.loads(call(base + "/api/state")[1])["images"]             # newest first
    assert (a["product"], a["mode"], a["demo"], a["safe"]) == (new, "IW", True, None)
    assert (b["product"], b["mode"], b["platform"], b["date"], b["slcs"]) == (old, "SM", "S1C", "2026-12-19 17:15", ["slc_hh.npz"])
    assert b["safe"].endswith(f"{old}.SAFE")


def test_figures_when_the_folder_has_another_id_than_the_catalogue(server, tmp_path):
    base, _ = server
    stem = "S1A_IW_RAW__0SDV_20250101T171504_20250101T171529_057187_070A2B_"
    (tmp_path / "data" / f"{stem}9F3C.SAFE").mkdir(parents=True)
    fig = tmp_path / "outputs" / f"{stem}9F3C" / "figures" / "focus_1.png"
    fig.parent.mkdir(parents=True)
    fig.write_bytes(b"png")
    r = json.loads(call(base + f"/api/figures?product={stem}1234.SAFE")[1])
    assert len(r["figures"]) == 1 and "9F3C" in r["figures"][0]


def test_a_running_job_is_found_again(server):
    base, app = server
    go = threading.Event()
    job = app.start_job("focus", "a pair", lambda job: go.wait(10) and {}, "ifg")
    (j,) = json.loads(call(base + "/api/state")[1])["jobs"]
    assert (j["id"], j["kind"], j["screen"]) == (job.id, "focus", "ifg")
    go.set()
    assert wait(base, j)["state"] == "done"
    assert json.loads(call(base + "/api/state")[1])["jobs"] == []
