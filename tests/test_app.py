"""`sarfocus app`: the local web server, with the Copernicus catalogue faked."""

import json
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
