"""Network failures: retries, clear messages, and downloads that continue where they were cut.
The download is tested against a real local server that hangs up in the middle of the file."""

import io
import re
import socket
import threading
import urllib.error
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from sarfocus import net
from sarfocus.catalog import Product, cdse, fill_opacities
from test_app import call, server  # noqa: F401  (server is a fixture)
from test_catalog import fake_products

DNS = urllib.error.URLError(socket.gaierror(8, "nodename nor servname provided, or not known"))


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    waits = []
    monkeypatch.setattr(net.time, "sleep", waits.append)
    return waits


def failing(times, error, value="ok"):
    calls = []

    def fn():
        calls.append(1)
        if len(calls) <= times:
            raise error
        return value
    fn.calls = calls
    return fn


def test_temporary_failures_are_tried_again(monkeypatch):
    waits = []
    monkeypatch.setattr(net.time, "sleep", waits.append)
    said = []
    assert net.with_retries(failing(2, DNS), "host.eu", waits=(1, 3), on_wait=said.append) == "ok"
    assert waits == [1, 3] and "retry 1/2 in 1 s" in said[0]


def test_the_message_says_what_to_do():
    with pytest.raises(net.NetworkError, match="could not find host.eu .*check the Wi-Fi"):
        net.with_retries(failing(9, DNS), "host.eu")
    with pytest.raises(net.NetworkError, match="did not answer in time"):
        net.with_retries(failing(9, TimeoutError("timed out")), "host.eu")


@pytest.mark.parametrize("error", [urllib.error.HTTPError("u", 401, "Unauthorized", {}, None),
                                   OSError(28, "No space left on device"), ValueError("bad json")])
def test_other_failures_are_not_tried_again(error):
    fn = failing(9, error)
    with pytest.raises(type(error)) as e:
        net.with_retries(fn, "host.eu")
    assert e.value is error and len(fn.calls) == 1


# ----------------------------------------------------------------------------- a download that is cut
def a_zip(name="S1A_TEST.SAFE"):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"{name}/manifest.safe", "<xml/>")
        z.writestr(f"{name}/echoes.dat", bytes(range(256)) * 20_000)        # 5 MB
    return buf.getvalue()


@pytest.fixture
def flaky(monkeypatch):
    """A server that hangs up after `cuts[k]` bytes at request k (None: sends everything)."""
    class Flaky:
        data, cuts, ranges, accept_ranges = a_zip(), [], [], True
    f = Flaky()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):  # noqa: N802
            asked = self.headers.get("Range")
            f.ranges.append(asked)
            first = int(re.match(r"bytes=(\d+)-", asked)[1]) if asked and f.accept_ranges else 0
            body = f.data[first:]
            self.send_response(206 if first else 200)
            if first:
                self.send_header("Content-Range", f"bytes {first}-{len(f.data) - 1}/{len(f.data)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            cut = f.cuts.pop(0) if f.cuts else None
            self.wfile.write(body[:cut])
            self.close_connection = True

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setattr(cdse, "DOWNLOAD", f"http://127.0.0.1:{httpd.server_port}/{{id}}")
    f.ranges, f.cuts = [], []
    yield f
    httpd.shutdown()
    httpd.server_close()


PRODUCT = Product(id="abc", name="S1A_TEST.SAFE", start="2025-01-01T00:00:00Z", end="")


def test_download_continues_where_it_was_cut(flaky, tmp_path):
    flaky.cuts = [2_000_000, 1_500_000]
    said = []
    safe = cdse.download(PRODUCT, tmp_path, token="T", progress=lambda *a: None, on_wait=said.append)
    assert (safe / "echoes.dat").read_bytes() == bytes(range(256)) * 20_000
    assert flaky.ranges == [None, "bytes=2000000-", "bytes=3500000-"] and len(said) == 2


def test_download_restarts_if_the_server_ignores_the_range(flaky, tmp_path):
    flaky.cuts, flaky.accept_ranges = [2_000_000], False
    safe = cdse.download(PRODUCT, tmp_path, token="T", progress=lambda *a: None)
    assert (safe / "echoes.dat").stat().st_size == 256 * 20_000


def test_download_gives_up_but_keeps_what_it_has(flaky, tmp_path):
    flaky.data = a_zip() + bytes(20_000_000)
    flaky.cuts = [15_000_000] + [0] * 20
    with pytest.raises(net.NetworkError, match="0.01 GB already received are kept"):
        cdse.download(PRODUCT, tmp_path, token="T", progress=lambda *a: None)
    assert len(flaky.ranges) == 1 + len(net.PATIENT)
    assert (tmp_path / "S1A_TEST.zip.part").stat().st_size == 15_000_000
    assert not (tmp_path / "S1A_TEST.zip").exists()                    # never taken for a complete file


def test_a_server_that_always_cuts_at_the_same_place_does_not_loop_forever(flaky, tmp_path):
    flaky.accept_ranges, flaky.cuts = False, [2_000_000] * 50
    with pytest.raises(net.NetworkError):
        cdse.download(PRODUCT, tmp_path, token="T", progress=lambda *a: None)
    assert len(flaky.ranges) == 1 + len(net.PATIENT)


def test_a_damaged_zip_is_deleted(flaky, tmp_path):
    bad = bytearray(flaky.data)
    bad[1_000_000] ^= 0xFF
    flaky.data = bytes(bad)
    with pytest.raises(RuntimeError, match="damaged"):
        cdse.download(PRODUCT, tmp_path, token="T", progress=lambda *a: None)
    assert list(tmp_path.iterdir()) == []                              # the next try starts clean


def test_a_new_token_is_asked_when_the_old_one_expired(monkeypatch):
    given = iter(["first", "second"])
    monkeypatch.setattr(cdse, "access_token", lambda *a, **k: next(given))
    source = cdse.TokenSource("u", "p")
    assert source() == source() == "first"
    source.time -= source.LIFETIME + 1
    assert source.usable and source() == "second"
    with_code = cdse.TokenSource("u", "p", "123456")
    with_code.token, with_code.time = "old", 0.0
    assert not with_code.usable                                        # a 2FA code works only once


# ----------------------------------------------------------------------------- in the app
def test_app_shows_the_clear_message(server, monkeypatch):  # noqa: F811
    base, app = server
    call(base + "/api/search", {"ring": [[1.44, 43.6]], "radius_km": 10})
    monkeypatch.setenv("CDSE_USER", "u")
    monkeypatch.setenv("CDSE_PASS", "p")

    def no_dns(req, timeout=0):
        raise DNS
    monkeypatch.setattr(cdse.urllib.request, "urlopen", no_dns)
    r = app.api_download({"index": 0})
    for _ in range(200):
        if app.jobs[r["id"]].state != "running":
            break
        threading.Event().wait(0.02)
    job = app.jobs[r["id"]]
    assert job.state == "error" and job.message.startswith("Your computer could not find identity.dataspace")
    assert any("retry 5/5" in line for line in job.lines) and not any("Traceback" in line for line in job.lines)


# ----------------------------------------------------------------------------- the map
def test_many_footprints_do_not_hide_the_map():
    products = [Product.from_odata(v) for v in fake_products(200)]
    fills = fill_opacities(products)
    seen_through = 1.0
    for f in fills:
        seen_through *= 1 - f
    assert seen_through > 0.85                                         # it was 0.97^200 = 0.2 %
    assert sum(f > 0 for f in fills) == 2                              # one footprint per track
    assert fill_opacities([]) == []
