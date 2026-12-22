"""`sarfocus app`: a small local web app around the same functions as the command line.

    draw the area on a map  ->  choose the dates and filters  ->  Search
    -> footprints on the map + timeline + table  ->  pick one  ->  Download  ->  Focus
    -> the figures of every step, in the page

Only the Python standard library: a threaded HTTP server bound to 127.0.0.1 (your
computer only), a JSON API, and one HTML page (static/index.html, Leaflet from a CDN).
Long jobs (download, focus) run in a background thread; the page polls their progress.

    GET  /                      the page
    GET  /api/state             workspace, downloaded products, last search, credentials known?
    GET  /api/geocode?q=...     place name -> AOI (OpenStreetMap)
    POST /api/search            {ring, start, end, mode, level, orbit, relorbit, platform, pol, min_coverage}
    POST /api/login             {user, password, totp}: a CDSE token, kept in memory only
    POST /api/download          {index}            -> {job}
    POST /api/focus             {index | product, pols, count, swaths, bursts, plots} -> {job}
    POST /api/demo              {mode}             -> {job}: synthetic product, no download
    GET  /api/modes             what SM, IW, EW, WV are, for the explanations in the page
    GET  /api/jobs/<id>         {state, progress, message, log, result}
    GET  /files/<path>          files under outputs/ (figures)
"""

from __future__ import annotations

import json
import logging
import mimetypes
import threading
import time
import traceback
import urllib.parse
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..catalog import AOI, cdse, load_results, parse_aoi, save_results
from ..modes import MODES, describe_modes
from ..workspace import Workspace

log = logging.getLogger("sarfocus")
STATIC = Path(__file__).with_name("static")


# ============================================================================ background jobs
class Job:
    def __init__(self, kind: str, label: str):
        self.id = uuid.uuid4().hex[:10]
        self.kind, self.label = kind, label
        self.state = "running"          # running / done / error
        self.progress = None            # 0..1 or None (unknown)
        self.message = "starting"
        self.lines: list[str] = []
        self.result: dict = {}
        self.t0 = time.time()

    def to_dict(self):
        return {"id": self.id, "kind": self.kind, "label": self.label, "state": self.state,
                "progress": self.progress, "message": self.message, "log": self.lines[-400:],
                "result": self.result, "elapsed": round(time.time() - self.t0, 1)}


class _JobLog(logging.Handler):
    """Copies the 'sarfocus' log lines of the thread running a job into that job."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.by_thread: dict[int, Job] = {}

    def emit(self, record):
        job = self.by_thread.get(record.thread)
        if job is not None:
            for line in record.getMessage().splitlines():
                job.lines.append(line)
            job.message = job.lines[-1] if job.lines else job.message


class App:
    def __init__(self, ws: Workspace):
        self.ws = ws
        self.jobs: dict[str, Job] = {}
        self.token: tuple[str, float] | None = None          # (token, time obtained)
        self.lock = threading.Lock()
        self.joblog = _JobLog()
        lg = logging.getLogger("sarfocus")
        lg.addHandler(self.joblog)
        if lg.getEffectiveLevel() > logging.INFO:      # the page shows the step-by-step log
            lg.setLevel(logging.INFO)

    # ------------------------------------------------------------------ helpers
    def results(self):
        if not self.ws.search_file.exists():
            return [], None, {}
        return load_results(self.ws.search_file)

    def product_rows(self, products):
        have = {p.name for p in self.ws.products()}
        rows = []
        for i, p in enumerate(products):
            safe = p.name.removesuffix(".SAFE") + ".SAFE"
            d = p.to_dict()
            d.update(index=i, date=f"{p.start_dt:%Y-%m-%d %H:%M}", platform=p.platform, beam=p.beam,
                     mode=p.mode, product_type=p.product_type, polarisation=p.polarisation, focusable=p.focusable,
                     downloaded=safe in have, slcs=self.slcs_of(safe))
            rows.append(d)
        return rows

    def slcs_of(self, safe_name: str):
        d = self.ws.outputs / safe_name.removesuffix(".SAFE")
        return sorted(f.name for f in d.glob("slc_*.npz")) if d.exists() else []

    def get_token(self):
        if self.token and time.time() - self.token[1] < 8 * 60:      # CDSE tokens last ~10 min
            return self.token[0]
        tok = cdse.access_token(*cdse.credentials(interactive=False))
        self.token = (tok, time.time())
        return tok

    def credentials_known(self) -> bool:
        if self.token:
            return True
        try:
            cdse.credentials(interactive=False)
            return True
        except RuntimeError:
            return False

    def start_job(self, kind, label, fn) -> Job:
        with self.lock:
            busy = [j for j in self.jobs.values() if j.state == "running" and j.kind == kind]
            if busy:
                raise RuntimeError(f"a {kind} is already running: {busy[0].label}")
            job = Job(kind, label)
            self.jobs[job.id] = job

        def run():
            self.joblog.by_thread[threading.get_ident()] = job
            try:
                job.result = fn(job) or {}
                job.state, job.progress = "done", 1.0
                job.message = "done"
            except Exception as e:  # noqa: BLE001  (shown in the page)
                job.state, job.message = "error", f"{type(e).__name__}: {e}"
                job.lines += traceback.format_exc().splitlines()[-8:]
            finally:
                self.joblog.by_thread.pop(threading.get_ident(), None)

        threading.Thread(target=run, daemon=True, name=f"{kind}-{job.id}").start()
        return job

    # ------------------------------------------------------------------ API
    def api_state(self, _q):
        products, aoi, query = self.results()
        return {"workspace": str(self.ws.root), "data": str(self.ws.data),
                "downloaded": [{"name": p.name, "slcs": self.slcs_of(p.name)} for p in self.ws.products()],
                "credentials": self.credentials_known(),
                "last_search": {"aoi": aoi.to_geojson() if aoi else None, "aoi_name": aoi.name if aoi else None,
                                "query": query, "products": self.product_rows(products)},
                "jobs": [j.to_dict() for j in self.jobs.values() if j.state == "running"]}

    def api_geocode(self, q):
        aoi = AOI.from_place(q["q"])
        return {"name": aoi.name, "aoi": aoi.to_geojson(), "ring": aoi.ring}

    def api_search(self, b):
        if b.get("where"):
            aoi = parse_aoi(b["where"])
        elif b.get("ring"):
            ring = [tuple(map(float, p)) for p in b["ring"]]
            aoi = AOI(ring if len(ring) == 1 or ring[0] == ring[-1] else ring + [ring[0]], b.get("name") or "drawn area")
            if b.get("radius_km") and aoi.is_point:
                lon, lat = aoi.ring[0]
                aoi = AOI.from_point(lat, lon, float(b["radius_km"]), b.get("name"))
        else:
            raise ValueError("draw an area on the map (or type a place) first")
        platforms = [p.strip() for p in (b.get("platform") or "").split(",") if p.strip()] or None
        products = cdse.search(aoi, start=b.get("start") or "-1y", end=b.get("end") or "today",
                               level=b.get("level") or "raw", mode=b.get("mode") or "sm",
                               orbit_direction=b.get("orbit") or None,
                               relative_orbit=int(b["relorbit"]) if b.get("relorbit") else None,
                               platforms=platforms, polarisation=b.get("pol") or None,
                               min_coverage=float(b.get("min_coverage") or 0) / 100, limit=int(b.get("limit") or 500))
        query = {k: b.get(k) for k in ("start", "end", "mode", "level", "orbit", "relorbit", "platform", "pol",
                                       "min_coverage")}
        query["where"] = aoi.name
        save_results(self.ws.search_file, products, aoi, query)
        log.info(f"app search: {aoi.name}, {len(products)} products")
        return {"aoi": aoi.to_geojson(), "aoi_name": aoi.name, "aoi_km2": round(aoi.area_km2()),
                "products": self.product_rows(products)}

    def api_login(self, b):
        tok = cdse.access_token(b["user"].strip(), b["password"], b.get("totp") or None)
        self.token = (tok, time.time())
        return {"ok": True}

    def api_download(self, b):
        products, *_ = self.results()
        p = products[int(b["index"])]
        need = p.size_mb / 1e3 * 2
        free = cdse.disk_free_gb(self.ws.data)
        if need > free:
            raise RuntimeError(f"not enough disk space: {need:.1f} GB needed, {free:.0f} GB free")
        token = None if (self.ws.data / (p.name.removesuffix(".SAFE") + ".SAFE")).exists() else self.get_token()

        def run(job):
            def progress(done, total, t0):
                if done < 0:
                    job.progress, job.message = None, "unzipping..."
                    return
                rate = done / max(time.time() - t0, 1e-3) / 1e6
                job.progress = done / total if total else None
                job.message = f"{done / 1e9:.2f} / {total / 1e9:.2f} GB, {rate:.1f} MB/s"
            path = cdse.download(p, self.ws.data, token=token, progress=progress)
            log.info(f"downloaded {path}")
            return {"safe": str(path), "name": path.name}

        return self.start_job("download", p.name, run).to_dict()

    def api_focus(self, b):
        from ..pipeline import focus_product, plot_slc_file
        if b.get("product"):
            safe = self.ws.find_product(b["product"])
        else:
            safe = self.ws.find_product(str(int(b["index"])))
        def names(key):
            return [s for s in (b.get(key) or "").replace(" ", "").split(",") if s] or None
        options = dict(pols=names("pols"), swaths=names("swaths"), count=int(b.get("count") or 8192),
                       bursts=int(b["bursts"]) if b.get("bursts") not in (None, "") else 3,
                       plots=bool(b.get("plots", True)))
        out = self.ws.output_dir(safe)

        def run(job):
            slcs = focus_product(safe, out_dir=out, **options)
            figs = out / "figures"
            for old in figs.glob("slc_*_quicklook.png"):
                old.unlink()
            for key in list(slcs)[:6]:                      # a few quick looks are enough
                plot_slc_file(slcs[key], figs / f"slc_{key}_quicklook.png")
            return self.focus_result(safe.name)

        return self.start_job("focus", safe.name, run).to_dict()

    def focus_result(self, safe_name):
        figures = self.figures(safe_name)
        return {"product": safe_name, "figures": figures, "captions": self.captions(figures),
                "slcs": self.slcs_of(safe_name)}

    def api_demo(self, b):
        from ..pipeline import run_demo
        mode = str(b.get("mode") or "sm").upper()
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode}")

        def run(job):
            return self.focus_result(run_demo(self.ws, mode).name)

        # same kind as a real focusing: one at a time, both use all the processor cores
        return self.start_job("focus", f"{mode} demo", run).to_dict()

    def api_modes(self, _q):
        return {"modes": describe_modes()}

    @staticmethod
    def captions(figures):
        from ..pipeline import caption
        return {f: caption(f.rsplit("/", 1)[1]) for f in figures}

    def figures(self, safe_name):
        d = self.ws.outputs / safe_name.removesuffix(".SAFE") / "figures"
        return [f"/files/{f.relative_to(self.ws.outputs).as_posix()}" for f in sorted(d.glob("*.png"))] \
            if d.exists() else []

    def api_figures(self, q):
        figures = self.figures(q["product"])
        return {"figures": figures, "captions": self.captions(figures)}

    def api_job(self, job_id):
        job = self.jobs.get(job_id)
        if job is None:
            raise LookupError(f"no job {job_id}")
        return job.to_dict()


# ============================================================================ HTTP
def make_handler(app: App, port: int):
    allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
    get_routes = {"/api/state": app.api_state, "/api/geocode": app.api_geocode, "/api/figures": app.api_figures,
                  "/api/modes": app.api_modes}
    post_routes = {"/api/search": app.api_search, "/api/login": app.api_login,
                   "/api/download": app.api_download, "/api/focus": app.api_focus,
                   "/api/demo": app.api_demo}

    class Handler(BaseHTTPRequestHandler):
        server_version = "sarfocus"

        def log_message(self, fmt, *args):          # keep the terminal quiet
            log.debug("http: " + fmt % args)

        def _send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, default=str).encode())

        def _error(self, e: Exception):
            code = 404 if isinstance(e, (LookupError, FileNotFoundError)) else 400
            if isinstance(e, OSError) and not isinstance(e, FileNotFoundError):
                msg = f"{e} (no internet access? a proxy?)"
            else:
                msg = str(e)
            self._json({"error": msg}, code)

        def do_GET(self):  # noqa: N802
            url = urllib.parse.urlsplit(self.path)
            q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
            try:
                if url.path in ("/", "/index.html"):
                    return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
                if url.path in get_routes:
                    return self._json(get_routes[url.path](q))
                if url.path.startswith("/api/jobs/"):
                    return self._json(app.api_job(url.path.rsplit("/", 1)[1]))
                if url.path.startswith("/files/"):
                    rel = urllib.parse.unquote(url.path[len("/files/"):])
                    f = (app.ws.outputs / rel).resolve()
                    if app.ws.outputs.resolve() not in f.parents or not f.is_file():
                        return self._json({"error": "not found"}, 404)
                    return self._send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")
                self._json({"error": "not found"}, 404)
            except Exception as e:  # noqa: BLE001
                self._error(e)

        def do_POST(self):  # noqa: N802
            # only this page may start downloads / jobs (no cross-site requests)
            origin = self.headers.get("Origin")
            if origin and origin not in allowed_origins:
                return self._json({"error": "forbidden origin"}, HTTPStatus.FORBIDDEN)
            if "application/json" not in (self.headers.get("Content-Type") or ""):
                return self._json({"error": "JSON expected"}, 415)
            route = post_routes.get(urllib.parse.urlsplit(self.path).path)
            if route is None:
                return self._json({"error": "not found"}, 404)
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                self._json(route(body))
            except Exception as e:  # noqa: BLE001
                self._error(e)

    return Handler


def serve(ws: Workspace, port: int = 8765, open_browser: bool = True):
    app = App(ws)
    for p in range(port, port + 20):
        try:
            httpd = ThreadingHTTPServer(("127.0.0.1", p), make_handler(app, p))
            break
        except OSError:
            continue
    else:
        raise RuntimeError(f"no free port in {port}..{port + 19}")
    url = f"http://127.0.0.1:{httpd.server_port}/"
    log.info(f"sarfocus app running at {url}  (workspace {ws.root})\nCtrl+C to stop.")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return httpd
