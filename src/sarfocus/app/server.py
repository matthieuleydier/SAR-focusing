"""`sarfocus app`: a small local web app around the same functions as the command line.

    draw the area on a map  ->  choose the dates and filters  ->  Search
    -> footprints on the map + timeline + table  ->  pick one  ->  Download  ->  Focus
    -> the figures of every step, in the page

Only the Python standard library: a threaded HTTP server bound to 127.0.0.1 (your
computer only), a JSON API, and one HTML page (static/index.html, Leaflet from a CDN).
Long jobs (download, focus) run in a background thread; the page polls their progress.

    GET  /                      the page
    GET  /api/state             workspace, downloaded products, last search, credentials known?, images already focused,
                                jobs still running: what a page opened again needs to find its work back
    GET  /api/figures?product=  figures, map and ships of an image already focused
    GET  /api/geocode?q=...     place name -> up to 5 matching areas (OpenStreetMap)
    POST /api/search            {ring, start, end, mode, level, orbit, relorbit, platform, pol, min_coverage}
    POST /api/login             {user, password, totp}: CDSE account, kept in memory only
    POST /api/reset             forget the last search
    POST /api/download          {index} or {indexes: [...]}  -> {job}  (one after the other)
    POST /api/focus             {index | indexes | product, pols, count, swaths, bursts, plots,
                                 ring, radius_km, name, buffer, height} -> {job}; ring: focus this area only
    POST /api/map               {index | product}  -> {job}: put an image already focused on the map
    POST /api/ships             {index | product, pol}  -> {job}: find the ships of an image already focused
    GET  /api/pairs             focused images that can interfere (Bn, Bt), and the interferograms already made
    POST /api/ifg               {a, b, pol, height} -> {job}: interferogram of two focused products
    POST /api/ifg_demo          {bn, days, mode, dn} -> {job}: two simulated passes, no download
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

from ..catalog import AOI, cdse, fill_opacities, load_results, parse_aoi, save_results
from ..modes import MODES, describe_modes
from ..net import QUICK, NetworkError
from ..workspace import Workspace

log = logging.getLogger("sarfocus")
STATIC = Path(__file__).with_name("static")


# ============================================================================ background jobs
class Job:
    def __init__(self, kind: str, label: str, screen: str = "map"):
        self.id = uuid.uuid4().hex[:10]
        self.kind, self.label = kind, label
        self.screen = screen            # where the page shows it: "map" or "ifg"
        self.state = "running"          # running / done / error
        self.progress = None            # 0..1 or None (unknown)
        self.message = "starting"
        self.lines: list[str] = []
        self.result: dict = {}
        self.t0 = time.time()

    def to_dict(self):
        return {"id": self.id, "kind": self.kind, "label": self.label, "screen": self.screen, "state": self.state,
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
        self.account: cdse.TokenSource | None = None         # in memory only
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
        rows, fill = [], fill_opacities(products)
        for i, p in enumerate(products):
            safe = self.ws.safe_for(p.name)
            d = p.to_dict()
            d.update(index=i, date=f"{p.start_dt:%Y-%m-%d %H:%M}", platform=p.platform, beam=p.beam,
                     mode=p.mode, product_type=p.product_type, polarisation=p.polarisation, focusable=p.focusable, fill=fill[i],
                     downloaded=safe is not None, safe=str(safe) if safe else None,
                     slcs=self.slcs_of(safe.name) if safe else [])
            rows.append(d)
        return rows

    def slcs_of(self, safe_name: str):
        d = self.ws.outputs / safe_name.removesuffix(".SAFE")
        return sorted(f.name for f in d.glob("slc_*.npz")) if d.exists() else []

    def images(self) -> list[dict]:
        """What is already focused in outputs/, the newest first, even if it is not in the last search.
        Everything comes from the names and dates of the files: no image is opened."""
        rows = []
        for d in self.ws.outputs.glob("*/") if self.ws.outputs.exists() else []:
            made = [*d.glob("slc_*.npz"), *d.glob("map/map.json"), *d.glob("ships/ships.json")]
            if not made or d.name.startswith("S1X_DEMO_IFG"):       # the two passes of a simulated interferogram: nothing to look at
                continue
            parts, demo = d.name.split("_"), d.name.startswith("S1X_DEMO")
            day = next((q for q in parts if len(q) == 15 and q[8] == "T" and q[:8].isdigit()), None)
            beam = next((m for m in ("IW", "EW", "WV") if m in parts), "SM")
            rows.append({"product": d.name, "demo": demo, "mode": beam, "platform": parts[0],
                         "date": f"{day[:4]}-{day[4:6]}-{day[6:8]} {day[9:11]}:{day[11:13]}" if day else None,
                         "slcs": sorted(f.name for f in d.glob("slc_*.npz")),
                         "safe": str(self.ws.data / f"{d.name}.SAFE") if (self.ws.data / f"{d.name}.SAFE").is_dir() else None,
                         "made": max(f.stat().st_mtime for f in made)})
        return sorted(rows, key=lambda r: -r["made"])

    def folder_name(self, name: str) -> str:
        """The name used in outputs/: the last field of the downloaded folder can differ from the catalogue's."""
        stem = name.removesuffix(".SAFE")
        safe = None if (self.ws.outputs / stem).is_dir() else self.ws.safe_for(name)
        return safe.name if safe else name

    def get_account(self) -> cdse.TokenSource:
        """The account typed in the page, else the one of the environment or ~/.netrc."""
        if self.account is None or not self.account.usable:
            self.account = cdse.TokenSource(*cdse.credentials(interactive=False))
        return self.account

    def credentials_known(self) -> bool:
        try:
            self.get_account()
            return True
        except RuntimeError:
            return False

    def start_job(self, kind, label, fn, screen="map") -> Job:
        with self.lock:
            busy = [j for j in self.jobs.values() if j.state == "running" and j.kind == kind]
            if busy:
                raise RuntimeError(f"a {kind} is already running: {busy[0].label}")
            job = Job(kind, label, screen)
            self.jobs[job.id] = job

        def run():
            self.joblog.by_thread[threading.get_ident()] = job
            try:
                job.result = fn(job) or {}
                job.state, job.progress = "done", 1.0
                job.message = "done"
            except NetworkError as e:                  # its message already says what to do
                job.lines.append(str(e))
                job.state, job.message = "error", str(e)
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
                "downloaded": [{"name": p.name, "slcs": self.slcs_of(p.name)} for p in self.ws.raw_products()],
                "credentials": self.credentials_known(),
                "last_search": {"aoi": aoi.to_geojson() if aoi else None, "aoi_name": aoi.name if aoi else None,
                                "query": query, "products": self.product_rows(products)},
                "images": self.images(),
                "jobs": [j.to_dict() for j in self.jobs.values() if j.state == "running"]}

    def api_geocode(self, q):
        from ..catalog.aoi import geocode
        hits = geocode(q["q"], limit=5)
        return {"results": [{"name": a.name, "ring": a.ring, "km2": round(a.area_km2())} for a in hits],
                # the best match, as before
                "name": hits[0].name, "aoi": hits[0].to_geojson(), "ring": hits[0].ring}

    def api_reset(self, _b):
        """Forget the last search (the downloaded products and outputs stay)."""
        if self.ws.search_file.exists():
            self.ws.search_file.unlink()
        return {"ok": True}

    @staticmethod
    def area_of(b) -> AOI | None:
        """The area sent by the page: a polygon, or a point with a radius."""
        if not b.get("ring"):
            return None
        ring = [tuple(map(float, p)) for p in b["ring"]]
        aoi = AOI(ring if len(ring) == 1 or ring[0] == ring[-1] else ring + [ring[0]], b.get("name") or "drawn area")
        if b.get("radius_km") and aoi.is_point:
            lon, lat = aoi.ring[0]
            aoi = AOI.from_point(lat, lon, float(b["radius_km"]), b.get("name"))
        return aoi

    def api_search(self, b):
        aoi = parse_aoi(b["where"]) if b.get("where") else self.area_of(b)
        if aoi is None:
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
        account = cdse.TokenSource(b["user"].strip(), b["password"], b.get("totp") or None)
        account(waits=QUICK)                       # log in now: a wrong password is said at once
        self.account = account
        return {"ok": True}

    def _indexes(self, b, products):
        idx = b.get("indexes")
        idx = [int(i) for i in (idx if idx is not None else [b["index"]])]
        if not idx:
            raise ValueError("select at least one product")
        bad = [i for i in idx if not 0 <= i < len(products)]
        if bad:
            raise LookupError(f"no product #{bad[0]} in the last search ({len(products)} products)")
        return list(dict.fromkeys(idx))

    def api_download(self, b):
        """Download one or several products of the last search, one after the other, in one job."""
        products, *_ = self.results()
        todo = [(i, products[i]) for i in self._indexes(b, products) if self.ws.safe_for(products[i].name) is None]
        need = sum(p.size_mb for _, p in todo) / 1e3 * 2
        free = cdse.disk_free_gb(self.ws.data)
        if need > free:
            raise RuntimeError(f"not enough disk space: {need:.1f} GB needed (zip + unzipped), {free:.0f} GB free")
        account = self.get_account() if todo else None         # no account: said at once
        n = len(todo)

        def run(job):
            done_list = []
            for k, (i, p) in enumerate(todo):
                head = f"[{k + 1}/{n}] #{i} " if n > 1 else ""

                def waiting(message, head=head):
                    job.message = head + message

                def progress(done, total, t0, start, k=k, head=head):
                    if done < 0:
                        job.progress, job.message = (k + 0.99) / n, f"{head}unzipping..."
                        return
                    rate = (done - start) / max(time.time() - t0, 1e-3) / 1e6
                    frac = done / total if total else 0
                    job.progress = (k + frac) / n if total else None
                    job.message = f"{head}{done / 1e9:.2f} / {total / 1e9:.2f} GB, {rate:.1f} MB/s"
                log.info(f"{head}downloading {p.name}")
                path = cdse.download(p, self.ws.data, progress=progress, on_wait=waiting,
                                     token=lambda waiting=waiting: account(on_wait=waiting))
                log.info(f"{head}-> {path}")
                done_list.append({"index": i, "safe": str(path), "name": path.name})
            return {"downloaded": done_list}

        label = todo[0][1].name if n == 1 else f"{n} products"
        if not todo:
            label = "already downloaded"
        return self.start_job("download", label, run).to_dict()

    def api_focus(self, b):
        """Focus one or several downloaded products, one after the other, in one job."""
        from ..catalog.terrain import terrain_for
        from ..pipeline import focus_product, map_product, plot_slc_file
        if b.get("product"):
            safes = [self.ws.find_product(b["product"])]
        else:
            products, *_ = self.results()
            safes = []
            for i in self._indexes(b, products):
                safe = self.ws.safe_for(products[i].name)
                if safe is None:
                    raise FileNotFoundError(f"#{i} is not downloaded yet ({products[i].name}): download it first")
                if not products[i].focusable:
                    raise ValueError(f"#{i} is a {products[i].product_type} product: only Level-0 RAW can be focused")
                safes.append(safe)

        def names(key):
            return [s for s in (b.get(key) or "").replace(" ", "").split(",") if s] or None
        options = dict(pols=names("pols"), swaths=names("swaths"), count=int(b.get("count") or 8192),
                       bursts=int(b["bursts"]) if b.get("bursts") not in (None, "") else 3,
                       plots=bool(b.get("plots", True)))
        aoi = self.area_of(b)
        height = float(b["height"]) if b.get("height") not in (None, "") else None
        if aoi is not None:
            options.update(aoi=aoi, buffer=float(b["buffer"]) / 100 if b.get("buffer") not in (None, "") else 0.05)
            if not 0 <= options["buffer"] <= 1:
                raise ValueError("the buffer must be between 0 and 100 %")
        n = len(safes)

        def run(job):
            results, skipped = [], []
            if aoi is not None:
                options["terrain"] = terrain_for(aoi, height)
            for k, safe in enumerate(safes):
                if n > 1:
                    log.info(f"===== [{k + 1}/{n}] {safe.name}")
                    job.progress = k / n
                out = self.ws.output_dir(safe)
                try:
                    slcs = focus_product(safe, out_dir=out, **options)
                except ValueError as e:                         # e.g. the area is not in this one
                    if n == 1:
                        raise
                    log.warning(f"skipped {safe.name}: {e}")
                    skipped.append(str(e))
                    continue
                figs = out / "figures"
                for old in figs.glob("slc_*_quicklook.png"):
                    old.unlink()
                for key in list(slcs)[:6]:                      # a few quick looks are enough
                    plot_slc_file(slcs[key], figs / f"slc_{key}_quicklook.png")
                job.message = "putting the image on the map"
                try:
                    map_product(slcs, out, safe=safe, height=height, plots=options["plots"])
                except (ValueError, OSError) as e:              # the focused image is there anyway
                    log.warning(f"not put on the map: {e}")
                results.append(self.focus_result(safe.name))
            if not results:
                raise ValueError("no product could be focused: " + "; ".join(skipped))
            last = dict(results[-1])
            last["all"] = results
            return last

        return self.start_job("focus", safes[0].name if n == 1 else f"{n} products", run).to_dict()

    def focus_result(self, safe_name):
        figures = self.figures(safe_name)
        return {"product": safe_name, "figures": figures, "captions": self.captions(figures),
                "viewers": self.viewers(safe_name), "slcs": self.slcs_of(safe_name), "map": self.map_of(safe_name),
                "ships": self.ships_of(safe_name)}

    def ships_of(self, safe_name) -> dict | None:
        """The ships found in this image, with their pictures."""
        f = self.ws.outputs / safe_name.removesuffix(".SAFE") / "ships" / "ships.json"
        if not f.is_file():
            return None
        return {**json.loads(f.read_text(encoding="utf-8")), "product": safe_name, "version": f.stat().st_mtime_ns}

    def map_of(self, safe_name) -> dict | None:
        """The layers of the image on the map (map.json), and where their tiles are."""
        d = self.ws.outputs / safe_name.removesuffix(".SAFE") / "map"
        if not (d / "map.json").is_file():
            return None
        info = json.loads((d / "map.json").read_text(encoding="utf-8"))
        # the version: after a new focusing, the browser must not show the old tiles
        from ..mapping_export import FORMAT
        old = info.get("format", 1) < FORMAT and any(d.parent.glob("slc_*.npz"))
        return {**info, "outdated": old, "folder": "/files/" + urllib.parse.quote(d.relative_to(self.ws.outputs).as_posix()),
                "version": int((d / "map.json").stat().st_mtime)}

    def _one_product(self, b):
        if b.get("product"):
            return self.ws.find_product(b["product"])
        products, *_ = self.results()
        return self.ws.safe_for(products[self._indexes(b, products)[0]].name)

    def api_ships(self, b):
        """Find the ships of an image already focused."""
        from ..pipeline import find_ships, images_for_ships
        safe = self._one_product(b)
        if safe is None:
            raise FileNotFoundError("this product is not downloaded yet")
        out = self.ws.output_dir(safe)
        images = images_for_ships(out, b.get("pol") or None)

        def run(job):
            job.message = "looking for ships in " + ", ".join(images).upper()
            find_ships(images, out, safe=safe)
            return self.focus_result(safe.name)
        return self.start_job("focus", f"ships of {safe.name}", run).to_dict()

    def api_map(self, b):
        """Put an image already focused on the map."""
        from ..pipeline import map_product
        safe = self._one_product(b)
        out = self.ws.output_dir(safe) if safe else None
        files = sorted(out.glob("slc_*.npz")) if out else []
        if not files:
            raise FileNotFoundError("this product is not focused yet")
        height = float(b["height"]) if b.get("height") not in (None, "") else None

        def run(job):
            map_product({p.stem.removeprefix("slc_"): p for p in files}, out, safe=safe, height=height)
            return self.focus_result(safe.name)
        return self.start_job("focus", f"{safe.name} on the map", run).to_dict()

    def api_demo(self, b):
        from ..pipeline import run_demo
        mode = str(b.get("mode") or "sm").upper()
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode}")

        def run(job):
            return self.focus_result(run_demo(self.ws, mode).name)

        # same kind as a real focusing: one at a time, both use all the processor cores
        return self.start_job("focus", f"{mode} demo", run).to_dict()

    # ------------------------------------------------------------------ interferograms
    def ifg_result(self, folder: Path) -> dict:
        """What the page needs to show one interferogram."""
        url = "/files/" + urllib.parse.quote(folder.relative_to(self.ws.outputs).as_posix())
        version = int((folder / "ifg.json").stat().st_mtime)
        figures = [f"{url}/figures/{f.name}?v={version}" for f in sorted((folder / "figures").glob("ifg_*.png"))]
        from ..pipeline import caption
        return {**json.loads((folder / "ifg.json").read_text(encoding="utf-8")), "name": folder.name, "viewer": f"{url}/index.html?v={version}",
                "fringes": f"{url}/fringes.png?v={version}", "figures": figures,
                "captions": {f: caption(f.rsplit("/", 1)[1]) for f in figures}}

    def api_pairs(self, _q):
        from ..features.pairs import find_pairs
        made = sorted(self.ws.outputs.glob("interferograms/*/ifg.json"), key=lambda f: -f.stat().st_mtime)
        return {"groups": find_pairs(self.ws), "made": [self.ifg_result(f.parent) for f in made]}

    def api_ifg(self, b):
        from ..features.pairs import focused_images
        from ..pipeline import interfere_products
        images = {im["product"]: im for im in focused_images(self.ws)}
        missing = [n for n in (b["a"], b["b"]) if n not in images]
        if missing:
            raise FileNotFoundError(f"{missing[0]} is not a focused image (SM, IW or EW): focus it first")
        a, c = images[b["a"]], images[b["b"]]
        pols = sorted(set(a["files"]) & set(c["files"]))
        pol = (b.get("pol") or (pols[0] if pols else "")).lower()
        if pol not in pols:
            raise ValueError(f"both images need the same polarisation and sub-swath; in common: {', '.join(pols) or 'none'}")
        height = float(b["height"]) if b.get("height") not in (None, "") else None
        out = self.ws.pair_dir(a["product"], c["product"], pol)

        def run(job):
            interfere_products(a["files"][pol], c["files"][pol], out, height=height)
            return self.ifg_result(out)
        # same kind as a focusing: one at a time, both use all the processor cores
        return self.start_job("focus", f"interferogram {a['date']} / {c['date']}", run, "ifg").to_dict()

    def api_ifg_demo(self, b):
        from ..pipeline import run_ifg_demo
        bn, days = float(b.get("bn") or 0), float(b.get("days") or 0)
        if abs(bn) > 5000 or not 0 < days <= 3650:
            raise ValueError("choose a Bn under 5000 m, and between 1 and 3650 days")
        mode = str(b.get("mode") or "sm").lower()
        if mode not in ("sm", "iw"):
            raise ValueError("a simulated pair is sm or iw")
        dn = float(b["dn"]) if b.get("dn") not in (None, "") else None
        if dn is not None and not abs(dn) <= 80:
            raise ValueError("choose a change of refractivity between -80 and 80")
        return self.start_job("focus", "simulated interferogram", lambda job: self.ifg_result(run_ifg_demo(self.ws, bn, days, mode=mode, dn=dn)), "ifg").to_dict()

    def api_modes(self, _q):
        return {"modes": describe_modes()}

    @staticmethod
    def captions(figures):
        from ..pipeline import caption
        return {f: caption(f.rsplit("/", 1)[1].split("?")[0]) for f in figures}

    def figures(self, safe_name):
        """Addresses of the figures, each with the time of its file (?v=...): focusing again writes
        the same file names, and a browser shows the old picture if the address does not change."""
        d = self.ws.outputs / safe_name.removesuffix(".SAFE") / "figures"
        return [f"/files/{f.relative_to(self.ws.outputs).as_posix()}?v={f.stat().st_mtime_ns}" for f in sorted(d.glob("*.png"))] \
            if d.exists() else []

    def viewers(self, safe_name):
        """The pages to zoom in the images at full resolution."""
        d = self.ws.outputs / safe_name.removesuffix(".SAFE") / "fullres"
        return [f"/files/{f.relative_to(self.ws.outputs).as_posix()}" for f in sorted(d.glob("slc_*.html"))] \
            if d.exists() else []

    def api_figures(self, q):
        return self.focus_result(self.folder_name(q["product"]))

    def api_job(self, job_id):
        job = self.jobs.get(job_id)
        if job is None:
            raise LookupError(f"no job {job_id}")
        return job.to_dict()


# ============================================================================ HTTP
def make_handler(app: App, port: int):
    allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
    get_routes = {"/api/state": app.api_state, "/api/geocode": app.api_geocode, "/api/figures": app.api_figures,
                  "/api/modes": app.api_modes, "/api/pairs": app.api_pairs}
    post_routes = {"/api/search": app.api_search, "/api/login": app.api_login, "/api/reset": app.api_reset,
                   "/api/download": app.api_download, "/api/focus": app.api_focus,
                   "/api/demo": app.api_demo, "/api/map": app.api_map, "/api/ships": app.api_ships,
                   "/api/ifg": app.api_ifg, "/api/ifg_demo": app.api_ifg_demo}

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
            if isinstance(e, NetworkError):
                code, msg = 503, str(e)
            elif isinstance(e, OSError) and not isinstance(e, FileNotFoundError):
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
