"""The `sarfocus` command: from "where and when" to focused SLC images.

    sarfocus app                                                      # interactive: map + dates in the browser
    sarfocus search "Toulouse" --start 2025-01-01 --end 2025-06-30   # what was acquired there?
    sarfocus list                                                     # the last search again
    sarfocus download 3                                               # product #3 of that list
    sarfocus info                                                     # what is in data/
    sarfocus decode                                                   # step 0, with plots
    sarfocus focus --pols hh --count 8192                             # Stripmap: steps 1-6 -> SLC, with plots
    sarfocus focus --swaths iw1,iw2 --bursts 2                        # IW / EW / WV: which beams, how many bursts
    sarfocus show outputs/<product>/slc_hh.npz                        # amplitude + phase quick look
    sarfocus map --open                                               # the focused image on a map, north up
    sarfocus pairs                                                    # which images can interfere? Bn and Bt of each pair
    sarfocus ifg --demo --open                                        # an interferogram: relief and movement, step by step
    sarfocus ships --demo                                             # find ships on a simulated sea, step by step
    sarfocus compare --download                                       # our SLC against ESA's: position, phase, sharpness
    sarfocus demo --mode iw                                           # everything on a synthetic product

`sarfocus <command> --help` explains every option.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import webbrowser
from pathlib import Path

from .net import NetworkError
from .workspace import Workspace

log = logging.getLogger("sarfocus")

AOI_HELP = ('where to look: a place name ("Toulouse"), a point "lat,lon" or "lat,lon,20km", '
            'a box "west,south,east,north", WKT, or a .geojson file')


# ============================================================================ search / list
def cmd_search(a, ws: Workspace):
    from .catalog import parse_aoi, save_results, search
    aoi = parse_aoi(a.where)
    log.info(f"AOI: {aoi}")
    products = search(aoi, start=a.start, end=a.end, level=a.level, mode=a.mode, orbit_direction=a.orbit,
                      relative_orbit=a.relorbit, platforms=a.platform.split(",") if a.platform else None,
                      polarisation=a.pol, min_coverage=a.min_coverage / 100, limit=a.limit, verbose=a.verbose)
    query = {k: getattr(a, k) for k in ("where", "start", "end", "level", "mode", "orbit", "relorbit",
                                        "platform", "pol", "min_coverage")}
    save_results(ws.search_file, products, aoi, query)
    _show_results(products, aoi, ws, plots=not a.no_plots, open_map=a.open)
    if not products and a.mode == "sm":
        log.info("Stripmap is acquired over few areas (islands, emergencies, polar regions...). "
                 "Try a longer window (--start -3y), a bigger area, or --mode iw: it covers almost all land.")
    if a.pick and products and sys.stdin.isatty():
        ans = input("Download which? (numbers separated by spaces, Enter to skip) ").split()
        if ans:
            a.refs, a.keep_zip, a.no_unzip = ans, False, False
            cmd_download(a, ws)


def cmd_list(a, ws: Workspace):
    from .catalog import load_results
    if not ws.search_file.exists():
        raise SystemExit("no search yet: `sarfocus search <where>` first")
    products, aoi, query = load_results(ws.search_file)
    log.info(f"last search: {query}")
    _show_results(products, aoi, ws, plots=False, open_map=a.open)


def _show_results(products, aoi, ws: Workspace, plots=True, open_map=False):
    if not products:
        log.info("no product found.")
        return
    log.info(f"\n{len(products)} products (✓ = sarfocus can focus it, ● = already downloaded)\n"
             "  #   date (UTC)        sat  beam type pol    pass  rel orbit  cover  size")
    have = {p.name for p in ws.products()}
    for i, p in enumerate(products):
        flag = ("●" if p.name.removesuffix(".SAFE") + ".SAFE" in have else " ") + ("✓" if p.focusable else " ")
        log.info(f"{flag}{p.line(i)}")
    out = ws.outputs / "search"
    if plots:
        from .catalog import viz
        from .pipeline import _save
        out.mkdir(parents=True, exist_ok=True)
        _save(viz.plot_timeline(products, aoi), out / "search_timeline.png")
        _save(viz.plot_footprints(products, aoi), out / "search_footprints.png")
        html = viz.write_map_html(products, aoi, out / "search_map.html")
        log.info(f"\nmaps: {html}  (interactive)\n      {out / 'search_timeline.png'}\n"
                 f"      {out / 'search_footprints.png'}")
    log.info("\nnext: `sarfocus download N` (N = number in the first column)")
    html = out / "search_map.html"
    if open_map and html.exists():
        webbrowser.open(html.as_uri())


# ============================================================================ download
def cmd_download(a, ws: Workspace):
    from .catalog import cdse, load_results
    results = load_results(ws.search_file)[0] if ws.search_file.exists() else []
    todo = []
    for r in a.refs:
        if r.isdigit() and int(r) < 10_000:
            if not results:
                raise SystemExit("no search to pick from: `sarfocus search` first, or pass a product name / Id")
            todo.append(results[int(r)])
        else:
            todo.append(cdse.get_product(r))
    need = sum(p.size_mb for p in todo) / 1e3
    free = cdse.disk_free_gb(ws.data)
    log.info(f"{len(todo)} product(s), {need:.1f} GB zipped (about twice that once unzipped); {free:.0f} GB free")
    if need * (1 if a.no_unzip else 2) > free:
        raise SystemExit("not enough disk space")
    token = cdse.TokenSource(*cdse.credentials()) if any(
        not (ws.data / (p.name.removesuffix(".SAFE") + ".SAFE")).exists() for p in todo) else None
    for p in todo:
        log.info(f"↓ {p.name}")
        path = cdse.download(p, ws.data, unzip=not a.no_unzip, keep_zip=a.keep_zip, token=token)
        log.info(f"  -> {path}")
    log.info("next: `sarfocus info`, then `sarfocus focus`")


# ============================================================================ info / decode / focus
def cmd_info(a, ws: Workspace):
    from .level0 import Level0Product
    from .level0.manifest import describe, read_manifest
    safes = [ws.find_product(a.product)] if a.product else ws.raw_products()
    if not safes:
        raise SystemExit(f"nothing in {ws.data}")
    for safe in safes:
        prod = Level0Product(safe)
        log.info(f"\n{safe.name}\n{describe(read_manifest(safe))}")
        for pol in prod.polarisations:
            l0 = prod.open(pol)
            n = l0.echo_index().size
            log.info(f"  {pol.upper()}: mode {l0.mode}, {len(l0)} packets, {n} imaging echoes "
                     f"({n / max(float(l0.headers['prf_hz'].max()), 1):.1f} s of data)")
            if l0.mode != "SM":
                bursts = l0.bursts()
                log.info("      " + ", ".join(f"{sw}: {sum(b.swath == sw for b in bursts)} bursts"
                                              for sw in sorted({b.swath for b in bursts})))
            if a.headers:
                log.info(l0.summary())
        outs = sorted(ws.outputs.glob(f"{safe.name.removesuffix('.SAFE')}/slc_*.npz"))
        if outs:
            log.info("  focused: " + ", ".join(o.name for o in outs))


def cmd_decode(a, ws: Workspace):
    from .pipeline import decode_product
    safe = ws.find_product(a.product)
    out = ws.output_dir(safe)
    decode_product(safe, pol=a.pol, first=a.first, count=a.count, fig_dir=out / "figures",
                   out_dir=out if a.save else None, plots=not a.no_plots, swath=a.swath)


def _focus_aoi(a, ws: Workspace, safe):
    """The area to focus: --aoi, else the area of the last search if this product comes from it."""
    from .catalog import load_results, parse_aoi
    if a.aoi:
        return None if a.aoi.lower() == "none" else parse_aoi(a.aoi)
    if a.first is not None or a.count is not None or a.bursts is not None or not ws.search_file.exists():
        return None
    products, aoi, _ = load_results(ws.search_file)
    if aoi is None or not any(ws.safe_for(p.name) == safe for p in products):
        return None
    log.info(f"focusing only the area of the last search, {aoi.name} (--aoi none: a block in the middle instead)")
    return aoi


def cmd_focus(a, ws: Workspace):
    from .catalog.terrain import terrain_for
    from .pipeline import focus_product
    safe = ws.find_product(a.product)
    out = ws.output_dir(safe)
    aoi = _focus_aoi(a, ws, safe)
    slcs = focus_product(safe, pols=a.pols.split(",") if a.pols else None, first=a.first, count=a.count or 8192,
                         range_window=a.range_window, azimuth_window=a.azimuth_window, out_dir=out,
                         plots=not a.no_plots, swaths=a.swaths.split(",") if a.swaths else None,
                         bursts=3 if a.bursts is None else a.bursts, aoi=aoi, buffer=a.buffer / 100,
                         terrain=terrain_for(aoi, a.height) if aoi else None, fullres=not a.no_fullres)
    if not a.no_map:
        from .pipeline import map_product
        map_product(slcs, out, safe=safe, height=a.height, plots=not a.no_plots)
        log.info(f"\non the map, to open in a browser: {out / 'map' / 'index.html'}")
    if not a.no_fullres:
        log.info("\nfull resolution, to open in a browser: "
                 + ", ".join(str(out / "fullres" / f"slc_{k}.html") for k in slcs))
    log.info(f"\nSLCs in {out}: " + ", ".join(f"slc_{p}.npz {s.shape}" for p, s in slcs.items()))
    log.info(f"next: `sarfocus show {out / ('slc_' + next(iter(slcs)) + '.npz')}`, or in Python: "
             "from sarfocus.slc import SLC; slc = SLC.load(...)")


def cmd_show(a, ws: Workspace):
    from .pipeline import plot_slc_file
    from .slc import SLC
    slc = SLC.load(a.slc)
    log.info(repr(slc))
    for k, v in slc.meta.items():
        if k != "footprint":
            log.info(f"  {k:20s} {v}")
    out = Path(a.out) if a.out else Path(a.slc).with_name(Path(a.slc).stem + "_quicklook.png")
    plot_slc_file(slc, out, looks=(a.looks, 1) if a.looks else None)
    log.info(f"-> {out}")


def cmd_map(a, ws: Workspace):
    from .pipeline import map_product, run_map_demo
    if a.demo:
        out = run_map_demo(ws, plots=not a.no_plots)
    else:
        safe = ws.find_product(a.product) if a.product else _newest_focused(ws)
        out = ws.output_dir(safe)
        have = {p.stem.removeprefix("slc_"): p for p in sorted(out.glob("slc_*.npz"))}
        pols = a.pols.lower().split(",") if a.pols else None
        slcs = {k: p for k, p in have.items() if pols is None or k in pols or k.split("_")[0] in pols}
        if not slcs:
            raise SystemExit(f"no focused {a.pols.upper() + ' ' if a.pols else ''}image in {out}: `sarfocus focus` first")
        log.info(f"product: {safe.name}")
        map_product(slcs, out, safe=safe, height=a.height, zoom=a.zoom, plots=not a.no_plots)
    page = out / "map" / "index.html"
    log.info(f"\nto open in a browser: {page}\nfor QGIS: " + ", ".join(str(p) for p in sorted(page.parent.glob("*.tif")))
             + ("" if a.no_plots else f"\nfigures: {out / 'figures' / 'map_*.png'}"))
    if a.open:
        webbrowser.open(page.as_uri())


def _newest_focused(ws: Workspace) -> Path:
    found = {p: max((f.stat().st_mtime for f in ws.output_dir(p).glob("slc_*.npz")), default=0) for p in ws.raw_products()}
    if not any(found.values()):
        raise SystemExit(f"no focused image in {ws.outputs}: `sarfocus focus` first, or try `sarfocus map --demo`")
    return max(found, key=found.get)


def _newest_stripmap(ws: Workspace) -> Path:
    """What `compare` takes when no product is named: the newest Stripmap one, focused if possible
    (the newest product of data/ may be an IW or EW one)."""
    found = [p for p in ws.raw_products() if not any(f"_{m}_" in p.name for m in ("IW", "EW", "WV"))]
    if not found:
        raise SystemExit(f"no Stripmap product in {ws.data}, and only Stripmap can be compared for now "
                         "(`sarfocus compare --demo` shows it on a synthetic pair)")
    focused = [p for p in found if any(ws.output_dir(p).glob("slc_*.npz"))]
    return max(focused or found, key=lambda p: p.stat().st_mtime)


def cmd_compare(a, ws: Workspace):
    from .validate.compare import compare_product, run_compare_demo
    from .validate import esa
    if a.demo:
        run_compare_demo(ws, plots=not a.no_plots)
        return
    from .slc import SLC
    safe = ws.find_product(a.product) if a.product else _newest_stripmap(ws)
    out = ws.output_dir(safe)
    log.info(f"product: {safe.name}")
    have = sorted(out.glob("slc_*.npz"))
    pick = [p for p in have if p.stem == f"slc_{a.pol.lower()}"] if a.pol else have[:1]
    if not pick:
        raise SystemExit(f"no focused {a.pol.upper() if a.pol else 'image'} in {out}: `sarfocus focus {safe.name}` first")
    ours = SLC.load(pick[0])
    log.info(f"our image: {ours!r}")
    if ours.meta.get("mode", "SM") != "SM":
        raise SystemExit(f"{safe.name} is {ours.meta['mode']}: only Stripmap can be compared for now. Without a product name, "
                         "`sarfocus compare` takes the newest Stripmap one")
    if "azimuth_time_s" not in ours.meta:
        raise SystemExit(f"{pick[0].name} was made by an old version: run `sarfocus focus` again")
    if a.esa:
        ref = Path(a.esa).expanduser()
        ref = ref if ref.exists() else ws.find_product(a.esa)
    else:
        t_mid = ours.meta["azimuth_time_s"] + ours.shape[0] / 2 / ours.meta["prf_hz"]
        name = esa.best_match(safe.name, [p.name for p in ws.products()], t_mid)
        if name:
            ref = ws.data / name
        else:
            p = esa.find_in_catalogue(safe.name, t_mid)
            if p is None:
                raise SystemExit("the catalogue has no SLC for this part of the acquisition")
            if not a.download:
                raise SystemExit(f"ESA's image is not in {ws.data} yet: {p.name}, {p.size_mb / 1e3:.1f} GB zipped. "
                                 "Get it with `sarfocus compare --download`")
            from .catalog import cdse
            log.info(f"↓ {p.name}, {p.size_mb / 1e3:.1f} GB zipped")
            if 2 * p.size_mb / 1e3 > cdse.disk_free_gb(ws.data):
                raise SystemExit("not enough disk space")
            ref = cdse.download(p, ws.data)
    compare_product(ours, ref, raw_safe=safe, out_dir=out, plots=not a.no_plots)


def _pair_table(groups) -> list[dict]:
    """Every possible pair, numbered from 0 as `sarfocus pairs` prints them."""
    return [p for g in groups for p in g["pairs"]]


def cmd_pairs(a, ws: Workspace):
    from .features.pairs import find_pairs
    groups = find_pairs(ws)
    if not groups:
        raise SystemExit(f"no focused image (SM, IW or EW) in {ws.outputs}: `sarfocus focus` two dates of the same relative orbit first, "
                         "or try `sarfocus ifg --demo`")
    n = 0
    for g in groups:
        log.info(f"\n{g['name']}: {len(g['images'])} image(s), {', '.join(i['date'] for i in g['images'])}")
        if not g["pairs"]:
            log.info("  no pair: two dates of this orbit, focused on the same area, are needed")
            continue
        log.info("  #   dates                       Bt (days)   Bn (m)   1 fringe =   common ground   pol")
        for p in g["pairs"]:
            ha = f"{p['height_of_ambiguity']:.0f} m" if p["height_of_ambiguity"] else "-"
            log.info(f"{n:3d}   {p['date_a']} -> {p['date_b']}   {p['bt_days']:8.1f} {p['bn']:+9.0f}   {ha:>9s}   {100 * p['overlap']:10.0f} %   "
                     + ",".join(p["pols"]))
            n += 1
    if n and not a.no_plots:
        from .features.interferogram_viz import plot_network
        from .pipeline import _save
        folder = ws.outputs / "interferograms"
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("pairs_*.png"):
            old.unlink()
        for k, g in enumerate(g for g in groups if g["pairs"]):
            _save(plot_network(g), folder / f"pairs_{k}.png")
        log.info(f"\nthe same as a figure: {folder / 'pairs_*.png'}")
    if n:
        log.info("next: `sarfocus ifg N` (N = number in the first column)")


def cmd_ifg(a, ws: Workspace):
    from .pipeline import interfere_products, run_ifg_demo
    if a.demo:
        out = run_ifg_demo(ws, a.bn, a.days, plots=not a.no_plots, mode=a.mode, dn=a.dn)
    else:
        from .features.pairs import find_pairs, focused_images
        if len(a.pair) == 2:
            names = [ws.find_product(r).name.removesuffix(".SAFE") if not (ws.outputs / r).is_dir() else r for r in a.pair]
            images = {im["product"]: im for im in focused_images(ws)}
            for name in names:
                if name not in images:
                    raise SystemExit(f"{name} is not a focused image (SM, IW or EW): `sarfocus focus` it first")
            images = [images[name] for name in names]
            pols = sorted(set(images[0]["files"]) & set(images[1]["files"]))
        else:
            pairs = _pair_table(find_pairs(ws))
            if not pairs:
                raise SystemExit("no possible pair yet: focus the same area in two dates of the same relative orbit (`sarfocus pairs` "
                                 "shows what you have), or try `sarfocus ifg --demo`")
            if not a.pair and len(pairs) > 1:
                raise SystemExit(f"{len(pairs)} pairs are possible: choose one of `sarfocus pairs`, then `sarfocus ifg N`")
            if a.pair and not (a.pair[0].isdigit() and int(a.pair[0]) < len(pairs)):
                raise SystemExit(f"no pair {a.pair[0]!r}: `sarfocus pairs` gives the numbers, 0 to {len(pairs) - 1}")
            p = pairs[int(a.pair[0]) if a.pair else 0]
            images = {im["product"]: im for im in focused_images(ws)}
            images, pols = [images[p["a"]], images[p["b"]]], p["pols"]
        fit = [p for p in pols if not a.pol or p == a.pol.lower() or p.split("_")[0] == a.pol.lower()]
        if not fit:
            raise SystemExit(f"both images need the same polarisation and sub-swath; in common: {', '.join(pols) or 'none'}")
        pol = fit[0]
        if len(fit) > 1:
            log.info(f"making {pol}; `--pol` chooses another one: {', '.join(fit[1:])}")
        out = ws.pair_dir(images[0]["product"], images[1]["product"], pol)
        interfere_products(images[0]["files"][pol], images[1]["files"][pol], out, height=a.height, plots=not a.no_plots, keep_ramp=a.keep_ramp)
    if not a.no_plots:
        log.info(f"figures: {out / 'figures' / 'ifg_*.png'}")
    if a.open:
        webbrowser.open((out / "index.html").as_uri())


def cmd_ships(a, ws: Workspace):
    from .pipeline import find_ships, run_coast_demo, run_ships_demo
    if a.demo == "sea":
        out = run_ships_demo(ws, pfa=a.pfa, wind_db=a.wind_db, plots=not a.no_plots)
        log.info(f"ships: {out / 'ships.json'}")
    elif a.demo == "coast":
        out = run_coast_demo(ws, pfa=a.pfa, plots=not a.no_plots)
    else:
        safe = ws.find_product(a.product) if a.product else _newest_focused(ws)
        out = ws.output_dir(safe)
        have = {p.stem.removeprefix("slc_"): p for p in sorted(out.glob("slc_*.npz"))}
        pol = a.pol.lower() if a.pol else next(iter(have), None)
        if pol not in have:
            raise SystemExit(f"no focused {pol.upper() + ' ' if pol else ''}image in {out}: `sarfocus focus` first, or try `sarfocus ships --demo coast`")
        log.info(f"product: {safe.name}, {pol.upper()}")
        find_ships(have[pol], out, safe=safe, pfa=a.pfa, margin_m=a.margin, plots=not a.no_plots)
    page = out / "ships" / "index.html"
    if not a.no_plots:
        log.info(f"figures: {out / 'figures' / 'ships_*.png'}")
    if a.open and page.is_file():
        webbrowser.open(page.as_uri())


def cmd_demo(a, ws: Workspace):
    from .pipeline import run_demo
    out = run_demo(ws, a.mode, size=a.size, clutter=a.clutter, bursts=a.bursts, plots=not a.no_plots)
    if not a.no_plots:
        log.info(f"\ndemo done: figures in {out / 'figures'}")


def cmd_app(a, ws: Workspace):
    from .app import serve
    serve(ws, port=a.port, open_browser=not a.no_browser)


# ============================================================================ parser
def _accept_negative_values(p: argparse.ArgumentParser):
    """Let values that start with '-' and a digit through: `--start -3y`, `search -1.2,43,0.5,44`.
    (argparse only does it for plain numbers like -3; none of our options look like that.)"""
    p._negative_number_matcher = re.compile(r"^-\d")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="sarfocus", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    _accept_negative_values(ap)
    ap.add_argument("--workspace", help="folder holding data/ and outputs/ (default: current folder, "
                                        "or $SARFOCUS_HOME)")
    ap.add_argument("-v", "--verbose", action="store_true", help="more details (e.g. the catalogue query)")
    ap.add_argument("-q", "--quiet", action="store_true", help="only warnings and errors")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")

    def add(name, fn, help_):
        p = sub.add_parser(name, help=help_, description=help_)
        p.set_defaults(fn=fn)
        _accept_negative_values(p)
        return p

    p = add("app", cmd_app, "interactive mode: pick the area on a map and the dates, search, download, "
                            "focus, in your browser")
    p.add_argument("--port", type=int, default=8765, help="local port (default 8765, next free one if taken)")
    p.add_argument("--no-browser", action="store_true", help="don't open the browser")

    p = add("search", cmd_search, "find Sentinel-1 acquisitions over an area and a date window")
    p.add_argument("where", help=AOI_HELP)
    p.add_argument("--start", default="-1y", help="YYYY-MM-DD, or relative: -30d, -6m, -2y (default -1y)")
    p.add_argument("--end", default="today", help="YYYY-MM-DD (inclusive) or today (default)")
    p.add_argument("--mode", default="sm", choices=["sm", "iw", "ew", "wv", "any"],
                   help="acquisition mode: sm Stripmap (default), iw, ew, wv. All can be focused")
    p.add_argument("--level", default="raw", choices=["raw", "slc", "grd", "ocn", "any"],
                   help="product level (default raw = Level-0)")
    p.add_argument("--orbit", choices=["asc", "desc"], help="orbit direction")
    p.add_argument("--relorbit", type=int, help="relative orbit number (same geometry every 12 days)")
    p.add_argument("--platform", help="e.g. S1A or S1A,S1C")
    p.add_argument("--pol", choices=["DV", "DH", "SV", "SH"], help="polarisations: DV=VV+VH, DH=HH+HV, ...")
    p.add_argument("--min-coverage", type=float, default=0, help="keep products covering at least this %% of the AOI")
    p.add_argument("--limit", type=int, default=500, help="max number of products (default 500)")
    p.add_argument("--no-plots", action="store_true", help="no timeline / maps")
    p.add_argument("--open", action="store_true", help="open the interactive map in the browser")
    p.add_argument("--pick", action="store_true", help="ask which products to download right away")

    p = add("list", cmd_list, "show the results of the last search again")
    p.add_argument("--open", action="store_true", help="open the interactive map in the browser")

    p = add("download", cmd_download, "download products (numbers from the last search, names or Ids)")
    p.add_argument("refs", nargs="+", metavar="N|name|id")
    p.add_argument("--keep-zip", action="store_true", help="keep the .zip after unzipping")
    p.add_argument("--no-unzip", action="store_true", help="keep only the .zip")

    p = add("info", cmd_info, "describe the products in data/ (or one of them)")
    p.add_argument("product", nargs="?", help="path, name, or number from the last search")
    p.add_argument("--headers", action="store_true", help="also summarise the packet headers")

    def product_args(p, count):
        p.add_argument("product", nargs="?", help="path, name or search number (default: newest .SAFE in data/)")
        p.add_argument("--first", type=int, help="Stripmap: first echo (default: a block centred in the acquisition)")
        p.add_argument("--count", type=int, default=count, help=f"Stripmap: number of echoes (default {count or 8192})")
        p.add_argument("--no-plots", action="store_true", help="skip the pedagogic figures (faster)")

    p = add("decode", cmd_decode, "step 0: decode Level-0 echoes and plot every sub-step")
    product_args(p, 4096)
    p.add_argument("--pol", help="hh, hv, vv or vh (default: the first one)")
    p.add_argument("--swath", help="IW / EW / WV: beam to decode, e.g. iw2 (one whole burst is decoded)")
    p.add_argument("--save", action="store_true", help="save the decoded echoes to raw_<pol>_<first>_<count>.npz")

    p = add("focus", cmd_focus, "focus into SLC images, whatever the mode (SM, IW, EW, WV)")
    product_args(p, None)
    p.add_argument("--aoi", metavar="WHERE", help="focus only this area: same syntax as `search`. Default: the area of the "
                   "last search, if the product comes from it. none: a block in the middle of the acquisition")
    p.add_argument("--buffer", type=float, default=5, help="margin around the area, in %% of its size (default 5)")
    p.add_argument("--height", type=float, help="height of the terrain in m (default: downloaded for the area)")
    p.add_argument("--no-fullres", action="store_true", help="don't write the full resolution pictures")
    p.add_argument("--no-map", action="store_true", help="don't put the image on the map (`sarfocus map` can do it later)")
    p.add_argument("--pols", help="comma separated, e.g. hh,hv (default: all)")
    p.add_argument("--swaths", help="IW / EW / WV: comma separated, e.g. iw1,iw2 (default: all)")
    p.add_argument("--bursts", type=int,
                   help="IW / EW: bursts per sub-swath; WV: vignettes per beam (default 3, 0 = all)")
    p.add_argument("--range-window", default="hamming", help="hamming, kaiser2.5 or none")
    p.add_argument("--azimuth-window", default="hamming", help="hamming, kaiser2.5 or none")

    p = add("show", cmd_show, "quick look and metadata of a saved SLC (.npz)")
    p.add_argument("slc", help="outputs/<product>/slc_<pol>.npz")
    p.add_argument("--looks", type=int, help="azimuth looks for the amplitude (default: ~square ground pixels)")
    p.add_argument("--out", help="PNG path (default: next to the SLC)")

    p = add("map", cmd_map, "put a focused image on the map: north up, over OpenStreetMap or a satellite picture")
    p.add_argument("product", nargs="?", help="path, name or search number (default: the last one focused)")
    p.add_argument("--pols", help="comma separated, e.g. hh,hv (default: all the focused ones)")
    p.add_argument("--zoom", type=int, help="zoom of the web map, one more = pixels twice smaller (default: down to the detail of the radar)")
    p.add_argument("--height", type=float, help="same height everywhere, in m above the sea (default: terrain downloaded)")
    p.add_argument("--open", action="store_true", help="open the map in the browser")
    p.add_argument("--demo", action="store_true", help="try it on a simulated image of a real island")
    p.add_argument("--no-plots", action="store_true", help="only the map, without the pedagogic figures")

    p = add("pairs", cmd_pairs, "which focused images can make an interferogram? Bn and Bt of every pair")
    p.add_argument("--no-plots", action="store_true", help="only the table")

    p = add("ifg", cmd_ifg, "make the interferogram of two focused images (SM, IW, EW) of the same orbit and place")
    p.add_argument("pair", nargs="*", metavar="N | A B", help="number of a pair (see `sarfocus pairs`), or two products: path, name or "
                   "search number (default: the only possible pair)")
    p.add_argument("--pol", help="hh, hv, vv or vh, in IW and EW also with the sub-swath: vv_iw2 (default: the first one in common)")
    p.add_argument("--height", type=float, help="same height everywhere, in m above the sea (default: terrain downloaded)")
    p.add_argument("--keep-ramp", action="store_true", help="keep the few parallel fringes left by the errors of the orbits")
    p.add_argument("--open", action="store_true", help="open the viewer in the browser")
    p.add_argument("--demo", action="store_true", help="try it on two simulated passes over real terrain")
    p.add_argument("--mode", choices=("sm", "iw"), default="sm", help="demo: sm = Stripmap over Ischia (default), iw = bursts over Briancon")
    p.add_argument("--bn", type=float, default=150, help="demo: normal baseline in m (default 150)")
    p.add_argument("--days", type=float, default=12, help="demo: days between the two passes (default 12)")
    p.add_argument("--dn", type=float, help="demo: change of the refractivity of the air at sea level between the two passes, in millionths "
                   "(default: 25 with --mode iw, 0 = no atmosphere with sm)")
    p.add_argument("--no-plots", action="store_true", help="only the viewer, without the pedagogic figures")

    p = add("ships", cmd_ships, "find ships in a focused Stripmap image: land masked, then what is too bright to be the sea around it (CFAR)")
    p.add_argument("product", nargs="?", help="path, name, or number in the last search (default: the newest focused one)")
    p.add_argument("--pol", help="hh, hv, vv or vh (default: the first one focused)")
    p.add_argument("--pfa", type=float, default=1e-6, help="false alarm rate: share of the sea pixels wrongly called bright (default 1e-6)")
    p.add_argument("--margin", type=float, help="also mask the sea closer to the land than this, in m (default 100)")
    p.add_argument("--open", action="store_true", help="open the map of the ships in the browser")
    p.add_argument("--demo", nargs="?", const="sea", choices=("sea", "coast"), help="simulated ships: sea = 15 on an open sea, half calm, half "
                   "windy (default); coast = 8 around the island of Ischia")
    p.add_argument("--wind-db", type=float, help="demo sea: brightness of the windy part in dB (default -13; the calm one is at -22)")
    p.add_argument("--no-plots", action="store_true", help="only the list of ships and the map")

    p = add("compare", cmd_compare, "check our Stripmap image against ESA's SLC of the same acquisition")
    p.add_argument("product", nargs="?", help="the Level-0 product, already focused (default: the newest Stripmap one)")
    p.add_argument("--pol", help="hh, hv, vv or vh (default: the first one focused)")
    p.add_argument("--esa", metavar="SAFE", help="ESA's SLC product (default: the one of the same datatake in data/)")
    p.add_argument("--download", action="store_true", help="download ESA's SLC if it is not in data/")
    p.add_argument("--demo", action="store_true", help="try it on a synthetic pair (about a minute)")
    p.add_argument("--no-plots", action="store_true", help="only the numbers")

    p = add("demo", cmd_demo, "decode + focus a synthetic product: no download needed")
    p.add_argument("--mode", default="sm", choices=["sm", "iw", "ew", "wv"], help="acquisition mode (default sm)")
    p.add_argument("--bursts", type=int, default=2, help="IW / EW / WV: bursts per beam (default 2)")
    p.add_argument("--size", type=int, default=4096, help="SM: echoes in the synthetic product (default 4096)")
    p.add_argument("--clutter", type=int, default=400, help="SM: number of random scatterers (default 400)")
    p.add_argument("--no-plots", action="store_true")
    return ap


def main(argv=None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    if a.cmd == "ifg" and len(a.pair) > 2:
        parser.error("ifg: two products at most")
    logging.basicConfig(level=logging.WARNING if a.quiet else (logging.DEBUG if a.verbose else logging.INFO),
                        format="%(message)s", stream=sys.stdout, force=True)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("numba").setLevel(logging.WARNING)
    ws = Workspace.default(a.workspace)
    try:
        a.fn(a, ws)
    except (FileNotFoundError, LookupError, ValueError, RuntimeError) as e:
        log.error(f"error: {e}")
        return 1
    except SystemExit as e:
        if isinstance(e.code, str):
            log.error(f"error: {e.code}")
            return 1
        raise
    except NetworkError as e:     # its message already says what to do
        log.error(f"error: {e}")
        return 1
    except OSError as e:
        log.error(f"error: {e} (no internet access? a proxy?)")
        return 1
    except KeyboardInterrupt:
        log.error("interrupted")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
