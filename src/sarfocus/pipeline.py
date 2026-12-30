"""The whole chain as two functions, used by the `sarfocus` command and the examples.

    raw  = decode_product(safe, pol="hh", count=4096, fig_dir=...)          # step 0: Level-0 -> echoes
    slcs = focus_product(safe, pols=["hh", "hv"], count=8192, out_dir=...)  # steps 1-6: echoes -> SLC

Both log each step with its elapsed time and, when plots=True, save one figure
per step (the pedagogic part). With plots=False they only compute and save.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .colors import PHASE_CMAP  # noqa: E402
from .level0 import Level0File, Level0Product, RawEchoes, range_compress_with_replica, replica_chirp  # noqa: E402
from .level0.bursts import select_bursts  # noqa: E402
from .level0.constants import C_LIGHT, FC  # noqa: E402
from .level0 import packets  # noqa: E402
from .level0.manifest import read_manifest  # noqa: E402
from .modes import MODES, mode_of  # noqa: E402
from .slc import SLC  # noqa: E402

log = logging.getLogger("sarfocus")


class _Clock:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self, msg):
        log.info(f"[{time.time() - self.t0:6.1f} s] {msg}")


def _save(fig, path, dpi=110):
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    log.debug(f"  figure {path}")


def _block(n_echo: int, first: int | None, count: int) -> tuple[int, int]:
    count = min(count, n_echo)
    first = first if first is not None else max(0, n_echo // 2 - count // 2)
    return first, min(count, n_echo - first)


# ============================================================================ step 0: decode
def decode_product(source, pol: str | None = None, first: int | None = None, count: int = 4096,
                   fig_dir=None, out_dir=None, plots: bool = True, swath: str | None = None) -> RawEchoes:
    """Decode `count` echoes of one polarisation (a .SAFE folder or a single .dat file).
    In IW, EW and WV the echoes of the different beams have different lengths: we decode one
    whole burst, from the middle of the acquisition (of `swath`, e.g. "IW2", if given).
    Figures l0_1..l0_7 go to fig_dir, the echoes to out_dir/raw_<pol>_<first>_<count>.npz."""
    from .level0 import viz as l0viz

    clock = _Clock()
    source = Path(source)
    if source.suffix == ".dat":
        l0, tag = Level0File(source), "demo"
    else:
        product = Level0Product(source)
        clock(repr(product))
        l0 = product.open(pol)
        tag = (pol or product.polarisations[0]).lower()
    log.info("\n" + l0.summary() + "\n")
    fig_dir = Path(fig_dir) if fig_dir else None
    if plots and fig_dir:
        fig_dir.mkdir(parents=True, exist_ok=True)
        _save(l0viz.plot_header_timeline(l0.headers), fig_dir / "l0_1_headers.png")

    index = None
    if l0.mode == "SM":
        first, count = _block(l0.echo_index().size, first, count)
    else:
        found = select_bursts(l0.bursts(), [swath] if swath else None, 1)
        if not found:
            raise ValueError(f"no complete burst in {source.name}")
        index = found[0].packets
        first, count = int(np.searchsorted(l0.echo_index(), index[0])), index.size
        tag = f"{tag}_{found[0].swath.lower()}"
        clock(f"mode {l0.mode}: {len(l0.bursts())} bursts, decoding {found[0]}")
        if plots and fig_dir:
            _save(l0viz.plot_bursts(l0), fig_dir / "l0_0_bursts.png")
    if plots and fig_dir:
        _save(l0viz.plot_packet_anatomy(l0, int(l0.echo_index()[first + count // 2])), fig_dir / "l0_2_packet.png")

    raw = l0.read_echoes(first=first, count=count, packet_index=index)
    clock(f"decoded echoes {first}..{first + count - 1} -> matrix {raw.data.shape}, "
          f"{raw.decode_errors} packets with a length mismatch")
    log.info(raw.params.summary())

    if plots and fig_dir:
        _save(l0viz.plot_fdbaq_maps(raw), fig_dir / "l0_3_fdbaq_maps.png")
        _save(l0viz.plot_raw(raw), fig_dir / "l0_4_raw.png")
        _save(l0viz.plot_spectra(raw), fig_dir / "l0_5_spectra.png")
        # The chirp from the headers, and a first range compression with it.
        _save(l0viz.plot_replica(raw.headers, 0), fig_dir / "l0_6_replica.png")
        rc = range_compress_with_replica(raw.data, replica_chirp(raw.headers, 0))
        _save(l0viz.plot_range_compression_preview(raw, rc), fig_dir / "l0_7_range_compressed.png")
        clock(f"figures in {fig_dir}")
    if out_dir:
        npz = Path(out_dir) / f"raw_{tag}_{first}_{count}.npz"
        npz.parent.mkdir(parents=True, exist_ok=True)
        raw.save(npz)
        clock(f"echoes saved to {npz}")
    return raw


# ============================================================================ steps 1-6: focus
def product_mode(product: Level0Product) -> str:
    """SM, IW, EW or WV, read in the first packets (no need to scan the whole file)."""
    buf = packets.open_dat(next(iter(product.files.values())))
    return mode_of(packets.parse_headers(buf, packets.packet_offsets(buf, max_packets=64)))


def focus_product(safe, pols=None, first: int | None = None, count: int = 8192,
                  range_window: str = "hamming", azimuth_window: str = "hamming",
                  out_dir=None, plots: bool = True, swaths=None, bursts: int | None = 3,
                  aoi=None, buffer: float = 0.05, terrain=None, fullres: bool = True) -> dict[str, SLC]:
    """Focus a Level-0 product of any mode; the mode is read in the packets.

        SM       one block of `count` echoes                 -> {"hh": SLC, ...}
        IW, EW   `bursts` bursts of each sub-swath in
                 `swaths` (default: all of them)             -> {"vv_iw1": SLC, "vv_iw2": SLC, ...}
        WV       `bursts` vignettes of each beam             -> {"vv_wv1_000": SLC, ...}

    aoi (a catalog.aoi.AOI): focus this area only, plus `buffer` (0.05 = 5 % on each side); the
    echoes, bursts and sub-swaths to read are found from the orbit, `first`, `count` and
    `bursts` are not used. `terrain`: its heights, see catalog/terrain.py (default: 0 m).
    fullres=True also writes every SLC as a picture with one pixel per sample, and a page to
    zoom in it (out_dir/fullres/, see fullres.py).

    bursts=None (or 0): all of them. If out_dir is given: SLCs saved as out_dir/slc_<key>.npz
    and, with plots=True, one figure per step in out_dir/figures/ (focus_*.png).
    Memory: about two complex matrices of echoes x range samples x 8 bytes at once (SM), much
    less for the other modes, processed burst by burst."""
    clock = _Clock()
    safe = Path(safe)
    product = Level0Product(safe)
    pols = [p.lower() for p in (pols or product.polarisations)]
    unknown = set(pols) - set(product.polarisations)
    if unknown:
        raise ValueError(f"{safe.name} has polarisations {product.polarisations}, not {sorted(unknown)}")
    manifest = read_manifest(safe)
    out_dir = Path(out_dir) if out_dir else None
    fig = out_dir / "figures" if (out_dir and plots) else None
    if fig:
        fig.mkdir(parents=True, exist_ok=True)
        for old in fig.glob("focus_*.png"):          # figures of a previous run with other options
            old.unlink()
    if out_dir:                                      # the map of the previous images
        shutil.rmtree(out_dir / "map", ignore_errors=True)
        shutil.rmtree(out_dir / "ships", ignore_errors=True)
        for old in [*(out_dir / "figures").glob("map_*.png"), *(out_dir / "figures").glob("ships_*.png")]:
            old.unlink()
    mode = product_mode(product)
    clock(f"{product!r}, mode {mode} ({MODES[mode].name})")
    windows = dict(range_window=range_window, azimuth_window=azimuth_window)
    if aoi is not None:
        windows["window"] = locate_aoi(product.open(pols[0]), aoi, buffer, terrain, manifest, clock, fig)
    if mode in ("IW", "EW"):
        from .tops.process import focus_tops
        slcs = focus_tops(product, pols, manifest, clock, swaths, bursts, out_dir=out_dir, fig=fig, **windows)
    elif mode == "WV":
        from .wave import focus_wave
        slcs = focus_wave(product, pols, manifest, clock, swaths, bursts, out_dir=out_dir, fig=fig, **windows)
    else:
        slcs = focus_stripmap(product, pols, manifest, clock, first, count, out_dir=out_dir, fig=fig, **windows)
    if fig and aoi is not None:
        from .geocode_viz import plot_aoi_image
        for key, s in slcs.items():
            _save(plot_aoi_image(s), fig / f"focus_9_aoi_{key}.png", dpi=130)
    if out_dir and fullres:
        from .fullres import export_fullres
        shutil.rmtree(out_dir / "fullres", ignore_errors=True)       # pictures of the previous run
        for key, s in slcs.items():
            page = export_fullres(s, out_dir / "fullres", f"slc_{key}")
            clock(f"{key.upper()}: full resolution picture, {s.shape[1]} x {s.shape[0]} pixels: {page.with_suffix('.png')}, "
                  f"to zoom in it: {page.name}")
    clock("done" + (f". Figures in {fig}" if fig else ""))
    return slcs


def locate_aoi(l0, aoi, buffer, terrain, manifest, clock, fig=None):
    """Step 0 when an area is given: SAR-code it, to know which part of the raw data to focus."""
    from . import geocode, geocode_viz
    from .stripmap import orbit
    orb = orbit.Orbit.from_pvt(orbit.decode_pvt(l0.headers))
    boxes = geocode.acquisition_boxes(l0)
    off = geocode.check_with_manifest(orb, boxes, manifest.get("footprint"))
    if off is not None:
        clock(f"orbit check: the acquisition computed from the orbit is {off:.0f} km from the footprint of the manifest")
        if off > 50:
            log.warning("  that is a lot: the orbit or its dates may be read wrongly, and the area be misplaced")
    wanted = geocode.aoi_window(aoi, orb, terrain, buffer)
    w = geocode.clip_to_product(wanted, boxes)
    clock(f"SAR-coding of {aoi.name}: azimuth time {w.t0 - boxes[0].t0:.2f} .. {w.t1 - boxes[0].t0:.2f} s, "
          f"slant range {w.r0 / 1e3:.2f} .. {w.r1 / 1e3:.2f} km ({100 * buffer:g} % buffer included, "
          f"mean height {w.height:.0f} m)")
    if w.covered < 0.99:
        log.warning(f"  only {100 * w.covered:.0f} % of this area is in the acquisition")
    if fig:
        _save(geocode_viz.plot_sar_coding(w, wanted, boxes, orb), fig / "focus_0_aoi.png")
    return w


MAX_BLOCK_BYTES = 1.5e9              # size of one matrix of echoes; the peak is about 3 times that


def _aoi_blocks(l0, idx, w):
    """Which echoes and range samples to read for a RadarWindow, in Stripmap.

    An image line needs the echoes of its whole synthetic aperture, so we read a margin before
    and after. A long area is cut into blocks to keep the memory low; the blocks give exactly
    the lines a single one would give. Returns
        columns   (two-way time of the first sample, number of samples) to read
        trim      columns of the image to keep, among those read
        blocks    list of (first echo, count, first line, last line + 1), the middle one first"""
    from scipy.fft import next_fast_len
    from .geocode import half_aperture_s
    h = l0.headers
    t, first = h["time_s"][idx], h["first_sample_time_s"][idx]
    prf, fs = float(np.median(h["prf_hz"][idx])), float(np.median(h["fs_hz"][idx]))
    dr = C_LIGHT / (2 * fs)
    r_near, n_rep = C_LIGHT / 2 * first.min(), int(round(h["txpl_s"][idx[0]] * fs))
    n_all = int((np.round((first - first.min()) * fs) + 2 * h["nq"][idx]).max()) - n_rep     # focusable columns

    # ---- range: the area, + migration, and at least 1024 columns to estimate the Doppler centroid
    c0, c1 = max(0, int(np.floor((w.r0 - r_near) / dr))), min(n_all, int(np.ceil((w.r1 - r_near) / dr)) + 1)
    extra = max(48, (1024 - (c1 - c0)) // 2 + 1)
    a, b = max(0, c0 - extra), min(n_all, c1 + extra)
    columns = (float(first.min() + a / fs), b - a + n_rep)

    # ---- azimuth: the area, + half an aperture and a possible squint of 300 Hz
    first_line, last_line = int(np.searchsorted(t, w.t0)), int(np.searchsorted(t, w.t1, side="right"))
    if last_line - first_line < 2 or c1 - c0 < 2:
        raise ValueError(f"{w.name!r} is too small or at the very edge of this acquisition")
    squint_s = 300 * C_LIGHT / FC * w.r1 / (2 * 7000.0**2)
    m = int((half_aperture_s(w.r1) + squint_s) * prf) + 2
    lines = int(np.clip(MAX_BLOCK_BYTES / 8 / columns[1] - 2 * m, 1024, max(1024, last_line - first_line)))
    cuts = np.linspace(first_line, last_line, -(-(last_line - first_line) // lines) + 1).astype(int)
    blocks = []
    for u, v in zip(cuts[:-1], cuts[1:]):
        lo, hi = max(0, u - m), min(idx.size, v + m)
        hi = min(idx.size, lo + next_fast_len(hi - lo))                     # a length the FFT likes
        blocks.append((int(lo), int(hi - lo), int(u), int(v)))
    k = len(blocks) // 2
    return columns, slice(c0 - a, c1 - a), [blocks[k], *blocks[:k], *blocks[k + 1:]]


def focus_stripmap(product: Level0Product, pols, manifest: dict, clock, first=None, count: int = 8192,
                   range_window="hamming", azimuth_window="hamming", out_dir=None, fig=None,
                   packet_index=None, suffix: str = "", extra_meta: dict | None = None,
                   window=None) -> dict[str, SLC]:
    """The Range-Doppler Algorithm on one block of echoes: `count` echoes from `first`, or the
    packets in `packet_index` (a Wave vignette), or only what is needed for `window` (a
    geocode.RadarWindow). `suffix` is added to the names of the SLCs."""
    from . import viz as base_viz
    from .geocode import geolocation_grid, tx_delay
    from .params import RadarParams
    from .stripmap import doppler, orbit, rda
    from .stripmap import viz

    # ---------------------------------------------------------------- step 1: orbit
    l0 = product.open(pols[0])
    pvt = orbit.decode_pvt(l0.headers)
    orb = orbit.Orbit.from_pvt(pvt)
    clock(f"orbit: {pvt['t'].size} PVT records, packet time - PVT time offset at start: "
          f"{l0.headers['time_s'][0] - pvt['t'][0]:.2f} s")
    n_echo = l0.echo_index().size if packet_index is None else len(packet_index)
    offset = 0 if packet_index is None else int(np.searchsorted(l0.echo_index(), packet_index[0]))
    if window is None:
        first, count = (0, n_echo) if packet_index is not None else _block(n_echo, first, count)
        columns, trim, blocks = None, slice(None), [(first, count, None, None)]
    else:
        idx = l0.echo_index() if packet_index is None else np.asarray(packet_index)
        columns, trim, blocks = _aoi_blocks(l0, idx, window)
        clock(f"for this area: {blocks[0][1]} echoes x {columns[1]} range samples to read"
              + (f", in {len(blocks)} blocks" if len(blocks) > 1 else "") + " (synthetic aperture and pulse length included)")

    figures, slcs, ql_final = fig, {}, {}
    todo = [(k, pol, ib, block) for k, pol in enumerate(pols) for ib, block in enumerate(blocks)]
    parts: dict[int, np.ndarray] = {}                    # first line -> focused lines
    for k, pol, ib, (first, count, line_a, line_b) in todo:
        l0 = product.open(pol)
        fig = figures if ib == 0 else None               # the steps are plotted for one block
        clock(f"{pol.upper()}: decoding echoes {offset + first}..{offset + first + count - 1}")
        raw = l0.read_echoes(first=first, count=count, columns=columns,
                             packet_index=None if packet_index is None else packet_index[first:first + count])
        h = raw.headers
        prf, fs = float(np.median(h["prf_hz"])), raw.params.fs
        ranges = raw.range_axis()
        t_rows = raw.azimuth_time()
        lam = C_LIGHT / FC
        clock(f"{pol.upper()}: raw matrix {raw.data.shape}, {raw.data.nbytes / 1e9:.2f} GB")

        if k == 0 and ib == 0:
            # geometry at mid block, across the swath
            t_mid = float(h["time_s"][h["time_s"].size // 2])
            t_mid = orbit.usable_time(pvt, t_mid, log)
            geo = orbit.effective_velocity(orb, t_mid, np.linspace(ranges[0], ranges[-1], 15))
            if fig:
                _save(viz.plot_orbit(orb, pvt, h["time_s"], geo), fig / "focus_1_orbit.png")
                _save(viz.plot_geometry(geo), fig / "focus_2_geometry.png")
            clock(f"Vr = {geo.v_eff.min():.1f} .. {geo.v_eff.max():.1f} m/s, incidence "
                  f"{geo.incidence_deg.min():.1f} .. {geo.incidence_deg.max():.1f} deg")

        # ------------------------------------------------------------ step 2: range compression
        rep = replica_chirp(h, 0)
        ql = {"raw": rda.quicklook(raw.data)} if fig else {}
        rc = rda.range_compress(raw.data, rep, range_window)
        n_rg = rc.shape[1]
        r_valid = ranges[:n_rg]
        clock(f"{pol.upper()}: range compressed -> {rc.shape} (last {rep.size} columns = cut echoes, dropped)")
        if fig:
            ql["range_compressed"] = rda.quicklook(rc)

        if k == 0 and ib == 0:
            # ------------------------------------------------------- step 3: Doppler centroid
            cols, fdc_b = doppler.accc(rc, prf, n_blocks=32)
            fdc, keep = doppler.fit_doppler(cols, fdc_b, n_rg, degree=2)
            g = rda.FocusGeometry(prf=prf, fs=fs, wavelength=lam, r_first=float(ranges[0]),
                                  v_eff=geo.v_eff_at(r_valid), fdc=fdc)
            clock(f"Doppler centroid {fdc.min():.1f} .. {fdc.max():.1f} Hz (PRF {prf:.1f} Hz)")
            if fig:
                thirds = [slice(int(a * n_rg), int(a * n_rg) + n_rg // 6) for a in (0.05, 0.45, 0.8)]
                spectra = {f"range block at {r_valid[s.start] / 1e3:.1f} km":
                           doppler.azimuth_spectrum(rc[:, s][:, ::8]) for s in thirds}
                _save(viz.plot_doppler(cols, fdc_b, keep, fdc, r_valid, prf, spectra), fig / "focus_3_doppler.png")
                # the scatterer we will follow: the brightest one, away from the block edges
                n_ap = rda.aperture_pulses(g, n_rg, v_ground=float(np.median(geo.v_ground)))
                if window is None:
                    ti, tj = rda.brightest_point(rc, margin_rows=n_ap, margin_cols=128)
                else:                                    # inside the area
                    ti, tj = rda.brightest_point(rc[line_a - first:line_b - first, trim])
                    ti, tj = ti + line_a - first, int(np.clip(tj + trim.start, 96, n_rg - 96))
                half_r, half_c = min(n_ap, count // 2 - 1), 96
                rows = slice(max(0, ti - half_r), min(count, ti + half_r))
                cs = slice(tj - half_c, tj + half_c)
                km = lambda c: (g.r_first + np.asarray(c) * g.range_pixel) / 1e3  # noqa: E731
                crop_info = {
                    "time_extent": [km(cs.start), km(cs.stop), t_rows[rows.stop - 1], t_rows[rows.start]],
                    "doppler_extent": [km(cs.start), km(cs.stop), g.fdc[tj] + prf / 2, g.fdc[tj] - prf / 2],
                    "col_to_km": km, "target_col": tj,
                }
                clock(f"following the scatterer at row {ti}, column {tj} ({km(tj):.2f} km)")
        if fig:
            crops = {"raw": raw.data[rows, cs].copy(), "range_compressed": rc[rows, cs].copy()}
        del raw

        # ------------------------------------------------------------ step 4: azimuth FFT
        rd = rda.azimuth_fft(rc)
        roll = lambda x, fc: np.roll(np.fft.fftshift(x, axes=0), -int(round(fc / prf * x.shape[0])), axis=0)  # noqa: E731
        if fig:
            ql["range_doppler"] = rda.quicklook(rd, fftshift_rows=True)
            crops["range_doppler"] = roll(rd[:, cs], g.fdc[tj])
        clock(f"{pol.upper()}: azimuth FFT done")

        # ------------------------------------------------------------ step 5: RCMC
        rdc = rda.rcmc(rd, g)
        del rd, rc
        if fig:
            ql["rcmc"] = rda.quicklook(rdc, fftshift_rows=True)
            crops["rcmc"] = roll(rdc[:, cs], g.fdc[tj])
        clock(f"{pol.upper()}: RCMC done")

        # ------------------------------------------------------------ step 6: azimuth compression
        slc = rda.azimuth_compress(rdc, g, azimuth_window)
        del rdc
        valid = rda.valid_rows(g, count, n_rg)
        if window is not None:
            whole = valid                                # at the ends of the acquisition: only what is fully focused
            valid = slice(max(line_a - first, whole.start) if line_a == min(b[2] for b in blocks) else line_a - first,
                          min(line_b - first, whole.stop) if line_b == max(b[3] for b in blocks) else line_b - first)
            if valid.stop - valid.start < 2:
                raise ValueError(f"{window.name!r} is at the very edge of this acquisition: nothing can be fully focused")
        clock(f"{pol.upper()}: azimuth compressed; fully focused rows {valid.start}..{valid.stop}")

        if fig:
            ql["slc"] = rda.quicklook(slc)
            if k == 0:
                # zoom on the focused scatterer: ~same size on the ground in both directions
                sub = np.abs(slc[rows, cs])
                zi, zj = np.unravel_index(np.argmax(sub), sub.shape)
                zi, zj = rows.start + zi, cs.start + zj
                zr = int(96 * g.range_pixel / np.sin(np.radians(np.median(geo.incidence_deg)))
                         / (np.median(geo.v_ground) / prf))
                zrows, zcols = slice(max(0, zi - zr), min(count, zi + zr)), slice(zj - 96, zj + 96)
                crop_info["zoom_extent"] = [km(zcols.start), km(zcols.stop), t_rows[zrows.stop - 1],
                                            t_rows[zrows.start]]
            crops["slc_zoom"] = slc[zrows, zcols].copy()
            if k == 0:
                t_ext = [r_valid[0] / 1e3, r_valid[-1] / 1e3, t_rows[-1], t_rows[0]]
                d_ext = [r_valid[0] / 1e3, r_valid[-1] / 1e3, prf / 2, -prf / 2]
                ext = {"raw": [ranges[0] / 1e3, ranges[-1] / 1e3, t_rows[-1], t_rows[0]],
                       "range_compressed": t_ext, "range_doppler": d_ext, "rcmc": d_ext, "slc": t_ext}
                _save(viz.plot_pipeline_overview(ql, ext), fig / "focus_4_pipeline.png")
                _save(viz.plot_target_journey(crops, rda.rcm_pixels(g, count, tj), crop_info),
                      fig / "focus_5_target_journey.png")
                bi, bj = rda.brightest_point(slc[valid][:, trim], 0, 64 if window is None else 0)
                bi, bj = bi + valid.start, bj + (trim.start or 0)
                p_irf = RadarParams(fc=FC, bandwidth=float(np.median(h["bandwidth_hz"])), fs=fs, prf=prf,
                                    v_eff=float(np.median(geo.v_ground)), antenna_length=12.3)
                _save(base_viz.plot_impulse_response(
                    slc[max(0, bi - 64):bi + 64, max(0, bj - 64):bj + 64], p_irf),
                    fig / "focus_6_impulse_response.png", dpi=120)

        # ------------------------------------------------------------ the SLC + its metadata
        parts[first + valid.start] = slc[valid][:, trim].copy()
        del slc
        if ib < len(blocks) - 1:
            continue
        line0 = min(parts)
        s = np.concatenate([parts[i] for i in sorted(parts)]) if len(parts) > 1 else parts[line0]
        parts = {}
        t_echo = l0.headers["time_s"][l0.echo_index() if packet_index is None else packet_index]
        t_rows = t_echo[line0:line0 + s.shape[0]] - t_echo[line0]
        r_valid = r_valid[trim]
        n_rg = r_valid.size
        fig = figures
        v_ground = float(np.median(geo.v_ground))
        inc = np.interp(r_valid, geo.slant_range, geo.incidence_deg)
        meta = {
            "product": product.path.name, "mode": l0.mode, "polarisation": pol, "wavelength_m": lam, "prf_hz": prf, "fs_hz": fs, "internal_delay_s": l0.internal_delay_s,
            "r_first_m": float(r_valid[0]), "range_pixel_m": g.range_pixel, "azimuth_pixel_m": v_ground / prf,
            "incidence_deg": [float(inc[0]), float(inc[-1])],
            "first_echo": offset + line0, "azimuth_time_s": float(t_echo[line0]),
            "doppler_centroid_hz": [float(np.min(g.fdc)), float(np.max(g.fdc))],
            "v_eff_m_s": [float(geo.v_eff.min()), float(geo.v_eff.max())],
            "range_window": range_window, "azimuth_window": azimuth_window, "looks": [1, 1],
            "range_bandwidth_hz": float(np.median(h["bandwidth_hz"])),
            "orbit": orbit.pvt_to_meta(pvt), "tx_delay_s": tx_delay(l0.headers, l0.echo_index() if packet_index is None else packet_index),
            **manifest, **(extra_meta or {}),
        }
        if window is not None:
            meta["aoi"] = window.meta()
        meta["geolocation_grid"] = geolocation_grid(orb, meta, s.shape, window.height if window else 0.0)
        slcs[pol + suffix] = SLC(s, meta)
        if out_dir:
            p = slcs[pol + suffix].save(Path(out_dir) / f"slc_{pol}{suffix}.npz")
            clock(f"{pol.upper()}: SLC {s.shape} saved to {p}")

        if fig:
            az_m = s.shape[0] * v_ground / prf
            gr = np.cumsum(np.full(n_rg, g.range_pixel) / np.sin(np.radians(inc)))
            # block-average to roughly square ground pixels, ~1400 rows on screen
            fa = max(1, s.shape[0] // 1400)
            fr = max(1, int(round(fa * (az_m / s.shape[0]) / (gr[-1] / n_rg))))
            ql_final[pol] = rda.quicklook(s, max_rows=s.shape[0] // fa, max_cols=n_rg // fr)
            extent_km = [0, gr[-1] / 1e3, az_m / 1e3, 0]
            c0, c1 = s.shape[0] // 2, n_rg // 2
            hw = min(150, c0, c1)
            pc = s[c0 - hw:c0 + hw, c1 - hw:c1 + hw]
            _save(viz.plot_slc(ql_final[pol], extent_km, pc,
                               [r_valid[c1 - hw] / 1e3, r_valid[c1 + hw - 1] / 1e3, t_rows[c0 + hw - 1],
                                t_rows[c0 - hw]], f"{pol.upper()} SLC"),
                  fig / f"focus_7_slc_{pol}.png")
        del s

    fig = figures
    if fig and {"hh", "hv"} <= set(ql_final):
        _save(viz.plot_dual_pol(ql_final, extent_km), fig / "focus_8_dual_pol.png")
    elif fig and {"vv", "vh"} <= set(ql_final):
        _save(viz.plot_dual_pol({"hh": ql_final["vv"], "hv": ql_final["vh"]}, extent_km),
              fig / "focus_8_dual_pol.png")
    return slcs


def map_product(slcs: dict, out_dir, safe=None, height: float | None = None, zoom: int | None = None, plots: bool = True,
                terrain=None) -> dict:
    """Put focused images on the map. slcs: {"hh": SLC or path of its .npz, ...}, all from one product.
    Writes out_dir/map/ (web page, tiles, GeoTIFF: see mapping_export.py) and, with plots=True,
    out_dir/figures/map_*.png. `safe`: the Level-0 product, needed only for the SLCs focused
    before the orbit was saved with them. The web tiles go down to the pixels of the SLC, unless `zoom` sets
    the pixels of everything. Returns {"hh": mapping.Geocoded, ...}."""
    from . import mapping, mapping_viz
    from .mapping_export import write_map
    clock = _Clock()
    out_dir = Path(out_dir)
    fig = out_dir / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    for old in fig.glob("map_*.png"):
        old.unlink()
    done, flat, like = {}, None, None
    for key, s in slcs.items():
        s = s if isinstance(s, SLC) else SLC.load(s)
        radar = mapping.RadarGrid.from_slc(s, safe)
        first = not done
        if like is None or not like.radar.same_as(radar):
            bounds = mapping.map_bounds(radar, terrain)
            grid = mapping.choose_grid(s, bounds, zoom)
            relief = terrain or mapping.terrain_for_map(grid.bounds, height)
            clock(f"{key.upper()}: terrain {relief.source}, {relief.height.min():.0f} to {relief.height.max():.0f} m above the sea")
            like = None
        g = mapping.geocode_slc(s, relief, safe=safe, grid=grid, like=like)
        like = g
        lat = (grid.bounds[1] + grid.bounds[3]) / 2
        clock(f"{key.upper()}: on the map, {grid.shape[1]} x {grid.shape[0]} pixels of {grid.ground_step(lat):.1f} m "
              f"(zoom {grid.zoom}), {g.looks[0]} x {g.looks[1]} samples averaged")
        check = None
        if first:                                              # the explanations: for one image
            check = mapping.check_with_relief(g)
            if check is None:
                clock("position check: not enough relief here to compare the image with its terrain")
            elif not check.reliable:
                clock("position check: the image and its relief don't match clearly enough to tell (gentle relief, or an image "
                      "far from its place): look at the coast or the rivers on the map")
            else:
                clock(f"position check: the image and its relief agree best {check.east:+.0f} m east, {check.north:+.0f} m north "
                      "of where it is (0 = perfect; expect about one terrain pixel, 20 to 40 m)")
            if relief.height.size > 1 and np.ptp(relief.height) > 20:
                small = mapping.choose_grid(s, bounds, None, 6e6)          # enough to show the difference
                if small.zoom > grid.zoom:
                    small = grid
                flat = mapping.geocode_slc(s, mapping.Terrain.constant(0), safe=safe, grid=small)
        if plots:
            if first:
                _save(mapping_viz.plot_question(g, s), fig / "map_1_question.png")
                if flat is not None:
                    _save(mapping_viz.plot_table(g, flat), fig / "map_2_table.png")
                    same = flat if flat.grid == grid else mapping.geocode_slc(s, mapping.Terrain.constant(0), safe=safe, grid=grid)
                    _save(mapping_viz.plot_relief(g, same), fig / "map_3_relief.png")
                if check is not None:
                    _save(mapping_viz.plot_check(g, check), fig / "map_5_check.png")
                if zoom is None and mapping.detail_zoom(g, s) > grid.zoom:
                    _save(mapping_viz.plot_detail(g, s), fig / "map_6_detail.png")
            _save(mapping_viz.plot_result(g, s), fig / f"map_4_result_{key}.png", dpi=130)
        if zoom is None:
            fine = mapping.detail_zoom(g, s)
            step, best = grid.ground_step(lat) / 2 ** (fine - grid.zoom), min(mapping.ground_pixel(s))
            clock(f"{key.upper()}: to zoom in, tiles with pixels of {step:.1f} m (zoom {fine}); a radar sample is "
                  "{:.1f} m along the flight x {:.1f} m across".format(*mapping.ground_pixel(s)))
            if step > 1.05 * best:
                log.warning("  the image is too large to keep every detail on the map: focus a smaller area to see them")
        done[key] = g
        del s
    page = write_map(out_dir / "map", done, flat, slcs=slcs if zoom is None else None)
    clock(f"map: {page}")
    return done


def run_map_demo(ws, plots: bool = True) -> Path:
    """A simulated image of a real island (needs its terrain: internet), put on the map."""
    from .mapping_demo import simulate_place
    log.info("simulating a radar image of Ischia (Italy) from its real terrain...")
    slc, terrain, _ = simulate_place()
    out = ws.output_dir("S1X_DEMO_MAP")
    slc.save(out / "slc_hh.npz")
    map_product({"hh": slc}, out, terrain=terrain, plots=plots)
    return out


def interfere_products(ref, sec, out_dir, height: float | None = None, plots: bool = True, terrain=None, keep_ramp: bool = False):
    """Two focused images of the same place (SLC, or path of their .npz) -> their interferogram.
    Writes in out_dir: index.html (the viewer), ifg.npz, fringes.png, ifg.json, and with plots=True figures/ifg_*.png.
    `height`: same height everywhere, no terrain download."""
    from .features import atmosphere, atmosphere_viz, interferogram, interferogram_export, interferogram_viz
    from .mapping import map_bounds, terrain_for_map
    clock = _Clock()
    ref, sec = (s if isinstance(s, SLC) else SLC.load(s) for s in (ref, sec))
    out_dir = Path(out_dir)
    fig = out_dir / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    for old in fig.glob("ifg_*.png"):
        old.unlink()
    clock(f"first image: {ref!r}")
    clock(f"second image: {sec!r}")
    grids = interferogram.check_pair(ref, sec)
    terrain = terrain or terrain_for_map(map_bounds(grids[0]), height)
    clock(f"terrain {terrain.source}, {terrain.height.min():.0f} to {terrain.height.max():.0f} m above the sea")
    ifg = interferogram.make_interferogram(ref, sec, terrain, keep_ramp=keep_ramp, grids=grids, say=clock)
    trend = atmosphere.fit_height_trend(ifg, say=clock)
    corrected = None
    if trend:
        corrected = interferogram.goldstein(atmosphere.without_trend(ifg, trend, keep_ramp), ifg.coherence)
        ifg.meta["atmosphere"] = trend.to_dict()
    mapped = interferogram_export.on_the_map(ifg, grids[0], terrain, corrected)
    if plots:
        _save(interferogram_viz.plot_baselines(ifg), fig / "ifg_1_baselines.png")
        _save(interferogram_viz.plot_coregistration(ifg), fig / "ifg_2_coregistration.png")
        if ifg.offsets.seams:
            _save(interferogram_viz.plot_seams(ifg), fig / "ifg_2b_seams.png")
        _save(interferogram_viz.plot_why(ifg, ref, interferogram.aligner(ifg, grids, ref, sec)), fig / "ifg_3_why.png")
        _save(interferogram_viz.plot_flat_earth(ifg), fig / "ifg_4_flat_earth.png")
        _save(interferogram_viz.plot_relief(ifg), fig / "ifg_5_relief.png")
        _save(interferogram_viz.plot_coherence(ifg), fig / "ifg_6_coherence.png")
        _save(interferogram_viz.plot_result(ifg, mapped), fig / "ifg_7_result.png")
        if trend:
            _save(atmosphere_viz.plot_altitude(ifg, trend, corrected), fig / "ifg_8_altitude.png")
            _save(atmosphere_viz.plot_refraction(ifg, trend), fig / "ifg_9_refraction.png")
        clock(f"figures in {fig}")
    page = interferogram_export.export(ifg, out_dir, mapped, corrected)
    clock(f"done, to open in a browser: {page}")
    return ifg


def run_ifg_demo(ws, bn: float = 150.0, days: float = 12.0, plots: bool = True, mode: str = "sm", dn: float | None = None) -> Path:
    """`sarfocus ifg --demo`: two passes over Ischia (Stripmap) or Briancon (IW), simulated from the terrain. The first image is
    always the same, so several demos can be compared (other Bn, other Bt). dn: change of the refractivity of the air at sea level (atmosphere.py);
    None: 25 with some turbulence in the mountains of Briancon, no atmosphere over Ischia. Returns the folder of the interferogram."""
    from .features.pair_demo import BRIANCON, ISCHIA, demo_name, demo_terrain, simulate_pair
    mode = mode.upper()
    if mode not in ("SM", "IW"):
        raise ValueError(f"no simulated pair in {mode}: choose sm or iw")
    aoi, key = (ISCHIA, "hh") if mode == "SM" else (BRIANCON, "vv_iw1")
    ref_path = ws.outputs / demo_name(mode) / f"slc_{key}.npz"
    terrain = demo_terrain(aoi)
    first = SLC.load(ref_path) if ref_path.exists() else None
    if first is not None and first.meta.get("demo_terrain") != terrain.source:
        first = None                                 # made with (or without) the internet, unlike today
    log.info(f"simulating two {mode} passes over {aoi.name.split()[0]}, {bn:g} m and {days:g} days apart (about half a minute)...")
    dn = (25.0 if mode == "IW" else 0.0) if dn is None else dn
    if dn:
        log.info(f"with an atmosphere: on the second day, N is {dn:+g} higher at sea level, less and less with height, plus 3 mm of turbulence")
    ref, sec, terrain, _ = simulate_pair(bn, days, terrain=terrain, first=first, mode=mode, dn=dn, rough=0.003 if dn else 0.0)
    if first is None:
        ref.save(ref_path)
    path = sec.save(ws.outputs / sec.meta["product"] / f"slc_{key}.npz")
    out = ws.pair_dir(demo_name(mode), path.parent.name, key)
    interfere_products(ref, sec, out, terrain=terrain, plots=plots)
    return out


def find_ships(slcs, out_dir, safe=None, terrain=None, pfa: float = 1e-6, margin_m: float | None = None, plots: bool = True, truth=None) -> dict:
    """The ships of a focused image (SM, IW, EW): land masked with the terrain, CFAR, positions.

    slcs: an SLC, its file, or {"vv_iw1": SLC or file, "vv_iw2": ...}: the sub-swaths of one product in *one* polarisation, read one at
    a time. A ship seen in two of them is counted once.
    Writes out_dir/ships/ (index.html, ships.geojson) and, with plots=True, figures/ships_4, 7, 8, 9. truth: the simulated ships, for the
    figures. `safe`: see map_product. Returns {"ships", "positions" (lon, lat), "to_land_m", "ghosts", "sources", "too_large", "page"}."""
    from . import mapping
    from .features import coast, ships_viz
    from .features.ships import choose_looks, detect_ships
    from .features.ships_export import as_geojson, chip, write_ships
    clock = _Clock()
    slcs = slcs if isinstance(slcs, dict) else {"": slcs}
    peek = {k: s if isinstance(s, SLC) else SLC.peek(s) for k, s in slcs.items()}
    for key, s in peek.items():
        if s.meta.get("mode", "SM") not in ("SM", "IW", "EW"):
            raise ValueError(f"ships are searched in SM, IW and EW images, not in {s.meta['mode']}")
    if len({s.meta.get("polarisation") for s in peek.values()}) > 1:
        raise ValueError("choose one polarisation: the same ships are in both")
    out_dir = Path(out_dir)
    fig = out_dir / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    for old in fig.glob("ships_*.png"):
        old.unlink()
    radars = {k: mapping.RadarGrid.from_slc(s, safe) for k, s in peek.items()}
    each = np.array([mapping.map_bounds(r, terrain) for r in radars.values()])
    bounds = (*each[:, :2].min(axis=0).tolist(), *each[:, 2:].max(axis=0).tolist())
    terrain = terrain or mapping.terrain_for_map(bounds)
    grid = mapping.choose_grid(next(iter(peek.values())), bounds, None, 6e6) if plots else None
    rows, large, shown = [], [], None                          # rows: (ship, position, distance to land, picture, image, ghost)
    for key, s in slcs.items():
        name, tag = (f"{key.upper()}: ", f"_{key}") if len(slcs) > 1 else ("", "")
        s = s if isinstance(s, SLC) else SLC.load(s)
        radar = radars[key]
        mask = coast.land_mask(s, terrain, radar, coast.MARGIN_M if margin_m is None else margin_m)
        clock(f"{name}land: {100 * mask.land.mean():.0f} % of the image, {100 * (~mask.water).mean():.0f} % masked with the margin of {mask.margin_m:.0f} m")
        if not mask.water.any():
            if len(slcs) == 1:
                raise ValueError("there is no sea in this image: nothing to search")
            continue
        looks = choose_looks(s)
        d = detect_ships(s, pfa=pfa, looks=looks, water=mask.water_for([n // k for n, k in zip(s.shape, looks)], looks))
        clock(f"{name}sea: {looks[0]} x {looks[1]} pixels averaged are worth {d.law.enl:.1f} looks, waves nu = {d.law.nu:.1f}; threshold "
              f"{d.threshold:.1f} x the sea around, {d.tested * pfa:.1f} false pixels expected")
        found, too_large = coast.split_too_large(d.ships)
        large += [(v, coast.locate(radar, v.row, v.col), mask.distance_at(v.row, v.col), key or None) for v in too_large]
        ghosts = coast.find_ghosts(found, s.meta) if "v_eff_m_s" in s.meta else [None] * len(found)
        rows += [(v, coast.locate(radar, v.row, v.col), mask.distance_at(v.row, v.col), chip(d, v), key or None, found[g] if g is not None else None)
                 for v, g in zip(found, ghosts)]
        if plots:
            naive = detect_ships(s, pfa=pfa, looks=looks).ships if truth is not None else None
            _save(ships_viz.plot_tail(d), fig / f"ships_4_tail{tag}.png")
            _save(ships_viz.plot_land(d, mask, found, naive), fig / f"ships_7_land{tag}.png")
            g = mapping.geocode_slc(s, terrain, safe=safe, grid=grid)
            if shown is None:
                shown = g
            else:                                              # the sub-swaths side by side
                new = ~shown.inside & g.inside
                shown.power[new], shown.row[new] = g.power[new], g.row[new]
        del s, d
    if not rows and shown is None and plots:
        raise ValueError("there is no sea in these images: nothing to search")
    twice = coast.seen_twice([r[0] for r in rows], [r[1] for r in rows])
    if any(twice):
        clock(f"{sum(twice)} ships seen in two sub-swaths: counted once")
    rows = sorted((r for r, again in zip(rows, twice) if not again), key=lambda r: -r[0].contrast_db)
    ships, positions, far, chips, sources = ([r[k] for r in rows] for k in range(5))
    ghosts = [next((k for k, s in enumerate(ships) if s is r[5]), None) for r in rows]
    clock(f"{len(ships)} detections, {sum(v < 500 for v in far)} of them less than 500 m from land (check these first)"
          + (f", {sum(g is not None for g in ghosts)} perhaps ghosts of very bright ships" if any(g is not None for g in ghosts) else "")
          + (f"; {len(large)} bright groups longer than {coast.MAX_SHIP_M:.0f} m are not counted (dashed purple on the map): land that the terrain does not know?" if large else ""))
    for k, (s, (lon, lat), v, g) in enumerate(zip(ships[:20], positions, far, ghosts), 1):
        log.info(f"  {k:3d}: {lat:9.5f}, {lon:10.5f}   ~{s.length_m:4.0f} m   {s.contrast_db:5.1f} dB" + (f"   {v:.0f} m from land" if v < 500 else "")
                 + (f"   ghost of {g + 1}?" if g is not None else ""))
    if len(ships) > 20:
        log.info(f"  ... and {len(ships) - 20} more in ships.geojson")
    first = next(iter(peek.values())).meta
    page = write_ships(out_dir / "ships", as_geojson(ships, positions, far, ghosts, sources), chips, bounds,
                       f"{first.get('product', '')} {first.get('polarisation', '').upper()}",
                       as_geojson(*([r[k] for r in large] for k in range(3)), sources=[r[3] for r in large]))
    if plots:
        _save(ships_viz.plot_map(shown, positions, far, truth, ghosts), fig / "ships_8_map.png")
        _save(ships_viz.plot_chips(chips, ships, positions, far, ghosts), fig / "ships_9_chips.png")
    clock(f"map of the ships: {page}")
    return {"ships": ships, "positions": positions, "to_land_m": far, "ghosts": ghosts, "sources": sources, "too_large": [r[0] for r in large], "page": page}


def images_for_ships(out_dir, pol: str | None = None) -> dict:
    """The focused images of a product to search in: every sub-swath, in one polarisation. pol: "vv", "vv_iw2"; default: the cross one (VH, HV)
    in IW and EW, where the sea is darker, else the first."""
    have = {p.stem.removeprefix("slc_"): p for p in sorted(Path(out_dir).glob("slc_*.npz"))}
    if not have:
        raise FileNotFoundError(f"no focused image in {out_dir}: `sarfocus focus` first")
    pols = list(dict.fromkeys(k.split("_")[0] for k in have))
    if pol is None:
        pol = next((p for p in pols if p in ("vh", "hv") and any("_" in k for k in have)), pols[0])
    chosen = {k: p for k, p in have.items() if pol.lower() in (k, k.split("_")[0])}
    if not chosen:
        raise FileNotFoundError(f"no {pol.upper()} image in {out_dir}; there is {', '.join(have).upper()}")
    return chosen


def run_coast_demo(ws, pfa: float = 1e-6, plots: bool = True) -> Path:
    """`sarfocus ships --demo coast`: eight ships around Ischia, drawn from its real terrain (needs internet)."""
    from .features.ships import score
    from .features.ships_demo import simulate_coast
    log.info("simulating a radar image of Ischia (Italy) from its real terrain, with ships around it...")
    slc, terrain, truth = simulate_coast()
    out = ws.output_dir("S1X_DEMO_COAST")
    map_product({"hh": slc}, out, terrain=terrain, plots=False)
    found = find_ships(slc, out, terrain=terrain, pfa=pfa, plots=plots, truth=truth)
    r = score(found["ships"], truth, slc)
    log.info(f"simulated ships found: {len(r['found'])} of {len(truth)}, false alarms: {len(r['false'])}")
    return out


def run_ships_demo(ws, pfa: float = 1e-6, wind_db: float | None = None, plots: bool = True) -> Path:
    """`sarfocus ships --demo`: a simulated sea with known ships -> ships.json and figures/ships_*.png. Returns the folder."""
    from .features import ships_demo, ships_viz
    from .features.ships import detect_ships, score
    clock = _Clock()
    out = ws.output_dir("S1X_DEMO_SHIPS")
    for old in (out / "figures").glob("ships_*.png"):
        old.unlink()
    slc, truth = ships_demo.simulate_sea(wind_db=ships_demo.WIND_DB if wind_db is None else wind_db)
    clock(f"simulated sea: {slc.shape[0]} x {slc.shape[1]} samples, {len(truth)} ships")
    d = detect_ships(slc, pfa=pfa)
    clock(f"speckle: {d.looks[0] * d.looks[1]} pixels averaged are worth {d.law.enl:.1f} looks; waves: nu = {d.law.nu:.1f}")
    clock(f"threshold: {d.threshold:.1f} x the sea around ({10 * np.log10(d.threshold):.1f} dB), for {pfa:g} false alarm per pixel, "
          f"{d.tested * pfa:.1f} expected in the image")
    r = score(d.ships, truth, slc)
    log.info("  true length   sea      measured   contrast")
    for k, s in enumerate(truth):
        f = d.ships[r["found"][k]] if k in r["found"] else None
        log.info(f"  {s['length_m']:8d} m  {s['sea_db']:4.0f} dB   " + (f"{f.length_m:6.0f} m   {f.contrast_db:5.1f} dB" if f else "  missed"))
    clock(f"ships found: {len(r['found'])} of {len(truth)}, false alarms: {len(r['false'])}")
    (out / "ships.json").write_text(json.dumps({
        "pfa": pfa, "threshold": d.threshold, "looks": list(d.looks), "equivalent_looks": d.law.enl,
        "nu": d.law.nu if np.isfinite(d.law.nu) else None, "ships": [vars(s) for s in d.ships],
        "simulated_ships": [{**s, "found_as": r["found"].get(k)} for k, s in enumerate(truth)], "false_alarms": r["false"]}, indent=1))
    if plots:
        fig = out / "figures"
        _save(ships_viz.plot_sea(d, truth), fig / "ships_1_sea.png")
        _save(ships_viz.plot_fixed(d, truth), fig / "ships_2_fixed.png")
        _save(ships_viz.plot_windows(d, truth), fig / "ships_3_windows.png")
        _save(ships_viz.plot_tail(d), fig / "ships_4_tail.png")
        _save(ships_viz.plot_grouping(d, truth), fig / "ships_5_grouping.png")
        _save(ships_viz.plot_score(d, truth), fig / "ships_6_score.png")
        clock("figures done")
    return out


def run_demo(ws, mode: str = "sm", size: int = 4096, clutter: int = 400, bursts: int = 2, plots: bool = True) -> Path:
    """Write a synthetic product of the given mode in ws.data (once), decode it, focus it.
    Returns the output folder."""
    from .demo import write_demo_product
    from .stripmap.simulate import write_fake_product
    mode = mode.upper()
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode}: {', '.join(MODES)}")
    safe = ws.data / ("S1X_DEMO_RAW.SAFE" if mode == "SM" else f"S1X_DEMO_{mode}_RAW.SAFE")
    if not (safe / "complete").exists() and not (mode == "SM" and any(safe.glob("*.dat"))):
        log.info(f"writing a synthetic {MODES[mode].name} product (about a minute, only the first time)...")
        if mode == "SM":
            write_fake_product(safe, n_az=size, n_rg=max(3 * size // 4, 2048), n_clutter=clutter)
        else:
            write_demo_product(safe, mode, bursts=bursts)
        (safe / "complete").touch()                  # not there if the writing was interrupted
    out = ws.output_dir(safe)
    decode_product(safe, count=size, fig_dir=out / "figures", plots=plots)
    slcs = focus_product(safe, count=size, out_dir=out, plots=plots, bursts=bursts)
    if plots:
        key = next(iter(slcs))
        plot_slc_file(slcs[key], out / "figures" / f"slc_{key}_quicklook.png")
    return out


# What each figure shows, for the gallery of the app: (start of the file name, caption)
CAPTIONS = [
    ("l0_0", "The beams take turns: bursts found in the packet headers"),
    ("l0_1", "Every packet header against time"),
    ("l0_2", "One packet opened up"),
    ("l0_3", "On-board compression: it already sees the scene"),
    ("l0_4", "Raw echoes: unfocused"),
    ("l0_5", "Spectra: chirp in range, antenna in azimuth"),
    ("l0_6", "The transmitted chirp, rebuilt"),
    ("l0_7", "First range compression"),
    ("focus_0_aoi", "Step 0: your area in radar coordinates (SAR-coding)"),
    ("focus_0", "Step 0: how the acquisition is organised"),
    ("focus_1", "Step 1: the orbit"),
    ("focus_2", "Step 1: geometry and velocities"),
    ("focus_3_doppler", "Step 3: Doppler centroid, where the beam points"),
    ("focus_3_steering", "Step 3: the beam rotates, its Doppler sweeps several PRFs"),
    ("focus_4_pipeline", "All the steps at a glance"),
    ("focus_4_unfolding", "Steps 4 and 7: unfolding the Doppler, then the time"),
    ("focus_5_target", "One bright point through every step"),
    ("focus_5_burst", "One burst through every step"),
    ("focus_6_impulse", "How sharp is a point?"),
    ("focus_6_target", "One bright point: migration, focus, sharpness"),
    ("focus_7_slc", "The focused image, amplitude and phase"),
    ("focus_7_stitching", "Step 8: from bursts to a continuous strip"),
    ("focus_8_merged", "Step 9: the sub-swaths side by side"),
    ("focus_8_dual", "Two polarisations, colour composite"),
    ("focus_9_aoi", "Your area in the focused image, and a zoom at full resolution"),
    ("focus_9_dual", "Two polarisations, colour composite"),
    ("focus_9_vignettes", "The vignettes and their swell spectrum"),
    ("map_1", "On the map, 1: where is each place in the radar image?"),
    ("map_2", "On the map, 2: the table, line and column to read for each pixel"),
    ("map_3", "On the map, 3: without and with the terrain"),
    ("map_4", "On the map, 4: before, after, and what the relief hides"),
    ("map_5", "On the map, 5: is it in the right place?"),
    ("map_6", "On the map, 6: what do we gain by zooming in?"),
    ("ifg_1", "Interferogram, 1: Bn and Bt, how far apart were the two passes?"),
    ("ifg_2b", "Interferogram, 2b: IW, are the bursts aligned to 1/1000 line?"),
    ("ifg_2", "Interferogram, 2: do both images show the same ground in each pixel?"),
    ("ifg_3", "Interferogram, 3: one phase is noise, the difference of two is not"),
    ("ifg_4", "Interferogram, 4: removing the fringes of a flat earth"),
    ("ifg_5", "Interferogram, 5: are the fringes really the relief?"),
    ("ifg_6", "Interferogram, 6: where can the phase be trusted?"),
    ("ifg_7", "Interferogram, 7: the result, north up"),
    ("ifg_8", "Atmosphere, 1: does the phase follow the altitude? Before and after"),
    ("ifg_9", "Atmosphere, 2: how the refractive index changed with height"),
    ("ships_1", "Ships, 1: can you see them?"),
    ("ships_2", "Ships, 2: why not one threshold for the whole image?"),
    ("ships_3", "Ships, 3: where is the sea measured?"),
    ("ships_4", "Ships, 4: where to put the threshold?"),
    ("ships_5", "Ships, 5: from bright pixels to a ship"),
    ("ships_6", "Ships, 6: found, missed, false alarms"),
    ("ships_7", "Ships, 7: where is the land in the radar image?"),
    ("ships_8", "Ships, 8: where are they on the map?"),
    ("ships_9", "Ships, 9: do they look like ships?"),
    ("compare_0", "Our image against ESA's: every test at a glance"),
    ("compare_1", "Against ESA's: is every pixel in the right place?"),
    ("compare_2", "Against ESA's: coherence and phase difference"),
    ("compare_3", "Against ESA's: down to the single pixel"),
    ("compare_4", "Against ESA's: the difference between the two filters"),
    ("compare_5", "Against ESA's: how sharp is a point?"),
    ("compare_6", "Against ESA's: orbit and Doppler centroid"),
    ("slc_", "Quick look of the SLC: amplitude and phase"),
]


def caption(filename: str) -> str:
    return next((c for start, c in CAPTIONS if filename.startswith(start)), filename)


def plot_slc_file(slc: SLC, path, looks=None):
    """A quick look of a saved SLC: multilooked amplitude (dB) on a ~ground grid,
    and the full-resolution phase of a crop. looks=None picks ~square ground pixels."""
    if looks is None:
        looks = (max(1, int(round(1 / slc.ground_aspect()))), 1)
    ml = slc.multilook(*looks)
    db = ml.intensity_db()
    vmin, vmax = np.percentile(db, [2, 99.7])
    asp = ml.ground_aspect()
    h_over_w = db.shape[0] * asp / db.shape[1]
    w_img = float(np.clip(7 / h_over_w, 3, 16))
    f, ax = plt.subplots(1, 2, figsize=(w_img + 6, 7.5), width_ratios=[w_img, 5], constrained_layout=True)
    ax[0].imshow(db, cmap="gray", vmin=max(vmin, vmax - 40), vmax=vmax, aspect=asp, interpolation="nearest")
    ax[0].set(title=f"{slc!r}\namplitude, {looks[0]}x{looks[1]} looks [dB], ~ground geometry",
              xlabel="range pixel", ylabel="azimuth line")
    c0, c1 = slc.shape[0] // 2, slc.shape[1] // 2
    crop = slc.data[max(0, c0 - 150):c0 + 150, max(0, c1 - 150):c1 + 150]
    im = ax[1].imshow(np.angle(crop), cmap=PHASE_CMAP, vmin=-np.pi, vmax=np.pi, interpolation="nearest")
    ax[1].set(title="phase of a 300 x 300 crop (full resolution)\nlooks random: speckle, see interferograms next")
    f.colorbar(im, ax=ax[1], shrink=0.6, label="rad")
    _save(f, path)
    return path
