"""The whole chain as two functions, used by the `sarfocus` command and the examples.

    raw  = decode_product(safe, pol="hh", count=4096, fig_dir=...)          # step 0: Level-0 -> echoes
    slcs = focus_product(safe, pols=["hh", "hv"], count=8192, out_dir=...)  # steps 1-6: echoes -> SLC

Both log each step with its elapsed time and, when plots=True, save one figure
per step (the pedagogic part). With plots=False they only compute and save.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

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
                  out_dir=None, plots: bool = True, swaths=None, bursts: int | None = 3) -> dict[str, SLC]:
    """Focus a Level-0 product of any mode; the mode is read in the packets.

        SM       one block of `count` echoes                 -> {"hh": SLC, ...}
        IW, EW   `bursts` bursts of each sub-swath in
                 `swaths` (default: all of them)             -> {"vv_iw1": SLC, "vv_iw2": SLC, ...}
        WV       `bursts` vignettes of each beam             -> {"vv_wv1_000": SLC, ...}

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
    mode = product_mode(product)
    clock(f"{product!r}, mode {mode} ({MODES[mode].name})")
    windows = dict(range_window=range_window, azimuth_window=azimuth_window)
    if mode in ("IW", "EW"):
        from .tops.process import focus_tops
        slcs = focus_tops(product, pols, manifest, clock, swaths, bursts, out_dir=out_dir, fig=fig, **windows)
    elif mode == "WV":
        from .wave import focus_wave
        slcs = focus_wave(product, pols, manifest, clock, swaths, bursts, out_dir=out_dir, fig=fig, **windows)
    else:
        slcs = focus_stripmap(product, pols, manifest, clock, first, count, out_dir=out_dir, fig=fig, **windows)
    clock("done" + (f". Figures in {fig}" if fig else ""))
    return slcs


def focus_stripmap(product: Level0Product, pols, manifest: dict, clock, first=None, count: int = 8192,
                   range_window="hamming", azimuth_window="hamming", out_dir=None, fig=None,
                   packet_index=None, suffix: str = "", extra_meta: dict | None = None) -> dict[str, SLC]:
    """The Range-Doppler Algorithm on one block of echoes: `count` echoes from `first`, or the
    packets in `packet_index` (a Wave vignette). `suffix` is added to the names of the SLCs."""
    from . import viz as base_viz
    from .params import RadarParams
    from .stripmap import doppler, orbit, rda
    from .stripmap import viz

    # ---------------------------------------------------------------- step 1: orbit
    l0 = product.open(pols[0])
    pvt = orbit.decode_pvt(l0.headers)
    orb = orbit.Orbit.from_pvt(pvt)
    clock(f"orbit: {pvt['t'].size} PVT records, packet time - PVT time offset at start: "
          f"{l0.headers['time_s'][0] - pvt['t'][0]:.2f} s")
    if packet_index is None:
        first, count = _block(l0.echo_index().size, first, count)
    else:
        first, count = int(np.searchsorted(l0.echo_index(), packet_index[0])), len(packet_index)

    slcs, ql_final = {}, {}
    for k, pol in enumerate(pols):
        if k > 0:
            l0 = product.open(pol)
        clock(f"{pol.upper()}: decoding echoes {first}..{first + count - 1}")
        raw = l0.read_echoes(first=first, count=count, packet_index=packet_index)
        h = raw.headers
        prf, fs = float(np.median(h["prf_hz"])), raw.params.fs
        ranges = raw.range_axis()
        t_rows = raw.azimuth_time()
        lam = C_LIGHT / FC
        clock(f"{pol.upper()}: raw matrix {raw.data.shape}, {raw.data.nbytes / 1e9:.2f} GB")

        if k == 0:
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

        if k == 0:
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
                ti, tj = rda.brightest_point(rc, margin_rows=n_ap, margin_cols=128)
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
                bi, bj = rda.brightest_point(slc[valid], 0, 64)
                p_irf = RadarParams(fc=FC, bandwidth=float(np.median(h["bandwidth_hz"])), fs=fs, prf=prf,
                                    v_eff=float(np.median(geo.v_ground)), antenna_length=12.3)
                _save(base_viz.plot_impulse_response(
                    slc[valid][max(0, bi - 64):bi + 64, max(0, bj - 64):bj + 64], p_irf),
                    fig / "focus_6_impulse_response.png", dpi=120)

        # ------------------------------------------------------------ the SLC + its metadata
        s = slc[valid].copy()
        del slc
        v_ground = float(np.median(geo.v_ground))
        inc = np.interp(r_valid, geo.slant_range, geo.incidence_deg)
        meta = {
            "product": product.path.name, "mode": l0.mode, "polarisation": pol, "wavelength_m": lam, "prf_hz": prf, "fs_hz": fs,
            "r_first_m": float(ranges[0]), "range_pixel_m": g.range_pixel, "azimuth_pixel_m": v_ground / prf,
            "incidence_deg": [float(inc[0]), float(inc[-1])],
            "first_echo": first + valid.start, "azimuth_time_s": float(h["time_s"][valid.start]),
            "doppler_centroid_hz": [float(np.min(g.fdc)), float(np.max(g.fdc))],
            "v_eff_m_s": [float(geo.v_eff.min()), float(geo.v_eff.max())],
            "range_window": range_window, "azimuth_window": azimuth_window, "looks": [1, 1],
            **manifest, **(extra_meta or {}),
        }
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
            pc = s[c0 - 150:c0 + 150, c1 - 150:c1 + 150]
            _save(viz.plot_slc(ql_final[pol], extent_km, pc,
                               [r_valid[c1 - 150] / 1e3, r_valid[c1 + 150] / 1e3, t_rows[valid.start + c0 + 150],
                                t_rows[valid.start + c0 - 150]], f"{pol.upper()} SLC"),
                  fig / f"focus_7_slc_{pol}.png")
        del s

    if fig and {"hh", "hv"} <= set(ql_final):
        _save(viz.plot_dual_pol(ql_final, extent_km), fig / "focus_8_dual_pol.png")
    elif fig and {"vv", "vh"} <= set(ql_final):
        _save(viz.plot_dual_pol({"hh": ql_final["vv"], "hv": ql_final["vh"]}, extent_km),
              fig / "focus_8_dual_pol.png")
    return slcs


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
    ("focus_9_dual", "Two polarisations, colour composite"),
    ("focus_9_vignettes", "The vignettes and their swell spectrum"),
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
    im = ax[1].imshow(np.angle(crop), cmap="twilight", vmin=-np.pi, vmax=np.pi, interpolation="nearest")
    ax[1].set(title="phase of a 300 x 300 crop (full resolution)\nlooks random: speckle, see interferograms next")
    f.colorbar(im, ax=ax[1], shrink=0.6, label="rad")
    _save(f, path)
    return path
