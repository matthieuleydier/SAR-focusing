"""IW and EW: from the packets to one SLC per sub-swath.

    step 0   cut the acquisition into bursts (level0/bursts.py)
    step 1   orbit -> effective velocity, for each burst
    step 2   remove the constant offset of the receiver (`remove_offset`), then range compression, as in Stripmap
    step 3   beam rotation: Doppler ramp, nominal and measured (steering.py)
    step 4-7 unfold the Doppler, RCMC, azimuth compression, unfold the time (focus.py)
    step 8   stitching: all bursts are computed on the same grid of lines, so each
             burst only has to fill its own lines, up to the middle of the overlap
             with its neighbour
    step 9   merged view of the sub-swaths, in ground range
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..level0 import Level0Product, replica_chirp
from ..level0.bursts import Burst, burst_times, pulse_rows, select_bursts
from ..level0.constants import C_LIGHT, FC
from ..features.strips import burst_doppler
from ..modes import MODES
from ..slc import SLC
from ..stripmap import doppler, orbit, rda
from . import focus, steering

log = logging.getLogger("sarfocus")

# The orbit is fitted by a hyperbola over this half duration. Longer than in Stripmap: a
# target can be seen up to ~1.6 s before or after its closest approach.
HALF_APERTURE_S = 1.6

# Weighting across the processed beam (Hamming coefficient; ESA uses 0.70 to 0.75 in IW)
TAPERS = {"hamming": 0.75, "none": 1.0, None: 1.0}


@dataclass
class PreparedBurst:
    burst: Burst
    geo: orbit.Geometry
    geom: focus.BurstGeometry
    check: steering.SteeringCheck
    line0: int                    # its reference line in the common grid
    lines: tuple[int, int] = (0, 0)       # first and last+1 line it fills, common grid
    every: tuple[int, int] = (0, 0)       # the same, with the lines given to its neighbours by `share_lines`

    def valid_lines(self) -> tuple[int, int]:
        ln = self.geom.lines()
        return (self.line0 + int(ln[0]), self.line0 + int(ln[-1]) + 1) if ln.size else (self.line0, self.line0)


def remove_offset(data: np.ndarray, rows=slice(None)) -> complex:
    """Subtract from a burst, in place, the mean of its samples: the small constant that the receiver adds to every
    sample (I/Q offset). rows: the pulses really received, the others stay empty. Returns the offset.

    Without this, faint bright bands cross the whole swath, about 3 per burst. The same value at every pulse is a signal
    with a Doppler of 0, known modulo the PRF. The beam rotates, so the Doppler it looks at runs over 3 to 4 PRF during a
    burst: each time it meets a multiple of the PRF, the constant is focused as if it came from the ground. In the
    image, where the Doppler runs with the slope kt, the bands are PRF / kt apart: ~1.0 s = ~7 km in IW1 and IW2.
    A constant of 13 % of the noise is enough for +1.4 dB on a dark sea (simulated). Land is too bright to show it.

    Echoes have a random phase, so their own mean is almost 0 and nothing of the ground is lost.
    Stripmap does not go through here: a fixed beam would spread this constant everywhere, without bands."""
    offset = complex(data[rows].mean(dtype=np.complex128))
    data[rows] -= np.complex64(offset)
    return offset


def read_burst(l0, burst: Burst, range_window="hamming"):
    """Decode one burst, remove its offset and compress it in range. Missing pulses become empty rows.
    Returns (raw, range-compressed matrix, time of the first pulse, duration of a PRI)."""
    raw = l0.read_echoes(packet_index=burst.packets)
    rows = pulse_rows(l0.headers, burst)
    if rows[-1] + 1 != rows.size:
        full = np.zeros((rows[-1] + 1, raw.data.shape[1]), np.complex64)
        full[rows] = raw.data
        raw.data = full
    raw.extra["offset"] = remove_offset(raw.data, rows)
    raw.extra["rms"] = float(np.sqrt(np.mean(np.abs(raw.data[rows]) ** 2)))
    rc = rda.range_compress(raw.data, replica_chirp(raw.headers, 0), range_window)
    return raw, rc, float(burst_times(l0.headers, burst)[0])


def prepare_burst(burst: Burst, raw, rc, t_first: float, orb, pvt, line_step: float, t_grid: float,
                  ks: float | None = None) -> PreparedBurst:
    """Steps 1 and 3 for one burst: velocities, Doppler ramp, Doppler centroid."""
    n_az, n_rg = rc.shape
    prf, fs = 1 / burst.pri, raw.params.fs
    lam = C_LIGHT / FC
    r = raw.range_axis()[:n_rg]
    t_mid = t_first + (n_az - 1) / 2 / prf
    line0 = int(round((t_mid - t_grid) / line_step))
    t_ref = t_grid + line0 * line_step                         # t = 0 of the burst, on the common grid
    geo = orbit.effective_velocity(orb, orbit.usable_time(pvt, t_mid, log), np.linspace(r[0], r[-1], 9),
                                   half_aperture_s=HALF_APERTURE_S)
    ks_nominal = steering.steering_doppler_rate(steering.nominal_steering(burst.swath), geo.v_sat, lam)
    t = t_first - t_ref + np.arange(n_az) / prf
    check = steering.measure_steering(rc, t, prf, ks_nominal)
    if ks is None:
        ks, ok = steering.choose_ks(check)
        if not ok:
            log.warning(f"  {burst.swath}: the measured beam rotation differs from the nominal one by "
                        f"{100 * check.error:+.0f} %, using the measured one")
    # Doppler centroid across the swath, on the burst made "still" by the deramping
    flat = steering.balance_columns(steering.deramp(rc, t, ks))
    cols, fb = doppler.accc(flat, prf, n_blocks=16)
    fdc, _ = doppler.fit_doppler(cols, fb, n_rg, degree=1)
    g = focus.BurstGeometry(prf=prf, fs=fs, wavelength=lam, r_first=float(r[0]), range_pixel=C_LIGHT / (2 * fs),
                            n_az=n_az, t_first=float(t[0]), v_eff=geo.v_eff_at(r), fdc=fdc, ks=ks,
                            line_step=line_step)
    return PreparedBurst(burst, geo, g, check, line0)


def share_lines(prepared: list[PreparedBurst], max_gap: int = 200) -> list[int]:
    """Step 8: give each burst the lines it will fill. Two consecutive bursts of a sub-swath
    see the same ground for a while: they are cut in the middle of that overlap.
    Returns the overlap, in lines, between consecutive bursts (negative = a gap)."""
    overlaps = []
    for p in prepared:
        p.lines = p.every = p.valid_lines()
    for a, b in zip(prepared[:-1], prepared[1:]):
        end, start = a.lines[1], b.lines[0]
        overlaps.append(end - start)
        if start - end < max_gap:
            cut = (end + start) // 2
            a.lines, b.lines = (a.lines[0], cut), (cut, b.lines[1])
    return overlaps


def bursts_for_window(l0, window, swaths=None) -> list[Burst]:
    """The complete bursts that see a geocode.RadarWindow. When one sub-swath contains the
    whole range of the area, the overlapping neighbours are left out."""
    from ..geocode import acquisition_boxes
    bursts = select_bursts(l0.bursts(), swaths)
    boxes = {(b.name, b.number): b for b in acquisition_boxes(l0)}
    seen = [b for b in bursts if (b.swath, b.number) in boxes and boxes[b.swath, b.number].overlap(window) > 0]
    whole = {b.swath for b in seen if boxes[b.swath, b.number].r0 <= window.r0 and boxes[b.swath, b.number].r1 >= window.r1}
    return [b for b in seen if not whole or b.swath == min(whole)]


def focus_tops(product: Level0Product, pols, manifest: dict, clock, swaths=None, bursts: int | None = 3,
               range_window="hamming", azimuth_window="hamming", out_dir=None, fig: Path | None = None,
               window=None) -> dict:
    """Focus an IW or EW product. Returns {"vv_iw1": SLC, ...}, one per polarisation and sub-swath.
    `window` (a geocode.RadarWindow): only the bursts, lines and columns of this area."""
    from ..geocode import geolocation_grid, tx_delay
    from ..stripmap import viz as sviz
    from . import viz

    if azimuth_window not in TAPERS:
        raise ValueError(f"azimuth window for IW / EW: {[k for k in TAPERS if k]}, not {azimuth_window!r}")
    taper = TAPERS[azimuth_window]
    save = viz.save_figure
    l0 = product.open(pols[0])
    mode = MODES[l0.mode]
    every = l0.bursts()
    chosen = select_bursts(every, swaths, bursts) if window is None else bursts_for_window(l0, window, swaths)
    if not chosen:
        raise ValueError(f"no complete burst found in {product.path.name}"
                         + (f" over {window.name!r}" if window else ""))
    names = sorted({b.swath for b in chosen})
    clock(f"{mode.key}: {len(every)} bursts in the file, focusing {len(chosen)} "
          f"({', '.join(f'{sum(b.swath == n for b in chosen)} x {n}' for n in names)}) in {len(pols)} polarisation(s)")
    pvt = orbit.decode_pvt(l0.headers)
    orb = orbit.Orbit.from_pvt(pvt)
    clock(f"orbit: {pvt['t'].size} PVT records")
    step = mode.azimuth_step_s
    # a grid counted from the first burst of the file: the same lines whatever part is focused
    t_grid = every[0].t_start + round((chosen[0].t_start - every[0].t_start) / step) * step
    demo_swath = names[0]                                     # the sub-swath followed in the figures

    slcs, views = {}, {}
    prepared_all: dict[str, list[PreparedBurst]] = {}
    for ip, pol in enumerate(pols):
        if ip:
            l0 = product.open(pol)
            chosen = select_bursts(l0.bursts(), swaths, bursts) if window is None \
                else bursts_for_window(l0, window, swaths)
        for name in names:
            mine = [b for b in chosen if b.swath == name]
            tag = f"{pol.upper()} {name}"
            # ---- first pass: where does the beam point, which lines does each burst cover?
            if ip == 0:
                prepared, ks = [], None
                for b in mine:
                    raw, rc, t_first = read_burst(l0, b, range_window)
                    prepared.append(prepare_burst(b, raw, rc, t_first, orb, pvt, step, t_grid, ks))
                    ks = prepared[0].geom.ks
                # f_dc changes slowly along the orbit but its estimate depends on the scene:
                # the median over the bursts is safer
                fdc = np.median([np.interp(prepared[0].geom.ranges(), p.geom.ranges(), p.geom.fdc)
                                 for p in prepared], axis=0)
                for p in prepared:
                    p.geom.fdc = np.interp(p.geom.ranges(), prepared[0].geom.ranges(), fdc)
                overlaps = share_lines(prepared)
                if window is not None:                         # only the lines of the area
                    a, b = int(np.ceil((window.t0 - t_grid) / step)), int(np.floor((window.t1 - t_grid) / step)) + 1
                    for p in prepared:
                        p.lines = max(a, p.lines[0]), min(b, p.lines[1])
                        p.every = max(a, p.every[0]), min(b, p.every[1])
                    prepared = [p for p in prepared if p.lines[1] - p.lines[0] > 1]
                    if not prepared:
                        clock(f"{tag}: no complete line over the area, skipped")
                        continue
                prepared_all[name] = prepared
                g, c = prepared[0].geom, prepared[0].check
                clock(f"{tag}: beam Doppler sweeps {abs(g.ks) * g.duration:.0f} Hz per burst = "
                      f"{abs(g.ks) * g.duration / g.prf:.1f} x PRF (measured rotation: {100 * c.error:+.1f} % from "
                      f"nominal), f_dc {np.median(g.fdc):.0f} Hz")
                if overlaps:
                    clock(f"{tag}: consecutive bursts overlap by {min(overlaps)}..{max(overlaps)} lines")
                    if min(overlaps) < 0:
                        log.warning(f"  {tag}: a few lines between bursts are only partly illuminated")
            if name not in prepared_all:
                continue
            prepared = prepared_all[name]
            if window is not None:
                kept = {p.burst.number for p in prepared}
                mine = [b for b in mine if b.number in kept]
            if [p.burst.n_echoes for p in prepared] != [b.n_echoes for b in mine]:
                log.warning(f"  {tag}: not the same echoes as in {pols[0].upper()}, geometry reused anyway")

            # ---- second pass: focus each burst on its own lines
            first_line, last_line = prepared[0].lines[0], prepared[-1].lines[1]
            # the last columns are lost: the far part of their migration is outside the window
            n_rg = max(1, min(p.geom.v_eff.size - focus.column_margin(p.geom) for p in prepared))
            col0 = 0
            if window is not None:                             # only the columns of the area
                g = prepared[0].geom
                col0 = max(0, int(np.floor((window.r0 - g.r_first) / g.range_pixel)))
                n_rg = min(n_rg, int(np.ceil((window.r1 - g.r_first) / g.range_pixel)) + 1) - col0
                if n_rg < 2:
                    clock(f"{tag}: the area is outside the image, skipped")
                    del prepared_all[name]
                    continue
            image = np.zeros((last_line - first_line, n_rg), np.complex64)
            extra, offsets, rms = {}, [], []
            for k, (p, b) in enumerate(zip(prepared, mine)):
                raw, rc, _ = read_burst(l0, b, range_window)
                offsets.append(raw.extra["offset"])
                rms.append(raw.extra["rms"])
                if rc.shape[0] != p.geom.n_az:                 # a pulse more or less than in the first pol
                    fixed = np.zeros((p.geom.n_az, rc.shape[1]), np.complex64)
                    n = min(rc.shape[0], p.geom.n_az)
                    fixed[:n] = rc[:n]
                    rc = fixed
                # the lines shared with a neighbour are focused too: they align the images of an interferogram
                start, stop = min(p.every[0], p.lines[0]), max(p.every[1], p.lines[1])
                lines = np.arange(start, stop) - p.line0
                r_first = raw.range_axis()[0]
                shift = int(round((r_first - prepared[0].geom.r_first) / p.geom.range_pixel))
                # columns of the output that this burst has: the listening window can move (SWST)
                lo, hi = max(col0, shift), min(col0 + n_rg, shift + rc.shape[1])
                whole = np.zeros((lines.size, n_rg), np.complex64)
                whole[:, lo - col0:hi - col0] = focus.focus_burst(rc, p.geom, lines, taper, slice(lo - shift, hi - shift))
                a, z = p.lines[0] - start, p.lines[1] - start
                image[p.lines[0] - first_line:p.lines[1] - first_line] = whole[a:z]
                for side, part in (("before", whole[:a]), ("after", whole[z:])):
                    if part.shape[0]:
                        extra[f"burst_{k}_{side}"] = part.copy()
                clock(f"{tag}: burst {b.number} focused, {b.n_echoes} pulses -> {z - a} lines"
                      + (f" (+ {lines.size - z + a} shared with its neighbours)" if lines.size > z - a else ""))
                if fig and ip == 0 and name == demo_swath and p is prepared[len(prepared) // 2]:
                    _burst_figures(viz, save, fig, raw, rc, p, taper, clock, slice(lo - shift, hi - shift))

            offset = complex(np.mean(offsets))
            clock(f"{tag}: constant offset of the receiver removed: {offset.real:+.3f} {offset.imag:+.3f}j, "
                  f"{100 * abs(offset) / np.median(rms):.1f} % of the echoes")
            slc = _make_slc(image, prepared, product, manifest, mode, pol, name, range_window, azimuth_window,
                            t_grid + first_line * step, col0)
            slc.extra = extra
            slc.meta["raw_offset_removed"] = [offset.real, offset.imag]
            slc.meta["orbit"] = orbit.pvt_to_meta(pvt)
            slc.meta["range_bandwidth_hz"] = float(np.median(l0.headers["bandwidth_hz"][mine[0].packets]))
            slc.meta["tx_delay_s"] = tx_delay(l0.headers, mine[0].packets)
            if window is not None:
                slc.meta["aoi"] = window.meta()
            slc.meta["geolocation_grid"] = geolocation_grid(orb, slc.meta, slc.shape, window.height if window else 0.0)
            slcs[f"{pol}_{name.lower()}"] = slc
            views.setdefault(pol, {})[name] = viz.ground_view(slc, prepared[len(prepared) // 2].geo, orb)
            if out_dir:
                path = slc.save(Path(out_dir) / f"slc_{pol}_{name.lower()}.npz")
                clock(f"{tag}: SLC {slc.shape} saved to {path}")

    if not slcs:
        raise ValueError(f"{window.name!r} is at the very edge of this acquisition: nothing can be fully focused")
    if fig:
        demo_swath = demo_swath if demo_swath in prepared_all else next(iter(prepared_all))
        mid = prepared_all[demo_swath][len(prepared_all[demo_swath]) // 2]
        save(viz.plot_scan(mode, every, chosen, prepared_all, orb), fig / "focus_0_scan.png")
        save(sviz.plot_orbit(orb, pvt, np.array([chosen[0].t_start, chosen[-1].t_stop]), mid.geo),
             fig / "focus_1_orbit.png")
        save(viz.plot_mode_geometry(prepared_all), fig / "focus_2_geometry.png")
        save(viz.plot_steering({n: p[len(p) // 2] for n, p in prepared_all.items()}), fig / "focus_3_steering.png")
        for pol in pols:
            save(viz.plot_stitching(slcs[f"{pol}_{demo_swath.lower()}"], prepared_all[demo_swath], pol),
                 fig / f"focus_7_stitching_{pol}.png")
            save(viz.plot_merged(views[pol], mode, pol), fig / f"focus_8_merged_{pol}.png")
        if len(pols) == 2:
            save(viz.plot_dual_pol(views, pols, mode), fig / "focus_9_dual_pol.png")
    return slcs


def _burst_figures(viz, save, fig, raw, rc, p: PreparedBurst, taper, clock, area: slice):
    """The two figures that follow one burst through every step."""
    g = p.geom
    lines = g.lines()
    if area.stop - area.start < rc.shape[1] // 2:                  # follow a point of the area
        col = area.start + rda.brightest_point(rc[:, area])[1]
    else:
        _, col = rda.brightest_point(rc, 0, min(64, rc.shape[1] // 8))
    a = int(np.clip(col - 128, 0, max(0, rc.shape[1] - 256)))
    cols = slice(a, min(rc.shape[1], a + 256))
    st: dict = {"raw": raw.data[:, cols], "range_compressed": rc[:, cols]}
    focus.focus_block(rc, g, cols, lines, taper, st)
    save(viz.plot_unfolding(st, g, cols), fig / "focus_4_unfolding.png")
    save(viz.plot_burst_pipeline(st, g, cols, lines, p.burst), fig / "focus_5_burst_pipeline.png")
    save(viz.plot_target(st, g, cols, lines, taper), fig / "focus_6_target.png")
    clock(f"figures of burst {p.burst.swath}#{p.burst.number}")


def _make_slc(image, prepared, product, manifest, mode, pol, name, range_window, azimuth_window, t_line0,
              col0: int = 0) -> SLC:
    mid = prepared[len(prepared) // 2]
    g, geo = mid.geom, mid.geo
    v_ground = float(np.median(geo.v_ground))
    first = prepared[0].lines[0]
    cols = slice(col0, col0 + image.shape[1])
    ramp = [{"first_line": p.lines[0] - first, "last_line": p.lines[1] - first - 1,
             "mid_line": p.line0 - first, "fdc_hz": p.geom.f0,
             **burst_doppler(p.geom.alpha()[cols], p.geom.fdc[cols], p.geom.ks)} for p in prepared]
    return SLC(image, {
        "product": product.path.name, "mode": mode.key, "swath": name, "polarisation": pol,
        "wavelength_m": g.wavelength, "prf_hz": 1 / g.line_step, "pulse_prf_hz": g.prf, "fs_hz": g.fs,
        "internal_delay_s": product.open(pol).internal_delay_s,
        "r_first_m": prepared[0].geom.r_first + col0 * g.range_pixel, "range_pixel_m": g.range_pixel,
        "azimuth_pixel_m": v_ground * g.line_step,
        "incidence_deg": [float(np.interp(prepared[0].geom.r_first + c * g.range_pixel, geo.slant_range, geo.incidence_deg))
                          for c in (col0, col0 + image.shape[1] - 1)],
        "azimuth_time_s": float(t_line0),
        "doppler_centroid_hz": [float(min(p.geom.fdc.min() for p in prepared)),
                                float(max(p.geom.fdc.max() for p in prepared))],
        "v_eff_m_s": [float(geo.v_eff.min()), float(geo.v_eff.max())],
        # what is needed to deramp the SLC before resampling it (features/strips.py)
        "steering_hz_per_s": float(g.ks), "bursts": ramp, "target_bandwidth_hz": g.target_band,
        "range_window": range_window, "azimuth_window": azimuth_window, "looks": [1, 1], **manifest,
    })
