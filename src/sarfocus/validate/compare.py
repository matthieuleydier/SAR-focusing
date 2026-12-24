"""`sarfocus compare`: our SLC against ESA's, step by step, and a verdict.

    report = compare_product(SLC.load("outputs/.../slc_hh.npz"), "data/S1C_S1_SLC_....SAFE",
                             raw_safe="data/S1C_S1_RAW_....SAFE", out_dir="outputs/...")

Figures: out_dir/figures/compare_*.png. Numbers: out_dir/compare_<pol>.json.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from ..level0.constants import C_LIGHT, DELTA_T_SUPPL
from ..slc import SLC, _json_default
from . import match
from .esa import EsaSLC, gps_to_utc

log = logging.getLogger("sarfocus")
OK, WATCH, BAD = "ok", "watch", "bad"


def _grade(value: float, ok: float, watch: float) -> str:
    return OK if value <= ok else WATCH if value <= watch else BAD


def check_orbit(raw_safe, pol: str, esa: EsaSLC, times) -> dict:
    """The orbit we decode from the packets against ESA's, and our map positions against ESA's."""
    from ..geocode import geodetic_to_ecef, radar_to_ground
    from ..level0 import Level0Product
    from ..stripmap.orbit import Orbit, decode_pvt
    h = Level0Product(raw_safe).open(pol).headers
    pvt = decode_pvt(h)
    ours = Orbit.from_pvt(pvt)
    t = np.linspace(*times, 25)
    p, v = esa.orbit.position(t), esa.orbit.velocity(t)
    along = v / np.linalg.norm(v, axis=1)[:, None]
    up = p / np.linalg.norm(p, axis=1)[:, None]
    side = np.cross(along, up)
    d = ours.position(t) - p
    out = {"t": t, "along": np.sum(d * along, 1), "across": np.sum(d * side, 1), "up": np.sum(d * up, 1),
           "error_m": float(np.linalg.norm(d, axis=1).max()),
           "speed_error_m_s": float(np.abs(np.linalg.norm(ours.velocity(t), axis=1) - np.linalg.norm(v, axis=1)).max()),
           "packet_minus_pvt_s": float(h["time_s"][0] - pvt["t"][0]),
           "packet_count_step": int(np.median(np.diff(h["space_packet_count"][:4096])))}
    g = esa.grid
    use = np.flatnonzero((g["time"] >= pvt["t"][0]) & (g["time"] <= pvt["t"][-1]))
    use = use[::max(1, use.size // 40)]
    err = []
    for k in use:
        lon, lat = radar_to_ground(ours, g["time"][k], g["range"][k], g["height"][k])
        err.append(np.linalg.norm(geodetic_to_ecef(lon, lat, g["height"][k]) - geodetic_to_ecef(g["lon"][k], g["lat"][k], g["height"][k])))
    out["map_error_m"] = float(np.median(err)) if err else None
    return out


def compare_product(ours: SLC, esa_safe, raw_safe=None, out_dir=None, plots: bool = True) -> dict:
    """Compare one polarisation. Returns the numbers and the verdict (also saved and logged)."""
    from ..pipeline import _Clock, _save
    clock = _Clock()
    meta, data, pol = ours.meta, ours.data, ours.pol.lower()
    esa = esa_safe if isinstance(esa_safe, EsaSLC) else EsaSLC.open(esa_safe, pol)
    prf, fs, lam = meta["prf_hz"], meta["fs_hz"], meta["wavelength_m"]
    v_ground = meta["azimuth_pixel_m"] * prf
    clock(f"ESA: {esa.name}, {esa.shape[0]} lines x {esa.shape[1]} columns, from {gps_to_utc(esa.t_first)[:-3]} UTC")

    # ---- step 1: what the headers predict
    m0 = match.predict(meta, esa)
    fdc = match.doppler_centroid(data)
    fdc_hz = fdc * prf + prf * np.round((np.mean(meta["doppler_centroid_hz"]) - fdc.mean() * prf) / prf)
    t_mid = meta["azimuth_time_s"] + data.shape[0] / 2 / prf
    r = ours.slant_ranges()
    fdc_esa = esa.doppler_at(t_mid, r)
    p, q = m0(data.shape[0] / 2, data.shape[1] / 2)
    clock(f"1. from the headers, the middle of our image is at line {p:.1f}, column {q:.1f} of ESA's")

    # ---- step 2: what the images say
    m, shifts, contrast = match.align(data, esa, m0, fdc)
    u = shifts.used
    dp, dq = np.average(shifts.dp[u], weights=shifts.coherence[u]), np.average(shifts.dq[u], weights=shifts.coherence[u])
    late_s, far_m = -dp * esa.dt, -dq * esa.dr
    # ESA labels its lines half an echo travel time (mid-swath) earlier than the packets do
    tau_mid = 2 * (esa.r_first + esa.shape[1] / 2 * esa.dr) / C_LIGHT
    convention_s = tau_mid / 2 if esa.info.get("bistatic_corrected") else 0.0
    az_left_m = (late_s - convention_s) * v_ground
    bend = max(np.ptp(np.array(f)) for f in ([k[1] * i + k[2] * j for i in (0, data.shape[0]) for j in (0, data.shape[1])]
                                             for k in (m.row - m0.row, m.col - m0.col)))
    clock(f"2. measured shift: our times are {late_s * 1e3:+.3f} ms ({late_s * v_ground:+.1f} m) from ESA's, of which "
          f"{convention_s * 1e3:.3f} ms by convention; our ranges {far_m:+.2f} m")

    # ---- steps 3, 4: subtract the images
    c = match.subtract(data, esa, m, fdc, prf, fs)
    coh, best = match.global_coherence(c)
    band_az, band_rg = min(esa.bandwidth["azimuth_hz"], prf), min(esa.bandwidth["range_hz"], fs)
    fp = match.filter_phase(c, band_az, band_rg)
    trend = match.phase_trend(c)
    r_blocks = np.interp(c.block_cols, np.arange(r.size), r)
    dv = match.vr_error(fp["az_quad"], lam, r_blocks, float(np.mean(meta["v_eff_m_s"])))
    clock(f"3. coherence {coh:.3f} (at best {best:.3f} with these two filters), phase drift {trend['drift_rad']:.2f} rad")
    clock(f"4. defocus: {np.abs(fp['az_edge_rad']).max():.2f} rad at the edge of the Doppler band, "
          f"as if our Vr were {dv[np.argmax(np.abs(dv))]:+.2f} m/s off")

    # ---- step 5: bright points
    pts = match.measure_points(data, esa, m, c, fdc)
    widths = {}
    for ax, marg, step in (("az", 1, meta["azimuth_pixel_m"]), ("rg", 0, meta["range_pixel_m"])):
        w = {"expected_ours_m": match.expected_width(c.spec_ours.sum(axis=marg)) * step,
             "expected_esa_m": match.expected_width(c.spec_esa.sum(axis=marg)) * step}
        if pts:
            w["ours_m"], w["esa_m"] = (float(np.median([p[f"{k}_{ax}_width"] for p in pts])) * step for k in ("ours", "esa"))
            w["excess"] = (w["ours_m"] / w["esa_m"]) / (w["expected_ours_m"] / w["expected_esa_m"])
        widths[ax] = w
    if pts:
        clock("5. bright points, ours / ESA: " + ", ".join(
            f"{name} {widths[a]['ours_m']:.2f} / {widths[a]['esa_m']:.2f} m" for a, name in (("az", "azimuth"), ("rg", "range"))))
    orbit = None
    if raw_safe is not None:
        t0 = meta["azimuth_time_s"]
        orbit = check_orbit(raw_safe, pol, esa, (t0, t0 + data.shape[0] / prf))
        clock(f"6. our orbit is {orbit['error_m']:.1f} m from ESA's"
              + (f", our map positions {orbit['map_error_m']:.1f} m" if orbit["map_error_m"] is not None else ""))

    # ---- the verdict
    fdc_gap = float(np.median(np.abs(fdc_hz - fdc_esa)))
    checks = []

    def check(question, value, text, ok, watch, meaning):
        checks.append({"question": question, "value": float(value), "text": text, "grade": _grade(abs(value), ok, watch),
                       "limits": [ok, watch], "meaning": meaning})
    if orbit:
        check("Orbit", orbit["error_m"], f"{orbit['error_m']:.1f} m from ESA's", 20, 200,
              "a wrong time or position decoded from the packets")
    check("Doppler centroid", fdc_gap, f"{fdc_gap:.0f} Hz from ESA's", 50, prf / 4,
          f"a full PRF ({prf:.0f} Hz) off = wrong ambiguity")
    check("Position, azimuth", az_left_m, f"{az_left_m:+.2f} m (convention removed)", meta["azimuth_pixel_m"], 50,
          "a timing error")
    check("Position, range", far_m, f"{far_m:+.2f} m", meta["range_pixel_m"], 50, "a missing or doubled receiver delay")
    check("Distortion", bend, f"{bend:.3f} pixel over the image", 0.1, 0.5, "a wrong PRF, or lost echoes")
    check("Coherence", 1 - coh / best, f"{coh:.3f} for {best:.3f} possible", 0.05, 0.2, "any phase error lowers it")
    check("Focus (Vr)", np.abs(fp["az_edge_rad"]).max(), f"{np.abs(fp['az_edge_rad']).max():.2f} rad at band edge",
          np.pi / 8, np.pi / 2, f"Vr wrong by {np.abs(dv).max():.2f} m/s")
    check("Range chirp", fp["rg_edge_rad"], f"{abs(fp['rg_edge_rad']):.2f} rad at band edge", np.pi / 8, np.pi / 2,
          "a wrong chirp rate")
    check("Phase drift", trend["drift_rad"], f"{trend['drift_rad']:.2f} rad across the image", 0.3, 1.5,
          "would add false fringes to an interferogram")
    if pts:
        worst = max(widths[a]["excess"] for a in widths)
        check("Sharpness", max(0, worst - 1), f"points {100 * max(0, worst - 1):.0f} % wider than expected", 0.1, 0.3,
              "blurred points (the choice of window is taken into account)")
    notes = []
    delay_ours, delay_esa = meta.get("internal_delay_s", 0.0), esa.info.get("internal_delay_s", np.nan)
    explained_m = (delay_esa - delay_ours) * C_LIGHT / 2
    if np.isfinite(delay_esa):
        notes.append(f"Delay inside the instrument: ESA removes {delay_esa * 1e6:.4f} us, we remove {delay_ours * 1e6:.4f} us. "
                     f"That explains {explained_m:+.2f} m of the {far_m:+.2f} m in range.")
        if 0.5 < abs(far_m - explained_m) < 10:
            notes.append(f"{far_m - explained_m:+.2f} m in range remain. A possible cause: ESA also adds a calibration constant to its range "
                         "times (the 'SWST bias'), which is not written in the annotation.")
    elif abs(far_m) > 5 * meta["range_pixel_m"]:
        notes.append(f"Range shift: {far_m:+.1f} m = {2 * far_m / C_LIGHT * 1e6:+.3f} us. For reference, the receiver delay we add "
                     f"(DELTA_T_SUPPL) is {DELTA_T_SUPPL * 1e6:.3f} us = {DELTA_T_SUPPL * C_LIGHT / 2:.1f} m.")
    notes.append(f"Constant phase {trend['constant_rad']:+.2f} rad: harmless, it disappears in an interferogram.")
    grades = [k["grade"] for k in checks]
    report = {
        "ours": meta["product"], "esa": esa.name, "polarisation": pol, "verdict": BAD if BAD in grades else WATCH if WATCH in grades else OK,
        "checks": checks, "notes": notes, "search_contrast": contrast,
        "time_shift_ms": late_s * 1e3, "time_convention_ms": convention_s * 1e3, "azimuth_left_m": az_left_m, "range_shift_m": far_m,
        "internal_delay_ours_s": delay_ours, "internal_delay_esa_s": delay_esa if np.isfinite(delay_esa) else None,
        "distortion_px": bend, "coherence": coh, "coherence_best": best, "doppler_ours_hz": float(np.median(fdc_hz)),
        "doppler_esa_hz": float(np.median(fdc_esa)), "vr_error_m_s": dv, "azimuth_phase_edge_rad": fp["az_edge_rad"],
        "range_phase_edge_rad": fp["rg_edge_rad"],
        "phase": {k: v for k, v in trend.items() if k.endswith("_rad")}, "widths": widths, "n_points": len(pts),
        "orbit": {k: v for k, v in orbit.items() if not isinstance(v, np.ndarray)} if orbit else None,
        "area": {"rows": [c.rows.start, c.rows.stop], "cols": [c.cols.start, c.cols.stop]},
    }
    log.info("\n" + verdict_text(report) + "\n")

    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"compare_{pol}.json"
        path.write_text(json.dumps(report, indent=1, default=_json_default))
        if plots:
            from . import viz
            fig = out_dir / "figures"
            fig.mkdir(exist_ok=True)
            for old in fig.glob(f"compare_*_{pol}.png"):
                old.unlink()
            todo = {"0_verdict": lambda: viz.plot_verdict(report), "1_position": lambda: viz.plot_position(shifts, report, meta, r, esa),
                    "2_images": lambda: viz.plot_images(c, meta), "3_speckle": lambda: viz.plot_speckle(data, esa, m, c, fdc, trend, meta),
                    "4_filters": lambda: viz.plot_filters(c, fp, dv, r_blocks, band_az, band_rg),
                    "6_orbit_doppler": lambda: viz.plot_orbit_doppler(orbit, r, fdc_hz, fdc_esa, prf)}
            if pts:
                todo["5_points"] = lambda: viz.plot_points(pts, widths, meta)
            for name, draw in todo.items():
                _save(draw(), fig / f"compare_{name}_{pol}.png", dpi=130)
            clock(f"figures in {fig} (compare_*.png)")
        clock(f"numbers in {path}")
    return report


def verdict_text(report: dict) -> str:
    mark = {OK: "✓", WATCH: "~", BAD: "✗"}
    lines = [f"Our {report['polarisation'].upper()} image against ESA's:"]
    for k in report["checks"]:
        why = "" if k["grade"] == OK else f"   <- {k['meaning']}"
        lines.append(f"  {mark[k['grade']]} {k['question']:20s} {k['text']}{why}")
    return "\n".join(lines + ["  " + n for n in report["notes"]])


def run_compare_demo(ws, plots: bool = True) -> dict:
    """The whole comparison on a synthetic pair (outputs/compare_demo/)."""
    from ..pipeline import focus_product
    from .simulate import RAW_NAME, SLC_NAME, write_pair
    out = ws.outputs / "compare_demo"
    if not (out / "complete").exists():
        log.info("writing a synthetic pair, raw data + reference image (about half a minute, only the first time)...")
        write_pair(out)
        (out / "complete").touch()
    slc = focus_product(out / RAW_NAME, out_dir=out, plots=False, fullres=False)["hh"]
    return compare_product(slc, out / SLC_NAME, raw_safe=out / RAW_NAME, out_dir=out, plots=plots)
