"""Focus a real Sentinel-1 Stripmap Level-0 product into SLC images, and plot
every step of the Range-Doppler Algorithm.

    uv run python examples/03_focus_stripmap.py                    # first .SAFE in data/
    uv run python examples/03_focus_stripmap.py --count 12000      # longer block (more RAM)
    uv run python examples/03_focus_stripmap.py --pols hh          # one polarisation only
    uv run python examples/03_focus_stripmap.py --demo             # synthetic product

Memory: one complex64 matrix is count x range samples x 8 bytes; the chain
holds about two of them at once (8192 x 25000 echoes ~ 3.3 GB).
Figures: figures/focus_*.png. SLCs: data/slc_<pol>.npy (+ slc_meta.json).
"""

import sys
from pathlib import Path as _Path

# Make `import sarfocus` work even if the editable install is not picked up
# (seen on macOS): use the package straight from src/.
sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

from sarfocus import viz as base_viz
from sarfocus.level0 import Level0Product, replica_chirp
from sarfocus.level0.constants import C_LIGHT, FC
from sarfocus.params import RadarParams
from sarfocus.stripmap import doppler, orbit, rda
from sarfocus.stripmap import viz

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("safe", nargs="?", help=".SAFE folder (default: first one in data/)")
ap.add_argument("--pols", default=None, help="comma separated, e.g. hh,hv (default: all)")
ap.add_argument("--first", type=int, default=None, help="first echo (default: centred block)")
ap.add_argument("--count", type=int, default=8192, help="echoes to focus (default 8192)")
ap.add_argument("--range-window", default="hamming", help="hamming, kaiser2.5 or none")
ap.add_argument("--azimuth-window", default="hamming", help="hamming, kaiser2.5 or none")
ap.add_argument("--demo", action="store_true", help="write and focus a synthetic product")
args = ap.parse_args()

out = ROOT / "figures"
out.mkdir(exist_ok=True)
(ROOT / "data").mkdir(exist_ok=True)
tic = time.time()


def step(msg):
    print(f"[{time.time() - tic:6.1f} s] {msg}", flush=True)


if args.demo:
    from sarfocus.stripmap.simulate import write_fake_product
    safe = write_fake_product(ROOT / "data" / "S1X_DEMO_RAW.SAFE")
else:
    safe = Path(args.safe) if args.safe else next(iter(sorted((ROOT / "data").glob("*.SAFE"))), None)
    if safe is None:
        raise SystemExit("No .SAFE folder in data/ (download one with scripts/fetch_s1_sm_l0.sh, or use --demo)")
product = Level0Product(safe)
pols = args.pols.split(",") if args.pols else product.polarisations
print(product)

# ---------------------------------------------------------------- step 1: orbit
l0 = product.open(pols[0])
pvt = orbit.decode_pvt(l0.headers)
orb = orbit.Orbit.from_pvt(pvt)
step(f"orbit: {pvt['t'].size} PVT records, packet time - PVT time offset at start: "
     f"{l0.headers['time_s'][0] - pvt['t'][0]:.2f} s")

n_echo = l0.echo_index().size
count = min(args.count, n_echo)
first = args.first if args.first is not None else max(0, n_echo // 2 - count // 2)

meta, ql_final, crops_final = {}, {}, {}
for k, pol in enumerate(pols):
    if k > 0:
        l0 = product.open(pol)
    step(f"{pol.upper()}: decoding echoes {first}..{first + count - 1}")
    raw = l0.read_echoes(first=first, count=count)
    h = raw.headers
    prf, fs = float(np.median(h["prf_hz"])), raw.params.fs
    ranges = raw.range_axis()
    t_rows = raw.azimuth_time()
    lam = C_LIGHT / FC
    step(f"{pol.upper()}: raw matrix {raw.data.shape}, {raw.data.nbytes / 1e9:.2f} GB")

    if k == 0:
        # geometry at mid block, across the swath
        t_mid = float(h["time_s"][h["time_s"].size // 2])
        if not pvt["t"][0] - 5 <= t_mid <= pvt["t"][-1] + 5:
            print(f"  WARNING: echo time {t_mid:.1f} s is outside the PVT times "
                  f"{pvt['t'][0]:.1f}..{pvt['t'][-1]:.1f} s: using the middle of the orbit records instead")
            t_mid = float(np.mean(pvt["t"]))
        geo = orbit.effective_velocity(orb, t_mid, np.linspace(ranges[0], ranges[-1], 15))
        viz.plot_orbit(orb, pvt, h["time_s"], geo).savefig(out / "focus_1_orbit.png", dpi=110)
        viz.plot_geometry(geo).savefig(out / "focus_2_geometry.png", dpi=110)
        step(f"Vr = {geo.v_eff.min():.1f} .. {geo.v_eff.max():.1f} m/s, incidence "
             f"{geo.incidence_deg.min():.1f} .. {geo.incidence_deg.max():.1f} deg")

    # ------------------------------------------------------------ step 2: range compression
    rep = replica_chirp(h, 0)
    ql = {"raw": rda.quicklook(raw.data)}
    rc = rda.range_compress(raw.data, rep, args.range_window)
    n_rg = rc.shape[1]
    r_valid = ranges[:n_rg]
    step(f"{pol.upper()}: range compressed -> {rc.shape} (last {rep.size} columns = cut echoes, dropped)")
    ql["range_compressed"] = rda.quicklook(rc)

    if k == 0:
        # ------------------------------------------------------- step 3: Doppler centroid
        cols, fdc_b = doppler.accc(rc, prf, n_blocks=32)
        fdc, keep = doppler.fit_doppler(cols, fdc_b, n_rg, degree=2)
        thirds = [slice(int(a * n_rg), int(a * n_rg) + n_rg // 6) for a in (0.05, 0.45, 0.8)]
        spectra = {f"range block at {r_valid[s.start] / 1e3:.1f} km": doppler.azimuth_spectrum(rc[::1, s][:, ::8])
                   for s in thirds}
        viz.plot_doppler(cols, fdc_b, keep, fdc, r_valid, prf, spectra).savefig(out / "focus_3_doppler.png", dpi=110)
        g = rda.FocusGeometry(prf=prf, fs=fs, wavelength=lam, r_first=float(ranges[0]),
                              v_eff=geo.v_eff_at(r_valid), fdc=fdc)
        step(f"Doppler centroid {fdc.min():.1f} .. {fdc.max():.1f} Hz (PRF {prf:.1f} Hz)")
        n_ap = rda.aperture_pulses(g, n_rg, v_ground=float(np.median(geo.v_ground)))
        # the scatterer we will follow: the brightest one, away from the block edges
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
        step(f"following the scatterer at row {ti}, column {tj} ({km(tj):.2f} km)")
    crops = {"raw": raw.data[rows, cs].copy(), "range_compressed": rc[rows, cs].copy()}
    del raw

    # ------------------------------------------------------------ step 4: azimuth FFT
    rd = rda.azimuth_fft(rc)
    roll = lambda x, fc: np.roll(np.fft.fftshift(x, axes=0), -int(round(fc / prf * x.shape[0])), axis=0)  # noqa: E731
    ql["range_doppler"] = rda.quicklook(rd, fftshift_rows=True)
    crops["range_doppler"] = roll(rd[:, cs], g.fdc[tj])
    step(f"{pol.upper()}: azimuth FFT done")

    # ------------------------------------------------------------ step 5: RCMC
    rdc = rda.rcmc(rd, g)
    del rd, rc
    ql["rcmc"] = rda.quicklook(rdc, fftshift_rows=True)
    crops["rcmc"] = roll(rdc[:, cs], g.fdc[tj])
    step(f"{pol.upper()}: RCMC done")

    # ------------------------------------------------------------ step 6: azimuth compression
    slc = rda.azimuth_compress(rdc, g, args.azimuth_window)
    valid = rda.valid_rows(g, count, n_rg)
    ql["slc"] = rda.quicklook(slc)
    if k == 0:
        # zoom on the focused scatterer: ~same size on the ground in both directions
        sub = np.abs(slc[rows, cs])
        zi, zj = np.unravel_index(np.argmax(sub), sub.shape)
        zi, zj = rows.start + zi, cs.start + zj
        zr = int(96 * g.range_pixel / np.sin(np.radians(np.median(geo.incidence_deg)))
                 / (np.median(geo.v_ground) / prf))
        zrows, zcols = slice(max(0, zi - zr), min(count, zi + zr)), slice(zj - 96, zj + 96)
        crop_info["zoom_extent"] = [km(zcols.start), km(zcols.stop), t_rows[zrows.stop - 1], t_rows[zrows.start]]
    crops["slc_zoom"] = slc[zrows, zcols].copy()
    step(f"{pol.upper()}: azimuth compressed; fully focused rows {valid.start}..{valid.stop}")

    if k == 0:
        t_ext = [r_valid[0] / 1e3, r_valid[-1] / 1e3, t_rows[-1], t_rows[0]]
        d_ext = [r_valid[0] / 1e3, r_valid[-1] / 1e3, prf / 2, -prf / 2]
        ext = {"raw": [ranges[0] / 1e3, ranges[-1] / 1e3, t_rows[-1], t_rows[0]], "range_compressed": t_ext,
               "range_doppler": d_ext, "rcmc": d_ext, "slc": t_ext}
        viz.plot_pipeline_overview(ql, ext).savefig(out / "focus_4_pipeline.png", dpi=110)
        viz.plot_target_journey(crops, rda.rcm_pixels(g, count, tj), crop_info).savefig(
            out / "focus_5_target_journey.png", dpi=110)
        bi, bj = rda.brightest_point(slc[valid], 0, 64)
        p_irf = RadarParams(fc=FC, bandwidth=float(np.median(h["bandwidth_hz"])), fs=fs, prf=prf,
                            v_eff=float(np.median(geo.v_ground)), antenna_length=12.3)
        base_viz.plot_impulse_response(slc[valid][max(0, bi - 64):bi + 64, max(0, bj - 64):bj + 64], p_irf).savefig(
            out / "focus_6_impulse_response.png", dpi=120)

    # ------------------------------------------------------------ save + final figures
    s = slc[valid]
    np.save(ROOT / "data" / f"slc_{pol}.npy", s)
    meta[pol] = {"shape": s.shape, "first_echo": first + valid.start}
    az_m = s.shape[0] * float(np.median(geo.v_ground)) / prf
    gr = np.cumsum(np.full(n_rg, g.range_pixel) / np.sin(np.radians(np.interp(r_valid, geo.slant_range,
                                                                               geo.incidence_deg))))
    # block-average to roughly square ground pixels, ~1400 rows on screen
    fa = max(1, s.shape[0] // 1400)
    fr = max(1, int(round(fa * (az_m / s.shape[0]) / (gr[-1] / n_rg))))
    ql_final[pol] = rda.quicklook(s, max_rows=s.shape[0] // fa, max_cols=n_rg // fr)
    extent_km = [0, gr[-1] / 1e3, az_m / 1e3, 0]
    c0, c1 = s.shape[0] // 2, n_rg // 2
    pc = s[c0 - 150:c0 + 150, c1 - 150:c1 + 150]
    viz.plot_slc(ql_final[pol], extent_km, pc,
                 [r_valid[c1 - 150] / 1e3, r_valid[c1 + 150] / 1e3, t_rows[valid.start + c0 + 150],
                  t_rows[valid.start + c0 - 150]], f"{pol.upper()} SLC").savefig(
        out / f"focus_7_slc_{pol}.png", dpi=110)
    del slc, rdc, s
    step(f"{pol.upper()}: SLC saved")

if {"hh", "hv"} <= set(ql_final):
    viz.plot_dual_pol(ql_final, extent_km).savefig(out / "focus_8_dual_pol.png", dpi=110)

meta.update(product=safe.name, prf_hz=prf, fs_hz=fs, wavelength_m=lam, r_first_m=float(ranges[0]),
            range_pixel_m=g.range_pixel, doppler_centroid_hz=[float(np.min(g.fdc)), float(np.max(g.fdc))],
            v_eff_m_s=[float(geo.v_eff.min()), float(geo.v_eff.max())],
            range_window=args.range_window, azimuth_window=args.azimuth_window)
(ROOT / "data" / "slc_meta.json").write_text(json.dumps(meta, indent=2, default=list))
step(f"done. Figures in {out}")
