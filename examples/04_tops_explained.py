"""Why IW and EW need their own focusing: one simulated TOPS burst, a few points.

The same raw burst is focused twice:
    1. with the Stripmap algorithm, as if the beam did not rotate  -> folded, blurred
    2. with the TOPS algorithm (sarfocus.tops)                     -> every point at its place

    uv run python examples/04_tops_explained.py                 # IW1
    uv run python examples/04_tops_explained.py --swath EW3     # any IW / EW sub-swath
    uv run python examples/04_tops_explained.py --steering 0    # no rotation: both agree

Everything is computed here in a few lines from the building blocks, no product needed.
Figures: outputs/tops_explained/
"""

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sarfocus.demo import simulate_burst
from sarfocus.level0.constants import C_LIGHT, FC, sampling_frequency
from sarfocus.modes import MODES
from sarfocus.stripmap import rda
from sarfocus.stripmap.simulate import chirp_replica
from sarfocus.stripmap.viz import ORANGE, show_power
from sarfocus.tops import viz
from sarfocus.tops.focus import BurstGeometry, focus_block
from sarfocus.tops.steering import steering_doppler_rate

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--swath", default="IW1", help="IW1..IW3, EW1..EW5")
ap.add_argument("--steering", type=float, help="beam rotation in deg/s (default: the real one)")
ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "outputs" / "tops_explained"))
args = ap.parse_args()

# ---- the radar
mode = MODES[args.swath[:2].upper()]
sub = mode.swath(args.swath.upper())
steering = sub.steering_deg_s if args.steering is None else args.steering
lam, v_eff, v_sat = C_LIGHT / FC, 7100.0, 7590.0
fs, r_first, n_rg = sampling_frequency(sub.rgdec), sub.near_range_km * 1e3, 256
dr = C_LIGHT / (2 * fs)
n_az = int(sub.burst_s * sub.prf)
t = (np.arange(n_az) - n_az / 2) / sub.prf                       # 0 = middle of the burst
ks = steering_doppler_rate(steering, v_sat, lam)                 # Doppler slope of the beam
rep = chirp_replica(fs, 8e-6, sub.bandwidth_mhz * 1e6)
n_col = n_rg + 2 * 64                                            # some margin for the range migration

# ---- the ground: points every 0.35 s along track, much further than the burst lasts
g = BurstGeometry(prf=sub.prf, fs=fs, wavelength=lam, r_first=r_first, range_pixel=dr, n_az=n_az, t_first=t[0],
                  v_eff=np.full(n_col, v_eff), fdc=np.zeros(n_col), ks=ks, line_step=mode.azimuth_step_s)
a, b = g.valid_times()
points = [(r_first + (40 + 170 * k) * dr, tk, 5.0) for k in (0, 1) for tk in np.arange(-1.75, 1.8, 0.35) + 0.1 * k
          if a < tk < b]
raw = simulate_burst(np.array(points).T, t, r_first, fs, n_col, rep, lambda r: np.full(np.shape(r), v_eff),
                     ks, 0.0, noise=0.02).astype(np.complex64)
print(f"{args.swath}: {n_az} pulses in {n_az / sub.prf:.2f} s, the beam turns by {steering * n_az / sub.prf:.2f} deg: "
      f"Doppler sweep {ks * n_az / sub.prf:.0f} Hz = {ks * n_az / sub.prf / sub.prf:.1f} x PRF")
print(f"{len(points)} points, spread over {b - a:.1f} s of ground track")

rc = rda.range_compress(raw, rep)
cols = slice(0, n_rg)

# ---- 1. Stripmap algorithm: it believes that the Doppler stays within one PRF
sm = rda.FocusGeometry(sub.prf, fs, lam, r_first, np.full(rc.shape[1], v_eff), np.zeros(rc.shape[1]))
wrong = rda.azimuth_compress(rda.rcmc(rda.azimuth_fft(rc.copy()), sm), sm)[:, cols]

# ---- 2. TOPS algorithm
stages = {"raw": raw[:, cols], "range_compressed": rc[:, cols]}
lines = g.lines()
right = focus_block(rc, g, cols, lines, taper=0.75, stages=stages)

# ---- figures
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
km = g.ranges(cols) / 1e3
fig, ax = plt.subplots(1, 3, figsize=(15, 6.5), constrained_layout=True)
show_power(ax[0], np.abs(rc[:, cols]) ** 2, [km[0], km[-1], t[-1], t[0]],
           f"The burst, range compressed\n({n_az / sub.prf:.2f} s of pulses)")
show_power(ax[1], np.abs(wrong) ** 2, [km[0], km[-1], t[-1], t[0]],
           "Focused as Stripmap:\nonly the middle of the burst is right")
show_power(ax[2], np.abs(right) ** 2, [km[0], km[-1], lines[-1] * g.line_step, lines[0] * g.line_step],
           f"Focused as TOPS: all {len(points)} points\n(orange: where they really are)", hi=99.9)
r_p, t_p, _ = np.array(points).T
ax[2].plot(r_p / 1e3, t_p, "o", ms=16, mfc="none", mec=ORANGE, mew=1.5)
for x in ax[:2]:
    x.set_ylim(ax[2].get_ylim())                                 # same time scale everywhere
for x in ax:
    x.set(xlabel="slant range [km]", ylabel="azimuth time [s]", facecolor="0.93")
fig.suptitle(f"One {args.swath} burst: what the rotation of the beam changes")
viz.save_figure(fig, out / "tops_1_why.png")
if ks:
    viz.save_figure(viz.plot_unfolding(stages, g, cols), out / "tops_2_unfolding.png")
    viz.save_figure(viz.plot_target(stages, g, cols, lines, 0.75), out / "tops_3_target.png")
print(f"figures in {out}")
