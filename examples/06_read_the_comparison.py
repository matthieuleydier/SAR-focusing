"""Learn to read `sarfocus compare`: the same image, right, then with two classic faults.

    uv run python examples/06_read_the_comparison.py        # -> outputs/compare_demo/how_to_read.png

1. right           flat phase, flat curve, thin point
2. Vr 8 m/s off    the azimuth filter is a little wrong: parabola along Doppler, blurred points
3. lost echoes     3 echoes missing in the middle of the data: after them everything comes 3 lines
                   too early, no single shift can align the image
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sarfocus.colors import PHASE_CMAP  # noqa: E402
from sarfocus.slc import SLC  # noqa: E402
from sarfocus.stripmap.viz import BLUE, ORANGE  # noqa: E402
from sarfocus.validate import EsaSLC, match  # noqa: E402
from sarfocus.validate.compare import run_compare_demo  # noqa: E402
from sarfocus.validate.simulate import SLC_NAME, lost_echoes, wrong_velocity  # noqa: E402
from sarfocus.workspace import Workspace  # noqa: E402

ws = Workspace.default()
out = ws.outputs / "compare_demo"
if not (out / "slc_hh.npz").exists():
    run_compare_demo(ws, plots=False)
good = SLC.load(out / "slc_hh.npz")
esa = EsaSLC.open(out / SLC_NAME, "hh")
prf, step = good.meta["prf_hz"], good.meta["azimuth_pixel_m"]

cases = [("Right", good), ("Vr 8 m/s too high", wrong_velocity(good, 8.0)), ("3 echoes lost in the middle", lost_echoes(good, 3))]
fig, ax = plt.subplots(3, 3, figsize=(14, 11), constrained_layout=True, width_ratios=[1, 1.5, 1.5])
for row, (name, slc) in zip(ax, cases):
    fdc = match.doppler_centroid(slc.data)
    m, *_ = match.align(slc.data, esa, match.predict(slc.meta, esa), fdc)
    c = match.subtract(slc.data, esa, m, fdc, prf, slc.meta["fs_hz"])
    fp = match.filter_phase(c, esa.bandwidth["azimuth_hz"], esa.bandwidth["range_hz"])
    coh, best = match.global_coherence(c)
    p = match.measure_points(slc.data, esa, m, c, fdc)[0]

    row[0].imshow(np.angle(np.exp(1j * (c.phase - match.phase_trend(c)["constant_rad"]))), cmap=PHASE_CMAP, vmin=-np.pi, vmax=np.pi,
                  aspect="auto", interpolation="nearest")
    row[0].set(title="Phase difference" if name == "Right" else "", ylabel=name, xticks=[], yticks=[],
               xlabel=f"coherence {coh:.2f} (possible: {best:.2f})")
    row[0].yaxis.label.set(size=13, weight="bold")
    use, cut = fp["in_az"], np.sum(fp["az_curves"], axis=0)
    row[1].plot(c.f_az[use], np.angle(cut * np.exp(-1j * np.angle(cut[use].sum())))[use], color=BLUE, lw=2)
    row[1].axhline(0, color=ORANGE, lw=1.5, ls="--")
    row[1].set(title="Along Doppler: ours - ESA's [rad]" if name == "Right" else "", ylim=(-3, 3), xlabel="Doppler - centroid [Hz]")
    for key, col, lab in (("ours", BLUE, "ours"), ("esa", ORANGE, "ESA's")):
        a = np.abs(p[f"{key}_az"])
        row[2].plot((np.arange(a.size) / 16 - 32) * step, 20 * np.log10(a / a.max() + 1e-6), color=col, lw=2, label=lab)
    row[2].set(title="A bright point, cut in azimuth [dB]" if name == "Right" else "", xlim=(-60, 60), ylim=(-45, 3), xlabel="m")
    row[2].legend(fontsize=9)
    for a in row[1:]:
        a.grid(alpha=0.3)
fig.suptitle("How to read the comparison (synthetic data)", fontsize=14)
fig.savefig(out / "how_to_read.png", dpi=130)
print(f"-> {out / 'how_to_read.png'}")
