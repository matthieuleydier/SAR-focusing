"""Focus simulated point targets with the Range-Doppler Algorithm and
save one figure per step in outputs/point_targets/figures/.

    uv run python examples/01_point_targets.py
"""

import sys
from pathlib import Path as _Path

# Make `import sarfocus` work even if the editable install is not picked up
# (seen on macOS): use the package straight from src/.
sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from sarfocus import RadarParams, range_doppler_algorithm
from sarfocus.simulate import simulate_point_targets
from sarfocus import viz

out = Path(__file__).resolve().parents[1] / "outputs" / "point_targets" / "figures"
out.mkdir(parents=True, exist_ok=True)

p = RadarParams()
print(p.summary())

# (range offset [m], azimuth offset [m], amplitude) from scene centre
targets = [(0, 0, 1.0), (-600, -1500, 0.8), (700, 1800, 0.6)]
raw = simulate_point_targets(p, targets, noise_db=-20)

steps = range_doppler_algorithm(raw, p, window="hamming")

viz.plot_chirp(p).savefig(out / "00_chirp.png", dpi=120)
viz.plot_pipeline(steps, p).savefig(out / "01_pipeline.png", dpi=110)
viz.plot_impulse_response(steps["slc"], p).savefig(out / "02_impulse_response.png", dpi=120)
print(f"figures written to {out}")
