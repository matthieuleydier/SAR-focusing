"""Decode a Sentinel-1 Stripmap Level-0 product and look at every step.
Same as `sarfocus decode`; the code of each step is in sarfocus.pipeline.decode_product.

    uv sync --extra fast                                  # numba: ~100x faster decoding
    uv run python examples/02_decode_level0.py            # newest *.SAFE in data/
    uv run python examples/02_decode_level0.py data/S1C_S1_RAW__0SDH_....SAFE --pol hv
    uv run python examples/02_decode_level0.py --count 8000 --first 20000
    uv run python examples/02_decode_level0.py --demo     # no product? a synthetic one

Figures go to outputs/<product>/figures/l0_*.png, the decoded echoes to
outputs/<product>/raw_<pol>_<first>_<count>.npz (RawEchoes.load(path)).
"""

import sys
from pathlib import Path as _Path

# Make `import sarfocus` work even if the editable install is not picked up
# (seen on macOS): use the package straight from src/.
sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import logging
from pathlib import Path

from sarfocus.pipeline import decode_product
from sarfocus.workspace import Workspace

ws = Workspace.default(Path(__file__).resolve().parents[1])
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("safe", nargs="?", help=".SAFE folder (default: newest one in data/)")
ap.add_argument("--pol", default=None, help="hh, hv, vv or vh (default: first one)")
ap.add_argument("--first", type=int, default=None, help="first echo to decode (default: centred)")
ap.add_argument("--count", type=int, default=4096, help="number of echoes to decode (default 4096)")
ap.add_argument("--demo", action="store_true", help="build and decode a synthetic Level-0 file")
args = ap.parse_args()
logging.basicConfig(level=logging.INFO, format="%(message)s")

if args.demo:
    from sarfocus import RadarParams
    from sarfocus.level0.constants import sampling_frequency
    from sarfocus.level0.encode import write_synthetic_level0
    from sarfocus.simulate import simulate_point_targets
    p = RadarParams(fs=sampling_frequency(6), n_range=2048, n_azimuth=2048)
    sim = simulate_point_targets(p, [(0, 0, 1.0), (-1500, -1500, 0.8), (1800, 1800, 0.6)], noise_db=-10)
    ws.data.mkdir(parents=True, exist_ok=True)
    source = ws.data / "synthetic-l0-demo.dat"
    write_synthetic_level0(source, sim, p, rgdec=6)
    out = ws.output_dir("synthetic-l0-demo")
    # (The demo simulator centres its chirp: its range-compressed peaks appear Tp/2 = ~0.75 km early.)
else:
    source = ws.find_product(args.safe)
    out = ws.output_dir(source)

decode_product(source, pol=args.pol, first=args.first, count=args.count, fig_dir=out / "figures", out_dir=out)
