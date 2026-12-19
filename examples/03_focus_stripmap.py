"""Focus a real Sentinel-1 Stripmap Level-0 product into SLC images, and plot
every step of the Range-Doppler Algorithm. Same as `sarfocus focus`; read the
steps in sarfocus.pipeline.focus_product (orbit, range compression, Doppler
centroid, azimuth FFT, RCMC, azimuth compression).

    uv run python examples/03_focus_stripmap.py                    # newest .SAFE in data/
    uv run python examples/03_focus_stripmap.py --count 12000      # longer block (more RAM)
    uv run python examples/03_focus_stripmap.py --pols hh          # one polarisation only
    uv run python examples/03_focus_stripmap.py --demo             # synthetic product

Memory: one complex64 matrix is count x range samples x 8 bytes; the chain
holds about two of them at once (8192 x 25000 echoes ~ 3.3 GB).
Figures: outputs/<product>/figures/focus_*.png. SLCs: outputs/<product>/slc_<pol>.npz.
"""

import sys
from pathlib import Path as _Path

# Make `import sarfocus` work even if the editable install is not picked up
# (seen on macOS): use the package straight from src/.
sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import logging
from pathlib import Path

from sarfocus.pipeline import focus_product
from sarfocus.workspace import Workspace

ws = Workspace.default(Path(__file__).resolve().parents[1])
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("safe", nargs="?", help=".SAFE folder (default: newest one in data/)")
ap.add_argument("--pols", default=None, help="comma separated, e.g. hh,hv (default: all)")
ap.add_argument("--first", type=int, default=None, help="first echo (default: centred block)")
ap.add_argument("--count", type=int, default=8192, help="echoes to focus (default 8192)")
ap.add_argument("--range-window", default="hamming", help="hamming, kaiser2.5 or none")
ap.add_argument("--azimuth-window", default="hamming", help="hamming, kaiser2.5 or none")
ap.add_argument("--demo", action="store_true", help="write and focus a synthetic product")
args = ap.parse_args()
logging.basicConfig(level=logging.INFO, format="%(message)s")

if args.demo:
    from sarfocus.stripmap.simulate import write_fake_product
    safe = ws.data / "S1X_DEMO_RAW.SAFE"
    if not any(safe.glob("*.dat")):
        write_fake_product(safe)
else:
    safe = ws.find_product(args.safe)

focus_product(safe, pols=args.pols.split(",") if args.pols else None, first=args.first, count=args.count,
              range_window=args.range_window, azimuth_window=args.azimuth_window, out_dir=ws.output_dir(safe))
