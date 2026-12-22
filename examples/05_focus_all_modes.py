"""The four modes, one after the other, on synthetic products: same function, very
different radars. Same as `sarfocus demo --mode sm|iw|ew|wv`.

    uv run python examples/05_focus_all_modes.py                 # SM, IW, EW and WV (a few minutes)
    uv run python examples/05_focus_all_modes.py --modes iw wv   # only some

With a real product of any mode in data/: `uv run sarfocus focus`.
Figures: outputs/S1X_DEMO*_RAW/figures/, numbered in the order of the steps.
"""

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import logging
from pathlib import Path

from sarfocus.modes import MODES
from sarfocus.pipeline import run_demo
from sarfocus.workspace import Workspace

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--modes", nargs="+", default=["sm", "iw", "ew", "wv"], choices=["sm", "iw", "ew", "wv"])
args = ap.parse_args()
logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("numba").setLevel(logging.WARNING)
ws = Workspace.default(Path(__file__).resolve().parents[1])
for m in args.modes:
    mode = MODES[m.upper()]
    print(f"\n{'=' * 80}\n{mode.key} - {mode.name}\n{mode.summary}\nFocusing: {mode.focusing}\n{'=' * 80}")
    print("figures in", run_demo(ws, m) / "figures")
