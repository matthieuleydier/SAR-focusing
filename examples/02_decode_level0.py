"""Decode a Sentinel-1 Stripmap Level-0 product and look at every step.

    uv sync --extra fast                                  # numba: ~100x faster decoding
    uv run python examples/02_decode_level0.py            # first *.SAFE found in data/
    uv run python examples/02_decode_level0.py data/S1C_S1_RAW__0SDH_....SAFE --pol hv
    uv run python examples/02_decode_level0.py --count 8000 --first 20000
    uv run python examples/02_decode_level0.py --demo     # no product? a synthetic one

Figures go to figures/l0_*.png, the decoded echoes to data/raw_*.npz (input of
the next steps: RawEchoes.load(path)).
"""

import sys
from pathlib import Path as _Path

# Make `import sarfocus` work even if the editable install is not picked up
# (seen on macOS): use the package straight from src/.
sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

from sarfocus.level0 import Level0File, Level0Product, range_compress_with_replica, replica_chirp
from sarfocus.level0 import viz as l0viz

root = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("safe", nargs="?", help=".SAFE folder (default: first one in data/)")
ap.add_argument("--pol", default=None, help="hh, hv, vv or vh (default: first one)")
ap.add_argument("--first", type=int, default=None, help="first echo to decode (default: centred)")
ap.add_argument("--count", type=int, default=4096, help="number of echoes to decode (default 4096)")
ap.add_argument("--demo", action="store_true", help="build and decode a synthetic Level-0 file")
args = ap.parse_args()

out = root / "figures"
out.mkdir(exist_ok=True)
(root / "data").mkdir(exist_ok=True)

if args.demo:
    from sarfocus import RadarParams
    from sarfocus.simulate import simulate_point_targets
    from sarfocus.level0.constants import sampling_frequency
    from sarfocus.level0.encode import write_synthetic_level0
    p = RadarParams(fs=sampling_frequency(6), n_range=2048, n_azimuth=2048)
    sim = simulate_point_targets(p, [(0, 0, 1.0), (-1500, -1500, 0.8), (1800, 1800, 0.6)], noise_db=-10)
    dat = root / "data" / "synthetic-l0-demo.dat"
    write_synthetic_level0(dat, sim, p, rgdec=6)
    l0, tag = Level0File(dat), "demo"
else:
    safe = Path(args.safe) if args.safe else next(iter(sorted((root / "data").glob("*.SAFE"))), None)
    if safe is None:
        raise SystemExit("No .SAFE folder in data/: download one (scripts/fetch_s1_sm_l0.sh) or use --demo")
    product = Level0Product(safe)
    print(product)
    l0 = product.open(args.pol)
    tag = l0.path.stem.split("-")[4]

print("\n" + l0.summary() + "\n")

# 1. Headers along the whole acquisition (cheap: no sample decoded yet)
l0viz.plot_header_timeline(l0.headers).savefig(out / "l0_1_headers.png", dpi=110)

# 2. Choose the echoes to decode
n_echo = l0.echo_index().size
count = min(args.count, n_echo)
first = args.first if args.first is not None else max(0, n_echo // 2 - count // 2)

# 3. One packet opened up (the middle echo of our chunk)
l0viz.plot_packet_anatomy(l0, int(l0.echo_index()[first + count // 2])).savefig(out / "l0_2_packet.png", dpi=110)

# 4. Decode
t = time.time()
raw = l0.read_echoes(first=first, count=count)
print(f"decoded echoes {first}..{first + count - 1} -> matrix {raw.data.shape} in {time.time() - t:.1f} s, "
      f"{raw.decode_errors} packets with a length mismatch")
print(raw.params.summary())

l0viz.plot_fdbaq_maps(raw).savefig(out / "l0_3_fdbaq_maps.png", dpi=110)
l0viz.plot_raw(raw).savefig(out / "l0_4_raw.png", dpi=110)
l0viz.plot_spectra(raw).savefig(out / "l0_5_spectra.png", dpi=110)

# 5. The chirp from the headers, and a first range compression with it.
#    (Real echoes start when the chirp starts, so the peak lands at the target's range.
#    The --demo simulator centres its chirp instead: its peaks appear Tp/2 = ~0.75 km early.)
l0viz.plot_replica(raw.headers, 0).savefig(out / "l0_6_replica.png", dpi=110)
rc = range_compress_with_replica(raw.data, replica_chirp(raw.headers, 0))
l0viz.plot_range_compression_preview(raw, rc).savefig(out / "l0_7_range_compressed.png", dpi=110)

npz = root / "data" / f"raw_{tag}_{first}_{count}.npz"
raw.save(npz)
print(f"figures written to {out}, echoes saved to {npz}")
