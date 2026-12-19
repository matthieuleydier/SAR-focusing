"""First look at a real Sentinel-1 Level-0 product: headers, FDBAQ blocks,
decoded raw echoes, the transmitted chirp, and a first range compression.

    uv run python examples/02_level0_first_look.py                  # first .SAFE in data/
    uv run python examples/02_level0_first_look.py data/S1C_...SAFE --n-echoes 6000

Figures go to figures/level0_*.png, the decoded block to data/<product>_<pol>_block.npz
(reused by the next focusing steps).
"""

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

from sarfocus import viz_level0 as v
from sarfocus.level0 import open_safe
from sarfocus.range_compression import range_compress_with_replica

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("safe", nargs="?", help="path to the .SAFE folder (default: first one in data/)")
ap.add_argument("--n-echoes", type=int, default=4000, help="number of echoes to decode")
ap.add_argument("--start", type=float, default=0.5, help="where to start, as a fraction of the acquisition")
args = ap.parse_args()

safe = Path(args.safe) if args.safe else next(iter(sorted((ROOT / "data").glob("*.SAFE"))), None)
if safe is None:
    raise SystemExit("No .SAFE folder in data/. Run scripts/fetch_s1_sm_l0.sh first.")
out = ROOT / "figures"
out.mkdir(exist_ok=True)
print(f"Product: {safe.name}\n")

t0 = time.perf_counter()
channels = open_safe(safe)
for pol, l0 in channels.items():
    print(f"--- {pol.upper()} ---\n{l0.summary()}\n")
print(f"headers parsed in {time.perf_counter() - t0:.1f} s")

first = next(iter(channels.values()))
v.plot_packet_timeline(first.headers).savefig(out / "level0_1_packet_timeline.png", dpi=110)

# Pick a contiguous run of echoes with identical settings (the sampling window
# start SWST changes a few times along the orbit, which changes the echo length).
h = first.headers
echo = first.echo_indices()
k0 = int(args.start * (echo.size - 1))
ref = echo[k0]
same = (h["swst"][echo] == h["swst"][ref]) & (h["number_of_quads"][echo] == h["number_of_quads"][ref])
run = echo[k0:][np.cumprod(same[k0:]).astype(bool)][: args.n_echoes]
print(f"decoding {run.size} echoes starting at packet {run[0]} ...")

replica = first.chirp_replica(run[0])
fs = h["range_sampling_rate"][run[0]]
v.plot_replica(replica, fs).savefig(out / "level0_4_chirp_replica.png", dpi=120)

for pol, l0 in channels.items():
    t0 = time.perf_counter()
    # the same pulses in both channels: match them by their PRI counter
    idx = np.flatnonzero(np.isin(l0.headers["pri_count"], h["pri_count"][run]))
    echoes, brc, thidx = l0.decode(idx, with_block_info=True)
    print(f"{pol.upper()}: decoded {echoes.shape} in {time.perf_counter() - t0:.1f} s")
    v.plot_fdbaq_blocks(brc, thidx).savefig(out / f"level0_2_fdbaq_blocks_{pol}.png", dpi=110)
    v.plot_raw_echoes(echoes, l0.headers, idx, f"{pol.upper()} raw echoes").savefig(
        out / f"level0_3_raw_echoes_{pol}.png", dpi=110)
    rc = range_compress_with_replica(echoes, replica)
    v.plot_before_after_range_compression(echoes, rc, l0.headers, idx).savefig(
        out / f"level0_5_range_compressed_{pol}.png", dpi=110)
    keep = ("time", "pri_count", "near_range", "range_sampling_rate", "prf", "chirp_rate",
            "chirp_start_freq", "pulse_length", "swath_number", "rx_gain_db")
    np.savez(ROOT / "data" / f"{safe.stem}_{pol}_block.npz", echoes=echoes, replica=replica,
             **{k: l0.headers[k][idx] for k in keep})

print(f"\nfigures written to {out}")
