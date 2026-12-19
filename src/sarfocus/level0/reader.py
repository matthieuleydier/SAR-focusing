"""Step 0c: from a .SAFE folder to a raw echo matrix (pulses x range samples)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import fdbaq
from .headers import read_headers, summary


def find_measurement_files(safe_dir) -> dict:
    """{'hh': Path, 'hv': Path, ...}: the measurement .dat files of a .SAFE folder
    (skipping the *-annot.dat and *-index.dat side files)."""
    files = {}
    for p in sorted(Path(safe_dir).glob("*.dat")):
        if p.stem.endswith(("-annot", "-index")):
            continue
        pol = p.stem.split("-")[4]          # s1c-s1-raw-s-hh-... -> 'hh'
        files[pol] = p
    if not files:
        raise FileNotFoundError(f"no measurement .dat file in {safe_dir}")
    return files


class Level0File:
    """One polarisation channel of a Level-0 product.

    >>> l0 = Level0File("data/S1C_...SAFE/s1c-s1-raw-s-hh-....dat")
    >>> print(l0.summary())
    >>> echoes = l0.decode(l0.echo_indices()[:3000])
    """

    def __init__(self, path):
        self.path = Path(path)
        self.headers = read_headers(self.path)

    def __len__(self):
        return len(self.headers["offset"])

    def summary(self) -> str:
        return summary(self.headers)

    def echo_indices(self, swath: int | None = None) -> np.ndarray:
        """Packet indices of the radar echoes (not calibration or noise)."""
        h = self.headers
        keep = h["signal_type"] == 0
        if swath is not None:
            keep &= h["swath_number"] == swath
        return np.flatnonzero(keep)

    def decode(self, indices=None, with_block_info: bool = False):
        """Decode the packets `indices` (default: all echoes) into a complex64
        matrix of shape (n_packets, max samples), zero-padded on the right.

        with_block_info=True also returns the FDBAQ BRC and THIDX of every block:
        (n_packets, n_blocks) arrays, nice to look at how the quantiser adapts.
        """
        h = self.headers
        idx = self.echo_indices() if indices is None else np.asarray(indices)
        nqs = h["number_of_quads"][idx].astype(np.int64)
        n_blocks = int(np.ceil(nqs.max() / fdbaq.BLOCK))
        out = np.zeros((idx.size, 2 * nqs.max()), dtype=np.complex64)
        brc = np.zeros((idx.size, n_blocks), dtype=np.uint8)
        thidx = np.zeros((idx.size, n_blocks), dtype=np.uint8)
        status = np.zeros(idx.size, dtype=np.int64)
        raw = np.asarray(np.memmap(self.path, dtype=np.uint8, mode="r"))
        fdbaq.decode_many(raw, h["offset"][idx], h["packet_length"][idx], nqs,
                          h["baq_mode"][idx], fdbaq.TREES, fdbaq.RECON, out, brc, thidx, status)
        if (status == -1).any():
            raise ValueError(f"{np.count_nonzero(status == -1)} packets ran out of bits while decoding")
        if (status == -2).any():
            raise NotImplementedError("BAQ 3/4/5-bit packets are not supported yet")
        return (out, brc, thidx) if with_block_info else out

    def chirp_replica(self, index: int | None = None) -> np.ndarray:
        """The transmitted chirp rebuilt from the header (TXPL, TXPSF, TXPRR),
        sampled at the range sampling rate: this is our range matched filter."""
        h = self.headers
        i = self.echo_indices()[0] if index is None else index
        fs, tp = h["range_sampling_rate"][i], h["pulse_length"][i]
        f0, kr = h["chirp_start_freq"][i], h["chirp_rate"][i]
        t = np.arange(int(np.ceil(tp * fs))) / fs
        return np.exp(2j * np.pi * (f0 * t + kr / 2 * t**2)).astype(np.complex64)


def open_safe(safe_dir) -> dict:
    """{'hh': Level0File, 'hv': Level0File} for a .SAFE folder."""
    return {pol: Level0File(p) for pol, p in find_measurement_files(safe_dir).items()}
