"""Step 0b: decode the compressed I/Q samples of a packet (FDBAQ).

Sentinel-1 cannot send 10-bit raw samples to the ground (too much data), so
on board each block of 128 samples is quantised adaptively (FDBAQ):

* the instrument measures how bright the block is and picks
  - a Bit Rate Code BRC (0..4): how many quantisation levels -> which Huffman codebook
  - a threshold index THIDX (0..255): the block "gain" (sigma factor)
* each sample is then sent as 1 sign bit + a Huffman magnitude code.

The user data of one packet is laid out as four channels, one after the other,
each padded to a 16-bit word:

    IE (I of even samples) : [BRC 3 bits + 128 codes] per block
    IO (I of odd samples)  : [128 codes] per block
    QE (Q of even samples) : [THIDX 8 bits + 128 codes] per block
    QO (Q of odd samples)  : [128 codes] per block

Decoding = walk the Huffman tree bit by bit, then map (BRC, THIDX, code) to an
amplitude with the reconstruction tables, then interleave IE/IO and QE/QO.

The loops are plain Python, so they are easy to read. With numba installed
(`uv sync --extra fast`) they are compiled and ~100x faster; without numba a
full file would take hours, but a few echoes are fine.
"""

from __future__ import annotations

import numpy as np

from .tables import (HUFFMAN_CODES, NORMALISED_RECONSTRUCTION_LEVELS, SIGMA_FACTORS,
                     SIMPLE_RECONSTRUCTION_B)

try:
    from numba import njit, prange
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - depends on the environment
    HAVE_NUMBA = False
    prange = range

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

BLOCK = 128  # samples per BAQ block (per channel)


# ----------------------------------------------------------------------------- tables
def build_huffman_trees() -> np.ndarray:
    """Turn the code words into binary trees: trees[brc, node, bit] = next node,
    or -(value + 1) when we reach a leaf."""
    trees = np.zeros((5, 32, 2), dtype=np.int16)
    for brc, codes in HUFFMAN_CODES.items():
        n_nodes = 1
        for value, word in enumerate(codes):
            node = 0
            for i, ch in enumerate(word):
                bit = int(ch)
                if i == len(word) - 1:
                    trees[brc, node, bit] = -(value + 1)
                else:
                    if trees[brc, node, bit] == 0:
                        trees[brc, node, bit] = n_nodes
                        n_nodes += 1
                    node = trees[brc, node, bit]
    return trees


def build_reconstruction_table() -> np.ndarray:
    """recon[brc, thidx, mcode] = reconstructed magnitude (before the sign)."""
    recon = np.zeros((5, 256, 16), dtype=np.float32)
    for brc, nrl in NORMALISED_RECONSTRUCTION_LEVELS.items():
        n = len(nrl)
        b = SIMPLE_RECONSTRUCTION_B[brc]
        for thidx in range(256):
            if thidx < len(b):                    # "simple reconstruction"
                recon[brc, thidx, :n - 1] = np.arange(n - 1)
                recon[brc, thidx, n - 1] = b[thidx]
            else:                                 # "normal reconstruction"
                recon[brc, thidx, :n] = np.asarray(nrl) * SIGMA_FACTORS[thidx]
    return recon


TREES = build_huffman_trees()
RECON = build_reconstruction_table()


# ----------------------------------------------------------------------------- decoders
@njit(cache=True)
def _bit(data, i):
    return (data[i >> 3] >> (7 - (i & 7))) & 1


@njit(cache=True)
def decode_fdbaq_user_data(data, nq, trees, recon, out, brc_out, thidx_out):
    """Decode one packet. `data` = user data bytes, nq = number of quads.
    Fills out (2*nq complex), brc_out and thidx_out (one per block).
    Returns the number of bits consumed, or -1 if the data ran out."""
    nbits = data.shape[0] * 8
    nb = (nq + BLOCK - 1) // BLOCK
    mags = np.empty((4, nq), dtype=np.uint8)
    signs = np.empty((4, nq), dtype=np.uint8)
    i = 0
    for ch in range(4):                  # 0 = IE, 1 = IO, 2 = QE, 3 = QO
        start = i
        for b in range(nb):
            if ch == 0:                  # BRC heads each IE block
                if i + 3 > nbits:
                    return -1
                brc_out[b] = (_bit(data, i) << 2) | (_bit(data, i + 1) << 1) | _bit(data, i + 2)
                i += 3
                if brc_out[b] > 4:
                    return -1
            if ch == 2:                  # THIDX heads each QE block
                if i + 8 > nbits:
                    return -1
                t = 0
                for k in range(8):
                    t = (t << 1) | _bit(data, i + k)
                thidx_out[b] = t
                i += 8
            brc = brc_out[b]
            for s in range(b * BLOCK, min(nq, (b + 1) * BLOCK)):
                if i >= nbits:
                    return -1
                signs[ch, s] = _bit(data, i)
                i += 1
                node = 0
                while True:              # walk down the Huffman tree
                    if i >= nbits:
                        return -1
                    nxt = trees[brc, node, _bit(data, i)]
                    i += 1
                    if nxt < 0:
                        mags[ch, s] = -nxt - 1
                        break
                    node = nxt
        i = start + ((i - start + 15) // 16) * 16   # pad channel to a 16-bit word
    for s in range(nq):                  # reconstruction + interleaving
        b = s // BLOCK
        lut = recon[brc_out[b], thidx_out[b]]
        v = np.empty(4, dtype=np.float32)
        for ch in range(4):
            v[ch] = -lut[mags[ch, s]] if signs[ch, s] else lut[mags[ch, s]]
        out[2 * s] = complex(v[0], v[2])        # even sample: IE + j QE
        out[2 * s + 1] = complex(v[1], v[3])    # odd sample:  IO + j QO
    return i


@njit(cache=True)
def decode_bypass_user_data(data, nq, out):
    """Bypass mode: plain 10-bit sign+magnitude samples, 4 channels padded to 16 bits."""
    words = (10 * nq + 15) // 16
    vals = np.empty((4, nq), dtype=np.float32)
    for ch in range(4):
        base = ch * words * 16
        for s in range(nq):
            i = base + 10 * s
            sign = _bit(data, i)
            m = 0
            for k in range(1, 10):
                m = (m << 1) | _bit(data, i + k)
            vals[ch, s] = -m if sign else m
    for s in range(nq):
        out[2 * s] = complex(vals[0, s], vals[2, s])
        out[2 * s + 1] = complex(vals[1, s], vals[3, s])
    return 0


@njit(parallel=True, cache=True)
def decode_many(raw, offsets, lengths, nqs, modes, trees, recon, out, brc, thidx, status):
    """Decode several packets in parallel into the rows of `out`."""
    for p in prange(offsets.shape[0]):
        data = raw[offsets[p] + 68: offsets[p] + lengths[p]]
        nq = nqs[p]
        if modes[p] >= 12:
            status[p] = decode_fdbaq_user_data(data, nq, trees, recon, out[p], brc[p], thidx[p])
        elif modes[p] == 0:
            status[p] = decode_bypass_user_data(data, nq, out[p])
        else:
            status[p] = -2               # BAQ 3/4/5-bit: not used by stripmap echoes
