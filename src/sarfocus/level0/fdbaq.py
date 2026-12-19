"""Step 0b: turn the compressed user data of a packet back into complex samples.

Quads and channels
------------------
The receiver samples I and Q, and splits each into even and odd samples. The
packet stores these four *channels* one after another, each one padded to a
16-bit word:

    IE (I even) | IO (I odd) | QE (Q even) | QO (Q odd)

NQ ("number of quads") is the length of each channel, so an echo has 2*NQ
complex samples:  s[2k] = IE[k] + j QE[k],  s[2k+1] = IO[k] + j QO[k].

FDBAQ (BAQ modes 12, 13, 14)
----------------------------
Each channel is cut into blocks of 128 values. Per block:
  * IE channel: a 3-bit BRC (bit rate code) comes first, then 128 codes
  * QE channel: an 8-bit THIDX (threshold index) comes first, then 128 codes
  * IO, QO: just the codes (they reuse the block's BRC and THIDX)
A code is 1 sign bit (1 = negative) + a Huffman magnitude code "mcode", read
with the BRC's code table. Once BRC and THIDX are known, the sample value is
    sign * table[brc, thidx, mcode]                 (see constants.py)

Bypass (BAQ mode 0)
-------------------
No compression: 10-bit samples (1 sign + 9 magnitude bits).

Speed: the inner loops are plain Python on numpy arrays; if numba is installed
(`uv sync --extra fast`) they are compiled and run ~100x faster.
"""

import numpy as np

from .constants import FDBAQ_BLOCK, HEADER_BYTES, huffman_lookup, reconstruction_table

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:  # pure Python fallback: same code, just slower
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f


LUT_MCODE, LUT_LEN = huffman_lookup(9)
RECON = reconstruction_table().astype(np.float32)

# Per-packet "where are the channels" record, filled by the decoder:
# bit position of the end of IE, IO, QE, QO (relative to the start of user data)
N_CHANNELS = 4


@njit(cache=True)
def _peek(data, pos, n):
    """n (<= 17) bits starting at bit `pos`, as an integer (MSB first)."""
    p = pos >> 3
    w = (np.int64(data[p]) << 16) | (np.int64(data[p + 1]) << 8) | np.int64(data[p + 2])
    return (w >> (24 - (pos & 7) - n)) & ((1 << n) - 1)


@njit(cache=True)
def _decode_fdbaq(data, nq, lut_m, lut_l, recon, out, brc, thidx, ch_end):
    """Decode one packet. data = user data (+ >= 3 bytes of zero padding).
    Fills out (2*nq complex), brc/thidx (per block) and ch_end (4 bit positions).
    Returns the number of bytes used."""
    nb = (nq + FDBAQ_BLOCK - 1) // FDBAQ_BLOCK
    sign = np.empty((4, nq), np.int8)
    mcode = np.empty((4, nq), np.uint8)
    pos = np.int64(0)
    for ch in range(4):
        for b in range(nb):
            if ch == 0:
                brc[b] = _peek(data, pos, 3)
                pos += 3
            elif ch == 2:
                thidx[b] = _peek(data, pos, 8)
                pos += 8
            br = brc[b]
            if br > 4:          # corrupt data: stop here, caller sees garbage BRC
                return -1
            start = b * FDBAQ_BLOCK
            stop = min(start + FDBAQ_BLOCK, nq)
            for i in range(start, stop):
                sign[ch, i] = 1 - 2 * _peek(data, pos, 1)
                bits = _peek(data, pos + 1, 9)
                mcode[ch, i] = lut_m[br, bits]
                pos += 1 + np.int64(lut_l[br, bits])
        pos = (pos + 15) // 16 * 16          # each channel ends on a 16-bit word
        ch_end[ch] = pos
    for b in range(nb):
        start = b * FDBAQ_BLOCK
        stop = min(start + FDBAQ_BLOCK, nq)
        tab = recon[brc[b], thidx[b]]
        for i in range(start, stop):
            ie = sign[0, i] * tab[mcode[0, i]]
            io = sign[1, i] * tab[mcode[1, i]]
            qe = sign[2, i] * tab[mcode[2, i]]
            qo = sign[3, i] * tab[mcode[3, i]]
            out[2 * i] = ie + 1j * qe
            out[2 * i + 1] = io + 1j * qo
    return pos // 8


@njit(cache=True)
def _decode_bypass(data, nq, out, ch_end):
    vals = np.empty((4, nq), np.float32)
    words = (10 * nq + 15) // 16
    for ch in range(4):
        base = ch * words * 16
        for i in range(nq):
            v = _peek(data, base + 10 * i, 10)
            vals[ch, i] = (1 - 2 * (v >> 9)) * (v & 0x1FF)
        ch_end[ch] = base + words * 16
    for i in range(nq):
        out[2 * i] = vals[0, i] + 1j * vals[2, i]
        out[2 * i + 1] = vals[1, i] + 1j * vals[3, i]
    return 4 * words * 2


def decode_packet(packet: np.ndarray, nq: int, baq_mode: int) -> dict:
    """Decode the user data of one packet (`packet` = all its bytes, headers included).

    Returns a dict with the complex samples and everything the decoder learned
    on the way (for plots): BRC and THIDX of each block, where each channel
    ends, how many bytes were used.
    """
    user = np.concatenate([np.asarray(packet[HEADER_BYTES:], np.uint8), np.zeros(4, np.uint8)])
    out = np.zeros(2 * nq, np.complex64)
    nb = (nq + FDBAQ_BLOCK - 1) // FDBAQ_BLOCK
    brc = np.zeros(nb, np.uint8)
    thidx = np.zeros(nb, np.uint8)
    ch_end = np.zeros(N_CHANNELS, np.int64)
    if baq_mode in (12, 13, 14):
        used = _decode_fdbaq(user, nq, LUT_MCODE, LUT_LEN, RECON, out, brc, thidx, ch_end)
    elif baq_mode == 0:
        used = _decode_bypass(user, nq, out, ch_end)
    else:
        raise NotImplementedError(f"BAQ mode {baq_mode} (only FDBAQ 12-14 and bypass 0 are handled)")
    return {"samples": out, "brc": brc, "thidx": thidx, "channel_end_bits": ch_end,
            "bytes_used": int(used), "bytes_available": len(packet) - HEADER_BYTES}


@njit(cache=True)
def _decode_many(buf, offsets, lengths, nqs, cols, lut_m, lut_l, recon, out, brc, thidx, used):
    pad = np.zeros(4, np.uint8)
    ch_end = np.zeros(4, np.int64)
    for k in range(offsets.size):
        o = offsets[k]
        user = np.concatenate((buf[o + HEADER_BYTES:o + lengths[k]], pad))
        nq = nqs[k]
        line = np.zeros(2 * nq, np.complex64)
        used[k] = _decode_fdbaq(user, nq, lut_m, lut_l, recon, line, brc[k], thidx[k], ch_end)
        n = min(2 * nq, out.shape[1] - cols[k])
        out[k, cols[k]:cols[k] + n] = line[:n]


def decode_fdbaq_lines(buf, headers: dict, column_offset=None, n_range=None):
    """Decode many FDBAQ packets into a 2-D matrix (one row per packet).

    column_offset: where each echo starts in its row (to align echoes whose
                   sampling window SWST changes), default 0.
    Returns (matrix, brc_map, thidx_map, bytes_used).
    """
    n = headers["offset"].size
    nqs = headers["nq"].astype(np.int64)
    cols = np.zeros(n, np.int64) if column_offset is None else np.asarray(column_offset, np.int64)
    n_range = n_range or int((2 * nqs + cols).max())
    nb = int((nqs.max() + FDBAQ_BLOCK - 1) // FDBAQ_BLOCK)
    out = np.zeros((n, n_range), np.complex64)
    brc = np.zeros((n, nb), np.uint8)
    thidx = np.zeros((n, nb), np.uint8)
    used = np.zeros(n, np.int64)
    _decode_many(np.asarray(buf), headers["offset"].astype(np.int64), headers["packet_length"].astype(np.int64),
                 nqs, cols, LUT_MCODE, LUT_LEN, RECON, out, brc, thidx, used)
    return out, brc, thidx, used
