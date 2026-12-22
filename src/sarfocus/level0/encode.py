"""The other way round: write synthetic Level-0 packets (FDBAQ encoder).

Not needed to process real data, but it is the best way to *understand* (and
test) the decoder: we know exactly what went in, so we can check what comes
out. It also lets us turn the point-target simulator into a fake Sentinel-1
`.dat` file and run the whole chain on it.

The encoder is simple on purpose (the real instrument is smarter):
  * the caller picks the BRC of each block (default 4 = 16 levels),
  * THIDX is chosen so that the sigma factor matches the block's std,
  * each sample goes to the nearest reconstruction level.
"""

import numpy as np

from .constants import (F_REF, FDBAQ_BLOCK, HUFFMAN_CODES, SIGMA_FACTOR, SIMPLE_THIDX_MAX,
                        SYNC_MARKER, reconstruction_table)

_RECON = reconstruction_table()


class _Bits:
    """Bit-by-bit writer: slow but easy to read (used for the uncompressed format in the tests)."""

    def __init__(self):
        self.chunks = []
        self.n = 0

    def put(self, value: int, nbits: int):
        self.chunks.append(format(value, f"0{nbits}b") if nbits else "")
        self.n += nbits

    def put_code(self, code: str):
        self.chunks.append(code)
        self.n += len(code)

    def align16(self):
        self.put(0, (-self.n) % 16)

    def tobytes(self) -> bytes:
        s = "".join(self.chunks)
        return int(s, 2).to_bytes(len(s) // 8, "big") if s else b""


def _code_tables():
    """Huffman codes as numbers, with the sign bit in front: VALUE[brc, sign, mcode] on LENGTH bits."""
    value, length = np.zeros((5, 2, 16), np.uint32), np.zeros((5, 16), np.int64)
    for brc, codes in HUFFMAN_CODES.items():
        for m, code in enumerate(codes):
            length[brc, m] = 1 + len(code)
            value[brc, 0, m] = int("0" + code, 2)
            value[brc, 1, m] = int("1" + code, 2)
    return value, length


_VALUE, _LENGTH = _code_tables()


def _pack(values: np.ndarray, lengths: np.ndarray) -> bytes:
    """Write each value on its own number of bits, one after another, padded to 16-bit words."""
    pos = np.cumsum(lengths) - lengths                  # where each code starts
    total = int(lengths.sum())
    k = np.arange(total) - np.repeat(pos, lengths)      # bit number inside its code
    bits = (np.repeat(values, lengths) >> (np.repeat(lengths, lengths) - 1 - k).astype(np.uint32)) & 1
    return np.packbits(np.concatenate([bits.astype(np.uint8), np.zeros(-total % 16, np.uint8)])).tobytes()


def choose_thidx(sigma: float, brc: int) -> int:
    """Smallest THIDX in the 'normal' range whose sigma factor reaches the block
    std; or a 'simple' THIDX when the signal is so weak that integers suffice."""
    levels = len(HUFFMAN_CODES[brc])
    if sigma < (levels - 1) / 3:          # integer levels 0..levels-1 cover ~3 sigma
        return SIMPLE_THIDX_MAX[brc]
    t = int(np.searchsorted(SIGMA_FACTOR, sigma))
    return int(np.clip(t, SIMPLE_THIDX_MAX[brc] + 1, 255))


def quantise(x: np.ndarray, brc: int, thidx: int):
    """Nearest reconstruction level: returns (sign bits, mcodes, reconstructed values)."""
    n = len(HUFFMAN_CODES[brc])
    levels = _RECON[brc, thidx, :n]
    m = np.abs(np.abs(x)[:, None] - levels[None, :]).argmin(axis=1)
    s = (x < 0).astype(int)
    return s, m, np.where(s == 1, -1, 1) * levels[m]


def encode_fdbaq(samples: np.ndarray, brc=None):
    """Encode 2*NQ complex samples. Returns (user_data bytes, nq, reconstructed
    samples, brc per block, thidx per block)."""
    samples = np.asarray(samples)
    nq = samples.size // 2
    nb = (nq + FDBAQ_BLOCK - 1) // FDBAQ_BLOCK
    chans = [samples[0::2].real, samples[1::2].real, samples[0::2].imag, samples[1::2].imag]
    brc = np.full(nb, 4) if brc is None else np.broadcast_to(np.asarray(brc), (nb,))
    thidx = np.zeros(nb, int)
    q = [np.zeros(nq) for _ in range(4)]
    codes = [[None] * nb for _ in range(4)]             # per channel and block: (values, lengths)
    for b in range(nb):
        sl = slice(b * FDBAQ_BLOCK, min((b + 1) * FDBAQ_BLOCK, nq))
        sigma = np.std(np.concatenate([c[sl] for c in chans]))
        thidx[b] = choose_thidx(sigma, int(brc[b]))
        for ch in range(4):
            s, m, q[ch][sl] = quantise(chans[ch][sl], int(brc[b]), thidx[b])
            codes[ch][b] = (_VALUE[brc[b], s, m], _LENGTH[brc[b], m])
    out = b""
    for ch in range(4):
        values, lengths = [], []
        for b in range(nb):
            if ch in (0, 2):                            # BRC before the IE codes, THIDX before the QE codes
                values.append([brc[b] if ch == 0 else thidx[b]])
                lengths.append([3 if ch == 0 else 8])
            values.append(codes[ch][b][0])
            lengths.append(codes[ch][b][1])
        out += _pack(np.concatenate(values).astype(np.uint32), np.concatenate(lengths).astype(np.int64))
    recon = np.empty(2 * nq, complex)
    recon[0::2] = q[0] + 1j * q[2]
    recon[1::2] = q[1] + 1j * q[3]
    return out, nq, recon, brc, thidx


def _signed15(value: float) -> int:
    mag = int(round(abs(value)))
    return ((1 if value >= 0 else 0) << 15) | min(mag, 0x7FFF)


def build_packet(user_data: bytes, nq: int, *, count=0, time_s=0.0, pri_s=1 / 1700, swst_s=100e-6,
                 txpl_s=40e-6, txprr_hz_per_s=1.0e12, rgdec=0, rank=9, signal_type=0, ecc=1,
                 baq_mode=12, polarisation=1, swl_s=None, swath=1) -> bytes:
    """Wrap user data in a primary + secondary header (same layout as packets.py reads)."""
    txprr = _signed15(txprr_hz_per_s * 2**21 / F_REF**2)
    txpsf_hz = -txprr_hz_per_s * txpl_s / 2              # chirp centred on 0 Hz
    txpsf = _signed15((txpsf_hz - txprr_hz_per_s / (4 * F_REF)) * 2**14 / F_REF)
    coarse = int(time_s)
    fine = int(round((time_s - coarse) * 2**16 - 0.5)) & 0xFFFF
    swl_s = swl_s if swl_s is not None else 2 * nq / 112.6e6

    def u(v, n):
        return int(v).to_bytes(n, "big")

    sec = b"".join([
        u(coarse, 4), u(fine, 2),
        u(SYNC_MARKER, 4), u(1, 4), u(ecc, 1), u(1, 1), u(0, 4),          # fixed ancillary
        u(count % 64, 1), u(0, 2),                                           # sub-commutated
        u(count, 4), u(count, 4),                                            # counters
        u(baq_mode & 0x1F, 1), u(31, 1), u(0, 1), u(rgdec, 1), u(8, 1),      # radar config
        u(txprr, 2), u(txpsf, 2), u(round(txpl_s * F_REF), 3), u(rank & 0x1F, 1),
        u(round(pri_s * F_REF), 3), u(round(swst_s * F_REF), 3), u(round(swl_s * F_REF), 3),
        u((polarisation & 7) << 20, 3),                                      # SAS SSB
        u((signal_type & 0xF) << 12 | (swath & 0xFF), 3),                    # SES SSB: signal type, swath
        u(nq, 2), u(0, 1),                                                   # sample count
    ])
    assert len(sec) == 62
    body = sec + user_data
    apid_word = (0 << 13) | (0 << 12) | (1 << 11) | (65 << 4) | 12
    prim = u(apid_word, 2) + u((3 << 14) | (count & 0x3FFF), 2) + u(len(body) - 1, 2)
    return prim + body


def write_synthetic_level0(path, raw: np.ndarray, p, rgdec: int, n_noise: int = 16, sigma: float = 25.0,
                           seed: int = 0) -> None:
    """Write a fake Sentinel-1 measurement file from a simulated raw matrix:
    `n_noise` noise packets (signal type 1, receiver listening with the
    transmitter off), then one FDBAQ echo packet per row of `raw`.

    p must use the sampling frequency of the chosen range decimation code
    (constants.sampling_frequency(rgdec)) so that the headers are consistent.
    """
    from .constants import C_LIGHT, DELTA_T_SUPPL, sampling_frequency
    assert abs(sampling_frequency(rgdec) - p.fs) < 1, "p.fs must match the range decimation code"
    rng = np.random.default_rng(seed)
    scale = sigma / (np.std(raw) + 1e-30)
    pri = 1 / p.prf
    t_first = 2 * p.r_near / C_LIGHT
    rank = int((t_first - DELTA_T_SUPPL) // pri)
    swst = t_first - DELTA_T_SUPPL - rank * pri
    common = dict(pri_s=pri, swst_s=swst, rank=rank, txpl_s=p.pulse_length,
                  txprr_hz_per_s=p.chirp_rate, rgdec=rgdec)
    with open(path, "wb") as f:
        count = 0
        for k in range(n_noise):
            noise = sigma / 5 * (rng.standard_normal(raw.shape[1]) + 1j * rng.standard_normal(raw.shape[1]))
            ud, nq, *_ = encode_fdbaq(noise, brc=0)
            f.write(build_packet(ud, nq, count=count, time_s=count * pri, signal_type=1, **common))
            count += 1
        for line in raw:
            ud, nq, *_ = encode_fdbaq(line * scale, brc=4)
            f.write(build_packet(ud, nq, count=count, time_s=count * pri, **common))
            count += 1
