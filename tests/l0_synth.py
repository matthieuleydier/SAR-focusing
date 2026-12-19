"""Build synthetic Sentinel-1 packets (an *encoder*), to test the decoder
without downloading 2 GB of data."""

import numpy as np

from sarfocus.level0.headers import FIELDS
from sarfocus.level0.tables import HUFFMAN_CODES, SYNC_MARKER


def set_field(header: np.ndarray, first_bit: int, n_bits: int, value: int):
    for k in range(n_bits):
        bit = (value >> (n_bits - 1 - k)) & 1
        pos = first_bit + k
        if bit:
            header[pos // 8] |= 1 << (7 - pos % 8)


def encode_fdbaq(mags, signs, brc, thidx) -> bytes:
    """mags/signs: (4, nq) arrays for IE, IO, QE, QO. brc/thidx: one per block."""
    nq = mags.shape[1]
    bits = []
    for ch in range(4):
        start = len(bits)
        for b in range(len(brc)):
            if ch == 0:
                bits += [int(c) for c in f"{brc[b]:03b}"]
            if ch == 2:
                bits += [int(c) for c in f"{thidx[b]:08b}"]
            for s in range(b * 128, min(nq, (b + 1) * 128)):
                bits.append(int(signs[ch, s]))
                bits += [int(c) for c in HUFFMAN_CODES[brc[b]][mags[ch, s]]]
        bits += [0] * ((-(len(bits) - start)) % 16)
    bits += [0] * ((-len(bits)) % 32)            # whole packet padded to 4 bytes
    return np.packbits(np.array(bits, dtype=np.uint8)).tobytes()


def make_packet(user_data: bytes, **fields) -> bytes:
    header = np.zeros(68, dtype=np.uint8)
    defaults = dict(sync_marker=SYNC_MARKER, packet_data_length=68 + len(user_data) - 7,
                    secondary_header_flag=1, process_id=65, packet_category=12,
                    pri=int(37.53472224e6 / 1700), range_decimation=4, txpl=1500)
    defaults.update(fields)
    for name, value in defaults.items():
        set_field(header, *FIELDS[name], int(value))
    return header.tobytes() + user_data


def random_fdbaq_packet(nq, rng, thidx_range=(0, 255), **fields):
    nb = -(-nq // 128)
    brc = rng.integers(0, 5, nb)
    thidx = rng.integers(*thidx_range, nb)
    mags = np.zeros((4, nq), dtype=int)
    for b in range(nb):
        sl = slice(b * 128, min(nq, (b + 1) * 128))
        mags[:, sl] = rng.integers(0, len(HUFFMAN_CODES[brc[b]]), (4, sl.stop - sl.start))
    signs = rng.integers(0, 2, (4, nq))
    data = encode_fdbaq(mags, signs, brc, thidx)
    packet = make_packet(data, number_of_quads=nq, baq_mode=12, **fields)
    return packet, mags, signs, brc, thidx


# ---------------------------------------------------------------------------
# A tiny fake product: simulated point-target echoes, FDBAQ-quantised
def quantise_block(x: np.ndarray, brc: int):
    """Pick THIDX so that the block's sigma factor matches its spread, then the
    nearest reconstruction level for each value. Returns (mags, signs, thidx)."""
    from sarfocus.level0.tables import (NORMALISED_RECONSTRUCTION_LEVELS as NRL,
                                        SIGMA_FACTORS, SIMPLE_RECONSTRUCTION_B)
    sf = np.asarray(SIGMA_FACTORS)
    first = len(SIMPLE_RECONSTRUCTION_B[brc])
    std = max(np.std(x), 1e-3)
    thidx = int(np.clip(np.argmin(np.abs(sf[first:255] - std)) + first, first, 254))
    levels = np.asarray(NRL[brc]) * sf[thidx]
    mags = np.argmin(np.abs(np.abs(x)[..., None] - levels), axis=-1)
    return mags, (x < 0).astype(int), thidx


def fake_product(path, n_echoes=64, nq=1024, seed=0):
    """Write a .dat with a few simulated point targets, chirp parameters in the headers."""
    from sarfocus.level0.tables import F_REF
    rng = np.random.default_rng(seed)
    fs = 4 / 9 * 4 * F_REF                         # range decimation code 4
    txpl = 1000                                    # ~26.6 us
    tp = txpl / F_REF
    kr_code = 2300                                 # ~41 MHz bandwidth
    kr = kr_code * (F_REF / 1e6) ** 2 / 2**21 * 1e12   # positive ramp
    bw = kr * tp
    f0_code = int(round((bw / 2 / 1e6 + kr / 1e12 / (4 * F_REF / 1e6)) / (F_REF / 1e6) * 2**14))
    t = np.arange(int(np.ceil(tp * fs))) / fs
    f0 = (kr / 1e12 / (4 * F_REF / 1e6) - f0_code * (F_REF / 1e6) / 2**14) * 1e6
    chirp = np.exp(2j * np.pi * (f0 * t + kr / 2 * t**2))
    echoes = 3 * (rng.standard_normal((n_echoes, 2 * nq)) + 1j * rng.standard_normal((n_echoes, 2 * nq)))
    for pos in (300, 900, 1400):
        echoes[:, pos:pos + t.size] += 40 * chirp[: 2 * nq - pos]
    packets = []
    for e in range(n_echoes):
        comps = [echoes[e].real[0::2], echoes[e].real[1::2], echoes[e].imag[0::2], echoes[e].imag[1::2]]
        nb = -(-nq // 128)
        brc = np.full(nb, 3)
        mags = np.zeros((4, nq), int); signs = np.zeros((4, nq), int); thidx = np.zeros(nb, int)
        for b in range(nb):
            sl = slice(b * 128, min(nq, (b + 1) * 128))
            block = np.concatenate([c[sl] for c in comps])
            _, _, thidx[b] = quantise_block(block, 3)
            for ch in range(4):
                m, s, _ = quantise_block(comps[ch][sl], 3)
                from sarfocus.level0.tables import NORMALISED_RECONSTRUCTION_LEVELS as NRL, SIGMA_FACTORS
                lv = np.asarray(NRL[3]) * SIGMA_FACTORS[thidx[b]]
                mags[ch, sl] = np.argmin(np.abs(np.abs(comps[ch][sl])[:, None] - lv), axis=1)
                signs[ch, sl] = s
        data = encode_fdbaq(mags, signs, brc, thidx)
        packets.append(make_packet(data, number_of_quads=nq, baq_mode=12, swath_number=1,
                                   coarse_time=1000, fine_time=e * 38, pri_count=e,
                                   txpl=txpl, txprr=(1 << 15) | kr_code, txpsf=f0_code,
                                   polarisation=1, rx_channel_id=1))
    open(path, "wb").write(b"".join(packets))
    return [300, 900, 1400]
