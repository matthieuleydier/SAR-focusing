"""Step 0a: find the packets in a Level-0 measurement file and read their headers.

A `*.dat` file is nothing but packets glued one after another. Every packet
starts with a 6-byte *primary header* whose last two bytes give the length of
the rest of the packet, so we can hop from packet to packet without decoding
anything else:

    | 6 B primary | 62 B secondary header | user data (compressed I/Q) |
    |<----------- packet data length + 1 + 6 bytes ----------------->|

The 62-byte *secondary header* is the radar's notebook for that one pulse:
when it was sent (time, PRI count), how (chirp rate, pulse length, PRI),
when the receiver listened (SWST = sampling window start, SWL = length),
how the samples were compressed (BAQ mode) and how many there are (NQ).

`parse_headers` returns a dict of numpy arrays, one entry per field, one
value per packet: easy to plot along the acquisition.
"""

from pathlib import Path

import numpy as np

from .constants import (C_LIGHT, DELTA_T_SUPPL, F_REF, HEADER_BYTES, RANGE_DECIMATION,
                        SYNC_MARKER, sampling_frequency)


def open_dat(path) -> np.ndarray:
    """Memory-map the file: nothing is read from disk until we touch it."""
    return np.memmap(Path(path), dtype=np.uint8, mode="r")


def packet_offsets(buf: np.ndarray, max_packets: int | None = None) -> np.ndarray:
    """Byte offset of every packet, found by reading only the length fields."""
    offsets = []
    o, n = 0, buf.size
    while o + HEADER_BYTES <= n:
        offsets.append(o)
        if max_packets and len(offsets) >= max_packets:
            break
        o += 7 + ((int(buf[o + 4]) << 8) | int(buf[o + 5]))
    return np.asarray(offsets, dtype=np.int64)


def _be(h: np.ndarray, start: int, nbytes: int) -> np.ndarray:
    """Big-endian unsigned integer made of bytes h[:, start:start+nbytes]."""
    v = np.zeros(h.shape[0], np.int64)
    for k in range(nbytes):
        v = (v << 8) | h[:, start + k]
    return v


def _signed15(v):
    """TXPRR / TXPSF: 1 sign bit (1 = positive) + 15-bit magnitude."""
    return np.where(v >> 15, 1, -1) * (v & 0x7FFF)


def parse_headers(buf: np.ndarray, offsets: np.ndarray) -> dict:
    """Decode primary + secondary headers of the packets at `offsets`.

    Raw fields keep their spec names (lowercase); fields converted to physical
    units have explicit unit suffixes (`_s`, `_hz`, `_db`, `_m`).
    """
    h = np.asarray(buf[offsets[:, None] + np.arange(HEADER_BYTES)[None, :]], np.int64)
    w0 = _be(h, 0, 2)
    w1 = _be(h, 2, 2)
    d = {
        "offset": offsets,
        # --- primary header (6 bytes)
        "packet_version": w0 >> 13,
        "pid": (w0 >> 4) & 0x7F,
        "pcat": w0 & 0xF,
        "sequence_count": w1 & 0x3FFF,
        "packet_length": _be(h, 4, 2) + 7,            # whole packet, in bytes
        # --- datation (6 bytes): GPS time of the pulse
        "coarse_time": _be(h, 6, 4),
        "fine_time": _be(h, 10, 2),
        # --- fixed ancillary data (14 bytes)
        "sync": _be(h, 12, 4),
        "data_take_id": _be(h, 16, 4),
        "ecc": h[:, 20],                               # measurement mode (S1..S6, IW...)
        "test_mode": (h[:, 21] >> 4) & 0x7,
        "rx_channel": h[:, 21] & 0xF,                  # 0 = V, 1 = H receive chain
        "instrument_config_id": _be(h, 22, 4),
        # --- sub-commutated ancillary data (3 bytes): orbit/attitude, 1 word/packet
        "subcom_index": h[:, 26],
        "subcom_word": _be(h, 27, 2),
        # --- counters (8 bytes)
        "space_packet_count": _be(h, 29, 4),
        "pri_count": _be(h, 33, 4),
        # --- radar configuration (28 bytes)
        "error_flag": h[:, 37] >> 7,
        "baq_mode": h[:, 37] & 0x1F,
        "baq_block_length": h[:, 38],
        "range_decimation": h[:, 40],
        "rx_gain": h[:, 41],
        "txprr": _be(h, 42, 2),
        "txpsf": _be(h, 44, 2),
        "txpl": _be(h, 46, 3),
        "rank": h[:, 49] & 0x1F,
        "pri": _be(h, 50, 3),
        "swst": _be(h, 53, 3),
        "swl": _be(h, 56, 3),
    }
    sas = _be(h, 59, 3)
    d["ssb_flag"] = sas >> 23                          # 0 = imaging/noise, 1 = calibration
    d["polarisation"] = (sas >> 20) & 0x7
    d["temperature_comp"] = (sas >> 18) & 0x3
    d["elevation_beam"] = (sas >> 12) & 0xF
    d["azimuth_beam"] = sas & 0x3FF
    ses = _be(h, 62, 3)
    d["cal_mode"] = ses >> 22
    d["tx_pulse_number"] = (ses >> 16) & 0x1F
    d["signal_type"] = (ses >> 12) & 0xF               # 0 = echo, 1 = noise, 8+ = calibration
    d["swap"] = (ses >> 8) & 0x1
    d["swath_number"] = ses & 0xFF
    # --- radar sample count (3 bytes)
    d["nq"] = _be(h, 65, 2)                            # number of quads (see fdbaq.py)

    # ---------------- physical units ----------------
    d["time_s"] = d["coarse_time"] + (d["fine_time"] + 0.5) * 2.0**-16   # GPS seconds
    d["fs_hz"] = np.array([sampling_frequency(r) if r in RANGE_DECIMATION else np.nan
                           for r in d["range_decimation"]])
    d["pri_s"] = d["pri"] / F_REF
    d["prf_hz"] = 1 / d["pri_s"]
    d["swst_s"] = d["swst"] / F_REF
    d["swl_s"] = d["swl"] / F_REF
    d["txpl_s"] = d["txpl"] / F_REF
    d["txprr_hz_per_s"] = _signed15(d["txprr"]) * F_REF**2 / 2**21
    d["txpsf_hz"] = d["txprr_hz_per_s"] / (4 * F_REF) + _signed15(d["txpsf"]) * F_REF / 2**14
    d["bandwidth_hz"] = np.abs(d["txprr_hz_per_s"]) * d["txpl_s"]
    d["rx_gain_db"] = -0.5 * d["rx_gain"]
    d["n_samples"] = 2 * d["nq"]                       # complex samples per echo
    # Two-way time to the first sample: pulses still in flight (rank) + window start
    d["first_sample_time_s"] = d["rank"] * d["pri_s"] + d["swst_s"] + DELTA_T_SUPPL
    d["near_range_m"] = C_LIGHT / 2 * d["first_sample_time_s"]
    d["sync_ok"] = d["sync"] == SYNC_MARKER
    return d


def select(headers: dict, index) -> dict:
    """Same dict, restricted to some packets (boolean mask or indices)."""
    return {k: v[index] for k, v in headers.items()}


def is_echo(headers: dict) -> np.ndarray:
    """Imaging echoes = what we focus. Everything else is noise or calibration."""
    return (headers["ssb_flag"] == 0) & (headers["signal_type"] == 0)


def missing_packets(headers: dict) -> np.ndarray:
    """Packets lost on the way to the ground show up as jumps > 1 in the
    space packet counter. Returns the jump size before each packet (0 = none)."""
    jump = np.diff(headers["space_packet_count"], prepend=headers["space_packet_count"][:1] - 1) - 1
    return np.maximum(jump, 0)


def summary(headers: dict) -> str:
    from .constants import BAQ_MODES, ECC_NAMES, POLARISATIONS, SIGNAL_TYPES
    n = headers["offset"].size
    echo = is_echo(headers)
    e = select(headers, echo) if echo.any() else headers

    def uniq(name, table=None, fmt="{}"):
        vals, counts = np.unique(headers[name], return_counts=True)
        return ", ".join(f"{(table or {}).get(int(v), fmt.format(v))} x{c}" for v, c in zip(vals, counts))

    dur = headers["time_s"][-1] - headers["time_s"][0]
    lines = [
        f"{n} packets over {dur:.2f} s, {missing_packets(headers).sum()} missing, "
        f"{(~headers['sync_ok']).sum()} bad sync markers",
        f"mode (ECC):      {uniq('ecc', ECC_NAMES)}",
        f"signal types:    {uniq('signal_type', SIGNAL_TYPES)}",
        f"polarisation:    {uniq('polarisation', POLARISATIONS)}",
        f"compression:     {uniq('baq_mode', BAQ_MODES)}",
        "--- imaging echoes only ---",
        f"echoes:          {echo.sum()}",
        f"PRF:             {np.median(e['prf_hz']):.2f} Hz",
        f"sampling fs:     {np.median(e['fs_hz'])/1e6:.3f} MHz",
        f"chirp:           {np.median(e['txpl_s'])*1e6:.2f} us, rate {np.median(e['txprr_hz_per_s']):.4e} Hz/s, "
        f"bandwidth {np.median(e['bandwidth_hz'])/1e6:.2f} MHz, start {np.median(e['txpsf_hz'])/1e6:.2f} MHz",
        f"samples/echo:    {np.unique(e['n_samples'])}",
        f"SWST values:     {np.unique(np.round(e['swst_s']*1e6, 3))} us",
        f"rank:            {np.unique(e['rank'])}  -> near range ~{np.median(e['near_range_m'])/1e3:.1f} km",
        f"Rx gain:         {np.unique(e['rx_gain_db'])} dB",
    ]
    return "\n".join(lines)
