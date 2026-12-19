"""Step 0a: walk through a Level-0 measurement file and parse every packet header.

A `.dat` file is just packets glued one after the other. Each packet is one
radar pulse (an echo, or a calibration / noise measurement):

    byte 0          6                                   68                end
         | primary  | secondary header (62 bytes)       | user data: the   |
         | header   | time, PRI, SWST, chirp, BAQ ...   | compressed I/Q   |

The primary header tells us the packet length, so we can hop from packet to
packet without decoding anything. Then all the 68-byte headers are gathered in a
(n_packets, 68) array and every field is cut out of it with vectorised bit
operations: one numpy column per field.
"""

from __future__ import annotations

import numpy as np

from .tables import C_LIGHT, F_REF, HEADER_BYTES, RANGE_DECIMATION, SYNC_MARKER

# Field name -> (first bit, number of bits), counted from the start of the packet,
# most significant bit first (big endian). From S1-IF-ASD-PL-0007 section 3.
FIELDS = {
    # --- primary header (6 bytes) ---
    "packet_version":       (0, 3),
    "packet_type":          (3, 1),
    "secondary_header_flag": (4, 1),
    "process_id":           (5, 7),
    "packet_category":      (12, 4),
    "sequence_flags":       (16, 2),
    "packet_sequence_count": (18, 14),
    "packet_data_length":   (32, 16),   # packet length - 7
    # --- datation service ---
    "coarse_time":          (48, 32),   # GPS seconds
    "fine_time":            (80, 16),   # fraction of second * 2^16
    # --- fixed ancillary data ---
    "sync_marker":          (96, 32),
    "data_take_id":         (128, 32),
    "ecc_number":           (160, 8),   # measurement mode (1..6 = stripmap S1..S6)
    "test_mode":            (169, 3),
    "rx_channel_id":        (172, 4),   # 0 = V, 1 = H
    "instrument_config_id": (176, 32),
    # --- sub-commutated ancillary data (orbit / attitude, 1 word per packet) ---
    "subcom_word_index":    (208, 8),
    "subcom_word":          (216, 16),
    # --- counters ---
    "space_packet_count":   (232, 32),
    "pri_count":            (264, 32),
    # --- radar configuration support service ---
    "error_flag":           (296, 1),
    "baq_mode":             (299, 5),
    "baq_block_length":     (304, 8),
    "range_decimation":     (320, 8),
    "rx_gain":              (328, 8),   # * -0.5 dB
    "txprr":                (336, 16),  # tx pulse ramp rate (sign + magnitude)
    "txpsf":                (352, 16),  # tx pulse start frequency (sign + magnitude)
    "txpl":                 (368, 24),  # tx pulse length
    "rank":                 (395, 5),   # number of PRIs between transmit and echo
    "pri":                  (400, 24),
    "swst":                 (424, 24),  # sampling window start time
    "swl":                  (448, 24),  # sampling window length
    "ssb_flag":             (472, 1),   # SAS: 0 = imaging, 1 = calibration
    "polarisation":         (473, 3),
    "temperature_compensation": (476, 2),
    "elevation_beam_address": (480, 4),
    "azimuth_beam_address": (486, 10),
    "cal_mode":             (496, 2),   # SES
    "tx_pulse_number":      (499, 5),
    "signal_type":          (504, 4),   # 0 = echo, 1 = noise, 8.. = calibration
    "swap":                 (511, 1),
    "swath_number":         (512, 8),
    # --- radar sample count ---
    "number_of_quads":      (520, 16),  # complex samples per echo = 2 * NQ
}


def packet_offsets(raw: np.ndarray) -> np.ndarray:
    """Byte offset of every packet in the file, by hopping with the length field."""
    offsets = []
    pos, size = 0, raw.size
    while pos + HEADER_BYTES <= size:
        offsets.append(pos)
        pos += ((int(raw[pos + 4]) << 8) | int(raw[pos + 5])) + 7
    return np.asarray(offsets, dtype=np.int64)


def extract_field(headers: np.ndarray, first_bit: int, n_bits: int) -> np.ndarray:
    """Cut a big-endian bit field out of every row of `headers` (n, 68) uint8."""
    b0, b1 = first_bit // 8, (first_bit + n_bits - 1) // 8
    word = np.zeros(headers.shape[0], dtype=np.uint64)
    for b in range(b0, b1 + 1):                       # glue the bytes that hold the field
        word = (word << np.uint64(8)) | headers[:, b].astype(np.uint64)
    shift = (b1 + 1) * 8 - (first_bit + n_bits)       # drop the bits on the right
    return ((word >> np.uint64(shift)) & np.uint64((1 << n_bits) - 1)).astype(np.int64)


def _sign_magnitude(value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sentinel-1 16-bit sign+magnitude: top bit SET means POSITIVE."""
    sign = np.where(value >> 15, 1.0, -1.0)
    return sign, (value & 0x7FFF).astype(float)


def physical_values(f: dict) -> dict:
    """Convert raw header counts into physical units (SI)."""
    out = {}
    out["time"] = f["coarse_time"] + (f["fine_time"] + 0.5) / 2**16          # [s] GPS
    s, m = _sign_magnitude(f["txprr"])
    ramp_mhz_per_us = s * m * (F_REF / 1e6) ** 2 / 2**21
    out["chirp_rate"] = ramp_mhz_per_us * 1e12                                # [Hz/s]
    s, m = _sign_magnitude(f["txpsf"])
    out["chirp_start_freq"] = (ramp_mhz_per_us / (4 * F_REF / 1e6) + s * m * (F_REF / 1e6) / 2**14) * 1e6  # [Hz]
    out["pulse_length"] = f["txpl"] / F_REF                                    # [s]
    out["pri_s"] = f["pri"] / F_REF                                            # [s]
    out["prf"] = 1 / np.where(out["pri_s"] > 0, out["pri_s"], np.nan)          # [Hz]
    out["swst_s"] = f["swst"] / F_REF                                          # [s]
    out["swl_s"] = f["swl"] / F_REF                                            # [s]
    out["rx_gain_db"] = -0.5 * f["rx_gain"]
    ratio = np.array([float(RANGE_DECIMATION.get(int(c), np.nan)) for c in f["range_decimation"]])
    out["range_sampling_rate"] = ratio * 4 * F_REF                             # [Hz]
    # Two-way delay of the first sample = rank PRIs + SWST + the decimation filter
    # transient (320 / 8 clock cycles), hence the slant range of the first sample.
    delay = f["rank"] * out["pri_s"] + out["swst_s"] + 320 / 8 / F_REF
    out["near_range"] = C_LIGHT / 2 * delay                                    # [m]
    out["n_samples"] = 2 * f["number_of_quads"]
    out["packet_length"] = f["packet_data_length"] + 7
    return out


def read_headers(path) -> dict:
    """Parse all packet headers of a Level-0 `.dat` file.

    Returns a dict of 1-D numpy arrays (one entry per packet): every raw field
    of FIELDS, the physical values of `physical_values`, plus `offset`, the
    byte position of the packet in the file.
    """
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    offsets = packet_offsets(raw)
    headers = raw[offsets[:, None] + np.arange(HEADER_BYTES)[None, :]]
    f = {name: extract_field(headers, *pos) for name, pos in FIELDS.items()}
    bad = np.count_nonzero(f["sync_marker"] != SYNC_MARKER)
    if bad:
        raise ValueError(f"{bad} packets with a wrong sync marker: is this a Sentinel-1 L0 file?")
    f.update(physical_values(f))
    f["offset"] = offsets
    return f


def summary(h: dict) -> str:
    """Human-readable overview of the acquisition."""
    from .tables import BAQ_MODES, POLARISATIONS, SIGNAL_TYPES
    n = len(h["offset"])
    types, counts = np.unique(h["signal_type"], return_counts=True)
    echo = h["signal_type"] == 0
    lines = [f"{n} packets, {h['time'][-1] - h['time'][0]:.2f} s of acquisition"]
    lines.append("signal types: " + ", ".join(f"{SIGNAL_TYPES.get(int(t), t)}={c}" for t, c in zip(types, counts)))
    if echo.any():
        e = {k: v[echo] for k, v in h.items()}
        def rng(k, scale=1, fmt=".3f"):
            lo, hi = np.nanmin(e[k]) * scale, np.nanmax(e[k]) * scale
            return f"{lo:{fmt}}" if np.isclose(lo, hi) else f"{lo:{fmt}} .. {hi:{fmt}}"
        lines += [
            f"swath number: {rng('swath_number', fmt='.0f')} | polarisation: "
            + ", ".join(sorted({POLARISATIONS[int(p)] for p in e['polarisation']}))
            + " | BAQ: " + ", ".join(sorted({BAQ_MODES.get(int(b), str(b)) for b in e['baq_mode']})),
            f"PRF: {rng('prf', fmt='.2f')} Hz | range sampling: {rng('range_sampling_rate', 1e-6)} MHz",
            f"chirp: length {rng('pulse_length', 1e6, '.2f')} us, rate {rng('chirp_rate', 1e-12, '.4f')} MHz/us, "
            f"bandwidth {np.nanmedian(np.abs(e['chirp_rate'] * e['pulse_length'])) / 1e6:.1f} MHz",
            f"samples per echo: {rng('n_samples', fmt='.0f')} | near range: {rng('near_range', 1e-3, '.2f')} km",
        ]
    return "\n".join(lines)
