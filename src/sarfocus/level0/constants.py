"""Numbers from the ESA packet specification (S1-IF-ASD-PL-0007, "Sentinel-1 SAR
Space Packet Protocol Data Unit"). Everything the decoder needs that is not in
the packets themselves lives here, so you can read it as a cheat sheet.
"""

import numpy as np

# The instrument's reference clock. Every time field in the headers (PRI, SWST,
# pulse length...) is counted in ticks of this clock.
F_REF = 37.53472224e6  # [Hz]

C_LIGHT = 299_792_458.0  # [m/s]

# Sentinel-1 carrier frequency (C-band).
FC = 5.405e9  # [Hz]

PRIMARY_HEADER_BYTES = 6
SECONDARY_HEADER_BYTES = 62
HEADER_BYTES = PRIMARY_HEADER_BYTES + SECONDARY_HEADER_BYTES
SYNC_MARKER = 0x352EF853  # every valid secondary header contains this word

# Extra delay in the receive chain, added to SWST to get the true time of the
# first sample (spec: delta_t_suppl = 320 / (8 F_REF), about 1.07 us).
DELTA_T_SUPPL = 320 / (8 * F_REF)

# Time the signal spends inside the instrument (cables, amplifiers), and not travelling to the ground:
# it makes everything look ~65 m too far, so we remove it from the time of the first sample. ESA measures
# it all along the orbit with calibration pulses that go through the electronics only, and writes it in
# its SLC annotations (internalTimeDelay). It barely changes for one satellite:
INTERNAL_DELAY_S = {
    "S1A": 0.4447e-6,    # ESA annotations, 2021 and 2022 (SM, IW, EW: the same within 1 ns)
    "S1B": 0.4370e-6,    # ESA annotations, 2021
    "S1C": 0.4151e-6,    # what `sarfocus compare` measured on one Stripmap product, 2026-12-19
    "S1D": 0.43e-6,      # unknown: mean of the others, right within a few metres
}

# ---- Range decimation: the on-board filter that sets the sampling rate ----
# code -> (L, M): fs = L/M * 4 F_REF ; and filter length NF in samples
RANGE_DECIMATION = {
    0: (3, 4), 1: (2, 3), 3: (5, 9), 4: (4, 9), 5: (3, 8), 6: (1, 3),
    7: (1, 6), 8: (3, 7), 9: (5, 16), 10: (3, 26), 11: (4, 11),
}


def sampling_frequency(rgdec: int) -> float:
    L, M = RANGE_DECIMATION[int(rgdec)]
    return L / M * 4 * F_REF


# ---- Header code tables, for readable labels in the plots ----
BAQ_MODES = {0: "bypass", 3: "BAQ 3-bit", 4: "BAQ 4-bit", 5: "BAQ 5-bit",
             12: "FDBAQ mode 0", 13: "FDBAQ mode 1", 14: "FDBAQ mode 2"}

SIGNAL_TYPES = {0: "echo", 1: "noise", 8: "Tx cal", 9: "Rx cal", 10: "EPDN cal",
                11: "TA cal", 12: "APDN cal", 15: "TxH cal iso"}

POLARISATIONS = {0: "H tx", 1: "H tx, H rx", 2: "H tx, V rx", 3: "H tx, V+H rx",
                 4: "V tx", 5: "V tx, H rx", 6: "V tx, V rx", 7: "V tx, V+H rx"}

# ECC number = which measurement mode / beam (table 3.2-4). S5 has a northern (N) and a
# southern (S) version. Codes 11-14 and 25-27 are Stripmap without interleaved calibration.
ECC_NAMES = {1: "S1", 2: "S2", 3: "S3", 4: "S4", 5: "S5-N", 6: "S6", 8: "IW", 9: "WV", 10: "S5-S",
             11: "S1 (no ical)", 12: "S2 (no ical)", 13: "S3 (no ical)", 14: "S4 (no ical)",
             25: "S5-N (no ical)", 26: "S5-S (no ical)", 27: "S6 (no ical)", 32: "EW"}

# ---------------------------------------------------------------------------
# FDBAQ: Flexible Dynamic Block Adaptive Quantisation
# ---------------------------------------------------------------------------
# The echo is cut into blocks of 128 samples ("quads", see fdbaq.py). For each
# block the instrument picks
#   - a Bit Rate Code BRC (0..4): how many quantisation levels -> 4..16
#   - a THreshold InDeX THIDX (0..255): how strong the signal is (a coarse sigma)
# and then writes every sample as a Huffman code: 1 sign bit + a magnitude code
# ("mcode"). Bright blocks get more levels, dark blocks fewer -> compression.
FDBAQ_BLOCK = 128

# Huffman codes of the magnitude (after the sign bit), index = mcode.
# Short codes for small magnitudes, because a Gaussian signal is mostly small.
HUFFMAN_CODES = {
    0: ["0", "10", "110", "111"],
    1: ["0", "10", "110", "1110", "1111"],
    2: ["0", "10", "110", "1110", "11110", "111110", "111111"],
    3: ["00", "01", "10", "110", "1110", "11110", "111110", "1111110",
        "11111110", "11111111"],
    4: ["00", "010", "011", "100", "101", "1100", "1101", "1110", "11110",
        "111110", "11111100", "11111101", "111111100", "111111101",
        "111111110", "111111111"],
}

# "Simple reconstruction": for weak blocks (small THIDX) the mcode *is* the value,
# except the largest mcode which maps to a slightly bigger value (table B_brc).
SIMPLE_THIDX_MAX = {0: 3, 1: 3, 2: 5, 3: 6, 4: 8}
SIMPLE_LAST_VALUE = {
    0: [3.0, 3.0, 3.16, 3.53],
    1: [4.0, 4.0, 4.08, 4.37],
    2: [6.0, 6.0, 6.0, 6.15, 6.5, 6.88],
    3: [9.0, 9.0, 9.0, 9.0, 9.36, 9.50, 10.1],
    4: [15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.22, 15.50, 16.05],
}

# "Normal reconstruction": value = NRL[brc][mcode] * SIGMA_FACTOR[thidx]
# NRL = Normalised Reconstruction Levels (quantiser levels for a unit Gaussian).
NRL = {
    0: [0.3637, 1.0915, 1.8208, 2.6406],
    1: [0.3042, 0.9127, 1.5216, 2.1313, 2.8426],
    2: [0.2305, 0.6916, 1.1528, 1.6140, 2.0754, 2.5369, 3.1191],
    3: [0.1702, 0.5107, 0.8511, 1.1916, 1.5321, 1.8726, 2.2131, 2.5536, 2.8942, 3.3744],
    4: [0.1130, 0.3389, 0.5649, 0.7908, 1.0167, 1.2428, 1.4687, 1.6947, 1.9206,
        2.1466, 2.3725, 2.5985, 2.8244, 3.0504, 3.2764, 3.6623],
}

# Sigma factor per THIDX: steps of ~0.627 up to THIDX 100, then ~1.25.
SIGMA_FACTOR = np.array([
    0.00, 0.63, 1.25, 1.88, 2.51, 3.13, 3.76, 4.39, 5.01, 5.64, 6.27, 6.89, 7.52, 8.15,
    8.77, 9.40, 10.03, 10.65, 11.28, 11.91, 12.53, 13.16, 13.79, 14.41, 15.04, 15.67,
    16.29, 16.92, 17.55, 18.17, 18.80, 19.43, 20.05, 20.68, 21.31, 21.93, 22.56, 23.19,
    23.81, 24.44, 25.07, 25.69, 26.32, 26.95, 27.57, 28.20, 28.83, 29.45, 30.08, 30.71,
    31.33, 31.96, 32.59, 33.21, 33.84, 34.47, 35.09, 35.72, 36.35, 36.97, 37.60, 38.23,
    38.85, 39.48, 40.11, 40.73, 41.36, 41.99, 42.61, 43.24, 43.87, 44.49, 45.12, 45.75,
    46.37, 47.00, 47.63, 48.25, 48.88, 49.51, 50.13, 50.76, 51.39, 52.01, 52.64, 53.27,
    53.89, 54.52, 55.15, 55.77, 56.40, 57.03, 57.65, 58.28, 58.91, 59.53, 60.16, 60.79,
    61.41, 62.04, 62.98, 64.24, 65.49, 66.74, 68.00, 69.25, 70.50, 71.76, 73.01, 74.26,
    75.52, 76.77, 78.02, 79.28, 80.53, 81.78, 83.04, 84.29, 85.54, 86.80, 88.05, 89.30,
    90.56, 91.81, 93.06, 94.32, 95.57, 96.82, 98.08, 99.33, 100.58, 101.84, 103.09,
    104.34, 105.60, 106.85, 108.10, 109.35, 110.61, 111.86, 113.11, 114.37, 115.62,
    116.87, 118.13, 119.38, 120.63, 121.89, 123.14, 124.39, 125.65, 126.90, 128.15,
    129.41, 130.66, 131.91, 133.17, 134.42, 135.67, 136.93, 138.18, 139.43, 140.69,
    141.94, 143.19, 144.45, 145.70, 146.95, 148.21, 149.46, 150.71, 151.97, 153.22,
    154.47, 155.73, 156.98, 158.23, 159.49, 160.74, 161.99, 163.25, 164.50, 165.75,
    167.01, 168.26, 169.51, 170.77, 172.02, 173.27, 174.53, 175.78, 177.03, 178.29,
    179.54, 180.79, 182.05, 183.30, 184.55, 185.81, 187.06, 188.31, 189.57, 190.82,
    192.07, 193.33, 194.58, 195.83, 197.09, 198.34, 199.59, 200.85, 202.10, 203.35,
    204.61, 205.86, 207.11, 208.37, 209.62, 210.87, 212.13, 213.38, 214.63, 215.89,
    217.14, 218.39, 219.65, 220.90, 222.15, 223.41, 224.66, 225.91, 227.17, 228.42,
    229.67, 230.93, 232.18, 233.43, 234.69, 235.94, 237.19, 238.45, 239.70, 240.95,
    242.21, 243.46, 244.71, 245.97, 247.22, 248.47, 249.73, 250.98, 252.23, 253.49,
    254.74, 255.99, 255.99,
])
assert SIGMA_FACTOR.size == 256


def reconstruction_table() -> np.ndarray:
    """Pre-computed |sample value| for every (brc, thidx, mcode): shape (5, 256, 16).
    Decoding a sample is then just: sign * table[brc, thidx, mcode]."""
    t = np.zeros((5, 256, 16))
    for brc, nrl in NRL.items():
        n = len(nrl)
        for thidx in range(256):
            if thidx <= SIMPLE_THIDX_MAX[brc]:
                t[brc, thidx, :n - 1] = np.arange(n - 1)
                t[brc, thidx, n - 1] = SIMPLE_LAST_VALUE[brc][thidx]
            else:
                t[brc, thidx, :n] = np.array(nrl) * SIGMA_FACTOR[thidx]
    return t


def huffman_lookup(max_len: int = 9):
    """Turn the code lists into lookup tables, so decoding never walks a tree:
    peek the next `max_len` bits, then
        mcode  = LUT_MCODE[brc, bits]
        length = LUT_LEN[brc, bits]   (how many bits this code really used)."""
    lut_m = np.zeros((5, 1 << max_len), np.uint8)
    lut_l = np.zeros((5, 1 << max_len), np.uint8)
    for brc, codes in HUFFMAN_CODES.items():
        for mcode, code in enumerate(codes):
            free = max_len - len(code)
            start = int(code, 2) << free
            lut_m[brc, start:start + (1 << free)] = mcode
            lut_l[brc, start:start + (1 << free)] = len(code)
    return lut_m, lut_l
