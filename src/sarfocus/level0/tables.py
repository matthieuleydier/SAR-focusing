"""Constants and look-up tables of the Sentinel-1 space-packet format.

All values come from the ESA document "Sentinel-1 SAR Space Packet Protocol
Data Unit" (S1-IF-ASD-PL-0007, issue 13). The numeric tables were cross-checked
against the open-source `s1isp` project (Apache-2.0, A. Valentino).
"""

from fractions import Fraction

C_LIGHT = 299_792_458.0      # speed of light [m/s]
F_REF = 37.53472224e6          # reference frequency [Hz]: every time field counts in 1/F_REF
SYNC_MARKER = 0x352EF853       # first word of the fixed ancillary data, sanity check
PRIMARY_HEADER_BYTES = 6
SECONDARY_HEADER_BYTES = 62
HEADER_BYTES = PRIMARY_HEADER_BYTES + SECONDARY_HEADER_BYTES   # user data starts here

SIGNAL_TYPES = {0: "echo", 1: "noise", 8: "tx_cal", 9: "rx_cal", 10: "epdn_cal",
                11: "ta_cal / tx_cal_iso", 12: "apdn_cal", 15: "txh_cal_iso"}
BAQ_MODES = {0: "bypass", 3: "BAQ 3-bit", 4: "BAQ 4-bit", 5: "BAQ 5-bit",
             12: "FDBAQ mode 0", 13: "FDBAQ mode 1", 14: "FDBAQ mode 2"}
POLARISATIONS = {0: "H tx only", 1: "HH", 2: "HV", 3: "H tx, H+V rx",
                 4: "V tx only", 5: "VH", 6: "VV", 7: "V tx, V+H rx"}

# Range decimation code -> decimation ratio. Sampling frequency = ratio * 4 * F_REF.
RANGE_DECIMATION = {
    0: Fraction(3, 4), 1: Fraction(2, 3), 3: Fraction(5, 9), 4: Fraction(4, 9),
    5: Fraction(3, 8), 6: Fraction(1, 3), 7: Fraction(1, 6), 8: Fraction(3, 7),
    9: Fraction(5, 16), 10: Fraction(3, 26), 11: Fraction(4, 11),
}
# The matching swaths, handy for a sanity check (stripmap S1..S6)
RANGE_DECIMATION_SWATHS = {1: "S1, WV1", 3: "S2", 4: "S3", 5: "S4", 6: "S5", 9: "S6, IW3",
                           0: "full bandwidth", 7: "EW1", 8: "IW1", 10: "EW2-5", 11: "IW2, WV2"}

# ---------------------------------------------------------------------------
# FDBAQ: Flexible Dynamic Block Adaptive Quantisation
#
# Each block of 128 samples is Huffman coded with one of 5 codebooks, chosen by
# the Bit Rate Code (BRC): BRC 0 = few levels (dark areas) ... BRC 4 = 16 levels.
# Each sample = 1 sign bit (1 = negative) + a magnitude code ("M-code").
# The code words below are the magnitude codes, value -> bit string.
HUFFMAN_CODES = {
    0: ["0", "10", "110", "111"],
    1: ["0", "10", "110", "1110", "1111"],
    2: ["0", "10", "110", "1110", "11110", "111110", "111111"],
    3: ["00", "01", "10", "110", "1110", "11110", "111110", "1111110", "11111110", "11111111"],
    4: ["00", "010", "011", "100", "101", "1100", "1101", "1110", "11110", "111110",
        "11111100", "11111101", "111111100", "111111101", "111111110", "111111111"],
}

# Simple reconstruction (low THIDX): M-code is used as is, except the largest
# one which is replaced by B[brc][thidx]   (Table 5.2-1)
SIMPLE_RECONSTRUCTION_B = {
    0: [3.0000, 3.0000, 3.1600, 3.5300],
    1: [4.0000, 4.0000, 4.0800, 4.3700],
    2: [6.0000, 6.0000, 6.0000, 6.1500, 6.5000, 6.8800],
    3: [9.0000, 9.0000, 9.0000, 9.0000, 9.3600, 9.5000, 10.1000],
    4: [15.0000, 15.0000, 15.0000, 15.0000, 15.0000, 15.0000, 15.2200, 15.5000, 16.0500],
}

# Normal reconstruction (high THIDX): value = NRL[brc][mcode] * SIGMA_FACTOR[thidx]
# Normalised Reconstruction Levels (Table 5.2-2)
NORMALISED_RECONSTRUCTION_LEVELS = {
    0: [0.3637, 1.0915, 1.8208, 2.6406],
    1: [0.3042, 0.9127, 1.5216, 2.1313, 2.8426],
    2: [0.2305, 0.6916, 1.1528, 1.6140, 2.0754, 2.5369, 3.1191],
    3: [0.1702, 0.5107, 0.8511, 1.1916, 1.5321, 1.8726, 2.2131, 2.5536, 2.8942, 3.3744],
    4: [0.1130, 0.3389, 0.5649, 0.7908, 1.0167, 1.2428, 1.4687, 1.6947, 1.9206, 2.1466,
        2.3725, 2.5985, 2.8244, 3.0504, 3.2764, 3.6623],
}

# Sigma factors (Table 5.2-3), indexed by THIDX (8 bits, one per block)
SIGMA_FACTORS = [
    0.00, 0.63, 1.25, 1.88, 2.51, 3.13, 3.76, 4.39,
    5.01, 5.64, 6.27, 6.89, 7.52, 8.15, 8.77, 9.40,
    10.03, 10.65, 11.28, 11.91, 12.53, 13.16, 13.79, 14.41,
    15.04, 15.67, 16.29, 16.92, 17.55, 18.17, 18.80, 19.43,
    20.05, 20.68, 21.31, 21.93, 22.56, 23.19, 23.81, 24.44,
    25.07, 25.69, 26.32, 26.95, 27.57, 28.20, 28.83, 29.45,
    30.08, 30.71, 31.33, 31.96, 32.59, 33.21, 33.84, 34.47,
    35.09, 35.72, 36.35, 36.97, 37.60, 38.23, 38.85, 39.48,
    40.11, 40.73, 41.36, 41.99, 42.61, 43.24, 43.87, 44.49,
    45.12, 45.75, 46.37, 47.00, 47.63, 48.25, 48.88, 49.51,
    50.13, 50.76, 51.39, 52.01, 52.64, 53.27, 53.89, 54.52,
    55.15, 55.77, 56.40, 57.03, 57.65, 58.28, 58.91, 59.53,
    60.16, 60.79, 61.41, 62.04, 62.98, 64.24, 65.49, 66.74,
    68.00, 69.25, 70.50, 71.76, 73.01, 74.26, 75.52, 76.77,
    78.02, 79.28, 80.53, 81.78, 83.04, 84.29, 85.54, 86.80,
    88.05, 89.30, 90.56, 91.81, 93.06, 94.32, 95.57, 96.82,
    98.08, 99.33, 100.58, 101.84, 103.09, 104.34, 105.60, 106.85,
    108.10, 109.35, 110.61, 111.86, 113.11, 114.37, 115.62, 116.87,
    118.13, 119.38, 120.63, 121.89, 123.14, 124.39, 125.65, 126.90,
    128.15, 129.41, 130.66, 131.91, 133.17, 134.42, 135.67, 136.93,
    138.18, 139.43, 140.69, 141.94, 143.19, 144.45, 145.70, 146.95,
    148.21, 149.46, 150.71, 151.97, 153.22, 154.47, 155.73, 156.98,
    158.23, 159.49, 160.74, 161.99, 163.25, 164.50, 165.75, 167.01,
    168.26, 169.51, 170.77, 172.02, 173.27, 174.53, 175.78, 177.03,
    178.29, 179.54, 180.79, 182.05, 183.30, 184.55, 185.81, 187.06,
    188.31, 189.57, 190.82, 192.07, 193.33, 194.58, 195.83, 197.09,
    198.34, 199.59, 200.85, 202.10, 203.35, 204.61, 205.86, 207.11,
    208.37, 209.62, 210.87, 212.13, 213.38, 214.63, 215.89, 217.14,
    218.39, 219.65, 220.90, 222.15, 223.41, 224.66, 225.91, 227.17,
    228.42, 229.67, 230.93, 232.18, 233.43, 234.69, 235.94, 237.19,
    238.45, 239.70, 240.95, 242.21, 243.46, 244.71, 245.97, 247.22,
    248.47, 249.73, 250.98, 252.23, 253.49, 254.74, 255.99, 255.99,]
