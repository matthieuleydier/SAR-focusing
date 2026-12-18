"""SLC products: amplitude, intensity in dB, phase."""

import numpy as np


def amplitude(slc):
    return np.abs(slc)


def intensity_db(slc, floor_db: float = -60.0):
    p = np.abs(slc) ** 2
    db = 10 * np.log10(p / p.max() + 1e-30)
    return np.maximum(db, floor_db)


def phase(slc):
    return np.angle(slc)
