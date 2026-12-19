"""Step 1: range compression.

The radar sends a long chirp (Tp = 10 us -> ~1.5 km long!) to put a lot of
energy on the ground. Correlating each echo with a copy of the chirp (matched
filter) squeezes it back to a short pulse of width ~1/B.

Done in the frequency domain:  S_rc(f) = S(f) * conj(Replica(f)).
"""

import numpy as np

from .params import RadarParams
from .simulate import replica


def range_matched_filter(p: RadarParams, window: str | None = None) -> np.ndarray:
    H = np.conj(np.fft.fft(replica(p)))
    if window == "hamming":
        # taper the spectrum: lower sidelobes, slightly wider main lobe
        f = np.fft.fftfreq(p.n_range, 1 / p.fs)
        inband = np.abs(f) <= p.bandwidth / 2
        w = np.where(inband, 0.54 + 0.46 * np.cos(2 * np.pi * f / p.bandwidth), 0)
        H = H * w
    return H


def range_compress(raw: np.ndarray, p: RadarParams, window: str | None = None) -> np.ndarray:
    """Range-compress every echo (rows) of `raw`."""
    H = range_matched_filter(p, window)
    return np.fft.ifft(np.fft.fft(raw, axis=1) * H[None, :], axis=1)


def range_compress_with_replica(echoes: np.ndarray, replica: np.ndarray) -> np.ndarray:
    """Range compression with an arbitrary replica (e.g. rebuilt from the L0 headers).

    Correlation c[k] = sum_j x[k + j] conj(r[j]): the peak sits at the sample where
    the echo of a scatterer *starts*, i.e. at its two-way delay. The last
    len(replica) samples only hold partial echoes.
    """
    n, m = echoes.shape[1], replica.size
    nfft = 1 << int(np.ceil(np.log2(n + m - 1)))
    H = np.conj(np.fft.fft(replica, nfft))
    out = np.fft.ifft(np.fft.fft(echoes, nfft, axis=1) * H[None, :], axis=1)
    return out[:, :n].astype(np.complex64)
