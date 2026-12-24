"""Step 0c: from a .SAFE folder to a raw echo matrix ready for focusing.

    product = Level0Product("data/S1C_S1_RAW__0SDH_....SAFE")
    hh = product.open("hh")              # Level0File: headers of every packet
    print(hh.summary())
    raw = hh.read_echoes(first=0, count=3000)
    raw.data       # (n_azimuth, n_range) complex64: rows = pulses, columns = range samples
    raw.params     # RadarParams filled from the headers

Aligning the echoes
-------------------
Along a Stripmap acquisition the radar sometimes changes the start of its
listening window (SWST) to follow the Earth's curvature. If we just stacked
the echoes, the scene would jump sideways at each change. So each echo is
placed at column round((SWST - min SWST) * fs): column j is then always the
same slant range  R_j = c/2 * (t_first + j/fs).
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..modes import mode_of
from ..params import RadarParams
from . import fdbaq, packets
from .bursts import find_bursts
from .constants import C_LIGHT, FC, INTERNAL_DELAY_S


class Level0File:
    """One measurement file (*.dat) = one polarisation."""

    def __init__(self, path):
        self.path = Path(path)
        self.buf = packets.open_dat(self.path)
        self.offsets = packets.packet_offsets(self.buf)
        self.headers = packets.parse_headers(self.buf, self.offsets)
        # the file name says which satellite it is: s1c-s1-raw-s-hh-... (synthetic products: s1x, no delay)
        self.internal_delay_s = INTERNAL_DELAY_S.get(self.path.name[:3].upper(), 0.0)
        self.headers["first_sample_time_s"] = self.headers["first_sample_time_s"] - self.internal_delay_s
        self.headers["near_range_m"] = C_LIGHT / 2 * self.headers["first_sample_time_s"]

    def __len__(self):
        return self.offsets.size

    def summary(self) -> str:
        return f"{self.path.name}\n" + packets.summary(self.headers)

    def packet_bytes(self, i: int) -> np.ndarray:
        o, n = self.offsets[i], self.headers["packet_length"][i]
        return np.asarray(self.buf[o:o + n])

    def decode_packet(self, i: int) -> dict:
        """Decode one packet, keeping all the details (for the anatomy plot)."""
        h = self.headers
        return fdbaq.decode_packet(self.packet_bytes(i), int(h["nq"][i]), int(h["baq_mode"][i]))

    def echo_index(self) -> np.ndarray:
        return np.flatnonzero(packets.is_echo(self.headers))

    @property
    def mode(self) -> str:
        """Acquisition mode written in the headers: SM, IW, EW or WV."""
        return mode_of(self.headers)

    def bursts(self) -> list:
        """The bursts (IW, EW) or vignettes (WV) of the file, see bursts.py."""
        return find_bursts(self.headers)

    def read_echoes(self, first: int = 0, count: int | None = None, align: bool = True,
                    packet_index=None, columns: tuple[float, int] | None = None) -> "RawEchoes":
        """Decode `count` imaging echoes starting at echo number `first`, or exactly the
        packets in `packet_index` (e.g. one burst, see bursts.py).

        columns=(t_first, n): keep only n range samples, the first one at the two-way time
        t_first. Everything is decoded, but 1024 echoes at a time: little memory is needed."""
        if packet_index is not None:
            idx = np.asarray(packet_index)
        else:
            idx = self.echo_index()
            idx = idx[first: None if count is None else first + count]
        if idx.size == 0:
            raise ValueError("no echo packets in this range")
        h = packets.select(self.headers, idx)
        if not np.isin(h["baq_mode"], (12, 13, 14)).all():
            raise NotImplementedError(f"BAQ modes {np.unique(h['baq_mode'])}: only FDBAQ is handled here")
        fs = float(np.median(h["fs_hz"]))
        if columns is not None:
            return self._read_columns(h, idx, fs, *columns)
        t0 = h["first_sample_time_s"].min()
        cols = np.round((h["first_sample_time_s"] - t0) * fs).astype(np.int64) if align else None
        if not fdbaq.HAVE_NUMBA:
            print(f"[sarfocus] decoding {idx.size} echoes in pure Python: this is slow. "
                  "Install numba for ~100x speed:  uv sync --extra fast")
        data, brc, thidx, used = fdbaq.decode_fdbaq_lines(self.buf, h, cols)
        bad = used != h["packet_length"] - packets.HEADER_BYTES
        return RawEchoes(data=data, headers=h, brc=brc, thidx=thidx, first_sample_time_s=t0,
                         params=radar_params(h, *data.shape[::-1], t0), packet_index=idx,
                         decode_errors=int(bad.sum()))

    def _read_columns(self, h, idx, fs, t0: float, n: int, chunk: int = 1024) -> "RawEchoes":
        nb = int(-(-h["nq"].max() // fdbaq.FDBAQ_BLOCK))
        data = np.zeros((idx.size, n), np.complex64)
        brc, thidx = np.zeros((idx.size, nb), np.uint8), np.zeros((idx.size, nb), np.uint8)
        errors = 0
        for a in range(0, idx.size, chunk):
            rows = slice(a, a + chunk)
            part = packets.select(h, rows)
            start = np.round((part["first_sample_time_s"] - t0) * fs).astype(np.int64)      # column of each echo
            d, b, th, used = fdbaq.decode_fdbaq_lines(self.buf, part, start - start.min())
            lo, hi = max(0, int(start.min())), min(n, int(start.min()) + d.shape[1])
            if hi > lo:
                data[rows, lo:hi] = d[:, lo - start.min():hi - start.min()]
            brc[rows, :b.shape[1]], thidx[rows, :b.shape[1]] = b, th
            errors += int((used != part["packet_length"] - packets.HEADER_BYTES).sum())
        return RawEchoes(data=data, headers=h, brc=brc, thidx=thidx, first_sample_time_s=t0,
                         params=radar_params(h, n, idx.size, t0), packet_index=idx, decode_errors=errors)


@dataclass
class RawEchoes:
    data: np.ndarray                 # (n_azimuth, n_range) complex64
    headers: dict                    # headers of these echoes only
    brc: np.ndarray                  # (n_azimuth, n_blocks) FDBAQ bit rate code per block
    thidx: np.ndarray                # (n_azimuth, n_blocks) FDBAQ threshold index per block
    first_sample_time_s: float       # two-way time of column 0
    params: RadarParams
    packet_index: np.ndarray         # packet number of each row in the file
    decode_errors: int = 0           # packets whose decoded length did not match the packet
    extra: dict = field(default_factory=dict)

    def range_axis(self) -> np.ndarray:
        fs = self.params.fs
        return C_LIGHT / 2 * (self.first_sample_time_s + np.arange(self.data.shape[1]) / fs)

    def azimuth_time(self) -> np.ndarray:
        t = self.headers["time_s"]
        return t - t[0]

    def save(self, path):
        """Save to .npz so the focusing steps don't have to decode again."""
        h = {f"h_{k}": v for k, v in self.headers.items()}
        np.savez(path, data=self.data, brc=self.brc, thidx=self.thidx,
                 first_sample_time_s=self.first_sample_time_s, packet_index=self.packet_index, **h)

    @classmethod
    def load(cls, path) -> "RawEchoes":
        z = np.load(path)
        h = {k[2:]: z[k] for k in z.files if k.startswith("h_")}
        t0 = float(z["first_sample_time_s"])
        data = z["data"]
        return cls(data=data, headers=h, brc=z["brc"], thidx=z["thidx"], first_sample_time_s=t0,
                   params=radar_params(h, data.shape[1], data.shape[0], t0),
                   packet_index=z["packet_index"])


def radar_params(h: dict, n_range: int, n_azimuth: int, t0: float) -> RadarParams:
    """Fill RadarParams from the headers.

    What the headers do *not* give: the platform velocity and the geometry
    (they come from the orbit). v_eff ~ 7100 m/s is a placeholder until we read
    the orbit; it only matters for azimuth focusing.
    """
    med = lambda k: float(np.median(h[k]))  # noqa: E731
    r_near = C_LIGHT / 2 * t0
    fs = med("fs_hz")
    return RadarParams(
        fc=FC, bandwidth=med("bandwidth_hz"), pulse_length=med("txpl_s"), fs=fs,
        prf=med("prf_hz"), v_eff=7100.0, antenna_length=12.3,
        r_center=r_near + n_range / 2 * C_LIGHT / (2 * fs),
        n_range=n_range, n_azimuth=n_azimuth,
    )


def replica_chirp(h: dict, i: int = 0) -> np.ndarray:
    """The transmitted pulse, rebuilt from the header of packet i:
        s(t) = exp(j 2 pi (TXPSF t + TXPRR t^2 / 2)),  0 <= t < TXPL
    sampled at fs. This is the matched filter for range compression."""
    fs, tp = h["fs_hz"][i], h["txpl_s"][i]
    t = np.arange(int(round(tp * fs))) / fs
    return np.exp(2j * np.pi * (h["txpsf_hz"][i] * t + h["txprr_hz_per_s"][i] / 2 * t**2))


def range_compress_with_replica(data: np.ndarray, rep: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Matched filter with the real replica: the peak of an echo lands at the
    column where the echo *starts* (= two-way time to the target).
    Done in chunks of rows, in single precision, to keep memory low."""
    from scipy import fft
    nfft = fft.next_fast_len(data.shape[1] + rep.size)
    H = np.conj(fft.fft(rep.astype(np.complex64), nfft))
    out = np.empty(data.shape, np.complex64)
    for a in range(0, data.shape[0], chunk):
        block = fft.fft(data[a:a + chunk], nfft, axis=1)
        out[a:a + chunk] = fft.ifft(block * H[None, :], axis=1)[:, :data.shape[1]]
    return out


class Level0Product:
    """A Level-0 .SAFE folder: one measurement file per polarisation."""

    def __init__(self, safe_dir):
        self.path = Path(safe_dir)
        self.files = {}
        self._opened: dict[str, Level0File] = {}
        for f in sorted(self.path.glob("*.dat")):
            parts = f.stem.split("-")
            if f.stem.endswith(("-annot", "-index")) or len(parts) < 5:
                continue
            self.files[parts[4].lower()] = f          # s1c-s1-raw-s-hh-... -> "hh"
        if not self.files:
            raise FileNotFoundError(f"no measurement *.dat file in {self.path}")

    @property
    def polarisations(self):
        return list(self.files)

    def open(self, pol: str | None = None) -> Level0File:
        """The file of one polarisation, headers parsed (kept, so the second call is free)."""
        pol = (pol or self.polarisations[0]).lower()
        if pol not in self._opened:
            self._opened[pol] = Level0File(self.files[pol])
        return self._opened[pol]

    def __repr__(self):
        return f"Level0Product({self.path.name}, pols={self.polarisations})"
