"""SLC products: the focused complex image, and what you can read from it.

The functions work on any complex array:

    amplitude(slc), intensity_db(slc), phase(slc)

The `SLC` class keeps the array *and* what it means (radar wavelength, pixel
spacing, where it comes from), so later steps (interferograms, coherence,
segmentation, ...) can use it without re-reading the Level-0 product:

    slc = SLC.load("outputs/<product>/slc_hh.npz")
    slc.data                  # (n_azimuth, n_range) complex64
    slc.meta["wavelength_m"]  # every number the focusing used
    look = slc.multilook(4, 1).intensity_db()     # speckle-reduced, square-ish pixels
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

C = 299_792_458.0


def amplitude(slc):
    return np.abs(slc)


def intensity_db(slc, floor_db: float = -60.0):
    p = np.abs(slc) ** 2
    db = 10 * np.log10(p / p.max() + 1e-30)
    return np.maximum(db, floor_db)


def phase(slc):
    return np.angle(slc)


@dataclass
class SLC:
    """A focused Single Look Complex image + its metadata.

    meta keys written by the focusing (`sarfocus.pipeline.focus_product`):
        product, polarisation, wavelength_m, prf_hz, fs_hz, r_first_m (slant range of column 0),
        range_pixel_m (slant), azimuth_pixel_m (on the ground), incidence_deg [near, far],
        first_echo (row 0 in the Level-0 echo numbering), azimuth_time_s (packet time of row 0),
        doppler_centroid_hz, v_eff_m_s, range_window, azimuth_window, looks [az, rg]
        and, if the .SAFE has a manifest: start_time, orbit_direction, relative_orbit, footprint.
    """
    data: np.ndarray
    meta: dict = field(default_factory=dict)
    # IW and EW: lines that a burst shares with its neighbours and that are not shown in `data`, needed by the
    # interferograms (features/strips.py): "burst_<k>_before" and "burst_<k>_after"
    extra: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ views
    @property
    def shape(self):
        return self.data.shape

    @property
    def pol(self) -> str:
        return self.meta.get("polarisation", "?")

    def amplitude(self) -> np.ndarray:
        return np.abs(self.data)

    def intensity(self) -> np.ndarray:
        return np.abs(self.data) ** 2

    def intensity_db(self, floor_db: float = -60.0) -> np.ndarray:
        return intensity_db(self.data, floor_db)

    def phase(self) -> np.ndarray:
        return np.angle(self.data)

    def slant_ranges(self) -> np.ndarray:
        return self.meta["r_first_m"] + np.arange(self.shape[1]) * self.meta["range_pixel_m"]

    def crop(self, rows=slice(None), cols=slice(None)) -> "SLC":
        rows = rows if isinstance(rows, slice) else slice(*rows)
        cols = cols if isinstance(cols, slice) else slice(*cols)
        meta = dict(self.meta)
        c0, r0 = cols.start or 0, rows.start or 0
        if "r_first_m" in meta:
            meta["r_first_m"] = meta["r_first_m"] + c0 * meta["range_pixel_m"]
        meta["first_echo"] = meta.get("first_echo", 0) + r0
        if "azimuth_time_s" in meta and "prf_hz" in meta:
            meta["azimuth_time_s"] = meta["azimuth_time_s"] + r0 / meta["prf_hz"]
        meta.pop("bursts", None)                      # their line numbers are those of the whole image
        return SLC(self.data[rows, cols].copy(), meta)

    def multilook(self, az: int = 1, rg: int = 1) -> "SLC":
        """Average az x rg pixels of *intensity* (speckle reduction). The result keeps the
        complex type for convenience: its phase is the mean phase, its modulus sqrt(mean |s|^2)."""
        n0, n1 = self.shape[0] // az * az, self.shape[1] // rg * rg
        x = self.data[:n0, :n1].reshape(n0 // az, az, n1 // rg, rg)
        p = (np.abs(x) ** 2).mean(axis=(1, 3))
        s = x.sum(axis=(1, 3))
        out = (np.sqrt(p) * np.exp(1j * np.angle(s))).astype(np.complex64)
        meta = dict(self.meta)
        lk = meta.get("looks", [1, 1])
        meta["looks"] = [lk[0] * az, lk[1] * rg]
        for k, f in (("range_pixel_m", rg), ("azimuth_pixel_m", az)):
            if k in meta:
                meta[k] = meta[k] * f
        if "prf_hz" in meta:
            meta["prf_hz"] = meta["prf_hz"] / az
        return SLC(out, meta)

    def ground_aspect(self) -> float:
        """Height/width ratio of one pixel on the ground (for imshow aspect=)."""
        m = self.meta
        inc = np.radians(np.mean(m.get("incidence_deg", [35.0])))
        return m.get("azimuth_pixel_m", 4.0) / (m.get("range_pixel_m", 2.3) / np.sin(inc))

    # ------------------------------------------------------------------ I/O
    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, data=self.data, meta=np.array(json.dumps(self.meta, default=_json_default)), **self.extra)
        return path

    @classmethod
    def load(cls, path, mmap: bool = False) -> "SLC":
        path = Path(path)
        if path.suffix == ".npy":                 # older outputs: slc_<pol>.npy + slc_meta.json
            meta_path = path.with_name("slc_meta.json")
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
            return cls(np.load(path, mmap_mode="r" if mmap else None), meta)
        with np.load(path) as z:
            return cls(z["data"], json.loads(str(z["meta"])), {k: z[k] for k in z.files if k not in ("data", "meta")})

    @staticmethod
    def peek(path) -> "SLCHeader":
        """Metadata and size only, without reading the image (1 GB for a Stripmap block)."""
        with zipfile.ZipFile(path) as z:
            with z.open("data.npy") as f:
                version = np.lib.format.read_magic(f)
                read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                shape = read(f)[0]
        with np.load(path) as z:
            return SLCHeader(tuple(shape), json.loads(str(z["meta"])))

    def __repr__(self):
        m = self.meta
        return (f"SLC({self.pol.upper()}, {self.shape[0]} x {self.shape[1]}, "
                f"{m.get('product', '?')}, looks {m.get('looks', [1, 1])})")


@dataclass
class SLCHeader:
    """What `SLC.peek` returns: enough to know where and when an image was taken."""
    shape: tuple
    meta: dict


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))
