"""Cutting an image into pieces that can be moved by a fraction of a pixel.

To resample an image, its spectrum must stand still around a known frequency. In Stripmap it does: one image = one
`Strip`. In IW and EW the beam rotates, so in every burst the Doppler centroid runs with the time t of the line
(t = 0 at mid-burst):

    f(t) = fc + kt t             kt = ks / alpha ~ 1700 Hz/s in IW1 (tops/steering.py)

over ~5000 Hz from the first to the last line of a burst, when there are only 486 lines per second. And it jumps back by
these 5000 Hz where the next burst starts. So each burst is one strip, with its own

    carrier phase  =  2 pi (fc t + kt t^2 / 2)

that is removed before the interpolation, and put back afterwards *at the interpolated position*.

This running Doppler is also why IW needs a finer alignment than Stripmap. An image read dt too early or too late has a
phase error 2 pi f(t) dt. In Stripmap f is ~0. At the edge of a burst it is +-2500 Hz: 1/100 line (0.02 ms, 14 cm on
the ground) is already 0.3 rad at the end of one burst and -0.3 rad at the start of the next: a jump at every seam.

Near a seam both bursts saw the same ground. The stitched image shows one of them; `SLC.extra` keeps the lines of the
other, which measure that jump (interferogram.py, step 2b).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Strip:
    data: np.ndarray              # lines row0, row0 + 1... of the image
    row0: int
    first: int                    # lines first .. last - 1 are the ones shown in the stitched image
    last: int
    prf: float                    # lines per second
    fc: np.ndarray                # Doppler at t = 0 [Hz]: polynomial of the column (numpy order, highest degree first)
    kt: np.ndarray                # its slope [Hz/s], same thing
    mid: float = 0.0              # line where t = 0

    @property
    def end(self) -> int:
        return self.row0 + self.data.shape[0]

    @property
    def rotates(self) -> bool:
        return bool(np.any(self.kt))

    def doppler(self, rows, cols):
        """Doppler centroid [Hz] at these (decimal) lines and columns."""
        return np.polyval(self.fc, cols) + np.polyval(self.kt, cols) * (np.asarray(rows) - self.mid) / self.prf

    def carrier(self, rows, cols):
        """The phase [rad] whose derivative along the lines is this Doppler."""
        t = (np.asarray(rows, float) - self.mid) / self.prf
        return 2 * np.pi * t * (np.polyval(self.fc, cols) + np.polyval(self.kt, cols) * t / 2)


def check_bursts(meta: dict) -> None:
    if not meta.get("bursts") or any("doppler_slope_hz_per_s" not in b for b in meta["bursts"]):
        raise ValueError(f"{meta.get('product', 'this image')} ({meta.get('mode')}) was cut, or focused before the {meta.get('mode')} interferograms "
                         "existed: what they need about the bursts was not kept. Focus it again")


def strips_of(slc) -> list[Strip]:
    """Stripmap: one strip. IW, EW: one per burst, with the lines it shares with its neighbours."""
    m = slc.meta
    if m.get("mode", "SM") not in ("IW", "EW"):
        fdc = float(np.mean(m.get("doppler_centroid_hz", [0.0])))
        return [Strip(slc.data, 0, 0, slc.shape[0], m["prf_hz"], np.array([fdc]), np.array([0.0]))]
    check_bursts(m)
    out = []
    for k, b in enumerate(m["bursts"]):
        before, after = (slc.extra.get(f"burst_{k}_{side}") for side in ("before", "after"))
        a, z = b["first_line"], b["last_line"] + 1
        pieces = [x for x in (before, slc.data[a:z], after) if x is not None and x.shape[0]]
        cols = np.linspace(0, slc.shape[1] - 1, len(b["doppler_slope_hz_per_s"]))
        fit = [np.polyfit(cols, b[key], min(3, cols.size - 1)) for key in ("doppler_mid_hz", "doppler_slope_hz_per_s")]
        out.append(Strip(np.concatenate(pieces) if len(pieces) > 1 else pieces[0], a - (0 if before is None else before.shape[0]),
                         a, z, m["prf_hz"], *fit, mid=b["mid_line"]))
    return out


def burst_doppler(alpha, fdc, ks: float, n: int = 5) -> dict:
    """What `strips_of` needs, for the metadata of an SLC: Doppler at mid-burst and its slope, for n columns from the first to
    the last. alpha, fdc: one value per column, see tops/focus.py."""
    at = np.rint(np.linspace(0, len(fdc) - 1, n)).astype(int)
    return {"doppler_mid_hz": (np.asarray(fdc)[at] / np.asarray(alpha)[at]).tolist(), "doppler_slope_hz_per_s": (ks / np.asarray(alpha)[at]).tolist()}


def partner(strip: Strip, others: list[Strip], row2) -> int | None:
    """The burst of the second image that saw the same ground as `strip`. row2(line) = where a line of the first image is in the
    second one. None: this ground is not in the second image."""
    if len(others) == 1 and not others[0].rotates:
        return 0
    mid = row2(strip.mid)
    k = int(np.argmin([abs(o.mid - mid) for o in others]))
    a, z = row2(strip.first), row2(strip.last)
    return k if min(z, others[k].end) - max(a, others[k].row0) > 0 else None
