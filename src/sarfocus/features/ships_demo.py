"""A piece of sea with ships whose position is known, drawn as a focused Stripmap image.

    sea      speckle x waves (Gamma texture, ~30 m) x wind (calm on the left, windy on the right, +9 dB)
    ships    a handful of bright points in a rectangle, one of them stronger (the bridge, a corner)
    radar    everything goes through the same limited bandwidth: points become small crosses (side lobes)

The brightness is physical (m^2 of radar cross section), but the numbers are invented: a sea at -22 dB in the calm and
-13 dB in the wind, a ship of length l returning about l^2 / 10 m^2. Ships do not move, there is no land.
The waves follow the law that the detector supposes: a real sea may have a longer tail. So this tells whether the
detector is *right*, not how well it works on a real sea.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import fft2, fftfreq, ifft2, irfft2, rfft2, rfftfreq
from scipy.special import gammaincinv, ndtr

from ..slc import SLC

AZ_M, RG_M, INCIDENCE = 4.0, 2.3, 35.0
CALM_DB, WIND_DB, NOISE_DB = -22.0, -13.0, -27.0
WAVES_NU = 8.0                     # shape of the texture

#        across, along the image (0..1), length, width [m], heading [deg from the track]
FLEET = [(0.12, 0.15, 220, 32, 30), (0.22, 0.42, 90, 15, 75), (0.10, 0.62, 25, 7, 10), (0.27, 0.22, 15, 5, 120),
         (0.18, 0.85, 12, 4, 45), (0.33, 0.72, 40, 9, 150), (0.36, 0.52, 15, 5, 60),
         (0.72, 0.14, 300, 45, 100), (0.85, 0.36, 90, 15, 20), (0.93, 0.62, 40, 9, 80), (0.78, 0.68, 25, 7, 140),
         (0.90, 0.84, 15, 5, 35), (0.68, 0.82, 12, 4, 0),
         (0.50, 0.30, 330, 55, 5), (0.522, 0.30, 25, 7, 5)]        # a small boat 260 m from a very large ship


def radar_response(shape, share: float = 0.8, alpha: float = 0.75) -> np.ndarray:
    """What the radar lets through: `share` of the sampled band, with a Hamming taper. A point of amplitude 1 keeps a peak of 1."""
    h = 1.0
    for axis, n in enumerate(shape):
        f = fftfreq(n) / share
        w = np.where(np.abs(f) <= 0.5, alpha + (1 - alpha) * np.cos(2 * np.pi * f), 0)
        h = h * (w / w.mean()).reshape((-1, 1) if axis == 0 else (1, -1))
    return h.astype(np.float32)


def waves(shape, cell, nu: float, size_m: float, rng) -> np.ndarray:
    """Gamma texture of mean 1 and shape nu, correlated over about size_m."""
    g = rng.standard_normal(shape, np.float32)
    fy, fx = fftfreq(shape[0], cell[0])[:, None], rfftfreq(shape[1], cell[1])[None]
    g = irfft2(rfft2(g, workers=-1) * np.exp(-(np.pi * size_m / 2) ** 2 * (fy**2 + fx**2)), shape, workers=-1)
    p = ndtr(np.linspace(-6, 6, 2001))
    return np.interp(g / g.std(), np.linspace(-6, 6, 2001), gammaincinv(nu, p) / nu).astype(np.float32)


def simulate_sea(fleet=None, shape=(3000, 3000), nu: float = WAVES_NU, calm_db: float = CALM_DB, wind_db: float = WIND_DB,
                 seed: int = 0) -> tuple[SLC, list[dict]]:
    """The image, and the list of the ships that are really in it."""
    fleet = FLEET if fleet is None else fleet
    rng = np.random.default_rng(seed)
    n, k = shape
    dx = RG_M / np.sin(np.radians(INCIDENCE))
    y, x = np.arange(n) * AZ_M, np.arange(k) * dx
    # ---- wind: a front ~1.5 km wide, slightly wavy
    front = x[None] - x[-1] * (0.55 + 0.05 * np.sin(2 * np.pi * y / y[-1]))[:, None]
    wind = calm_db + (wind_db - calm_db) * (0.5 + 0.5 * np.tanh(front / 750.0))
    sigma = 10 ** (wind / 10)
    if np.isfinite(nu):
        sigma *= waves(shape, (AZ_M, dx), nu, 30.0, rng)
    sigma += 10 ** (NOISE_DB / 10)
    # ---- each sample of sea returns sigma0 x its surface, with a random phase
    img = np.empty(shape, np.complex64)
    img.real, img.imag = rng.standard_normal(shape, np.float32), rng.standard_normal(shape, np.float32)
    img *= np.sqrt(sigma * AZ_M * dx / 2).astype(np.float32)
    # ---- ships
    truth = []
    ships = np.random.default_rng([seed, 1])
    for across, along, length, width, heading in fleet:
        row, col = along * (n - 1), across * (k - 1)
        m = max(4, round(length / 5))
        u, v = ships.uniform(-0.5, 0.5, m) * length, ships.uniform(-0.5, 0.5, m) * width
        u[:2] = -0.45 * length, 0.45 * length                                  # bow and stern
        a = np.radians(heading)
        i = np.rint(row + (u * np.cos(a) - v * np.sin(a)) / AZ_M).astype(int)
        j = np.rint(col + (u * np.sin(a) + v * np.cos(a)) / dx).astype(int)
        share = ships.exponential(1.0, m) + 0.2
        share *= 0.7 / share.sum()
        share[2] += 0.3
        rcs = length**2 / 10
        ok = (i >= 0) & (i < n) & (j >= 0) & (j < k)
        np.add.at(img, (i[ok], j[ok]), (np.sqrt(rcs * share) * np.exp(2j * np.pi * ships.uniform(size=m)))[ok].astype(np.complex64))
        truth.append({"row": row, "col": col, "length_m": length, "width_m": width, "heading_deg": heading, "rcs_m2": rcs,
                      "sea_db": float(wind[int(row), int(col)])})
    img = ifft2(fft2(img, workers=-1, overwrite_x=True) * radar_response(shape), workers=-1, overwrite_x=True)
    meta = {"product": "S1X_DEMO_SHIPS", "mode": "SM", "polarisation": "vv", "wavelength_m": 0.05546576, "range_pixel_m": RG_M,
            "azimuth_pixel_m": AZ_M, "incidence_deg": [INCIDENCE] * 2, "looks": [1, 1], "simulated": True}
    return SLC(img.astype(np.complex64), meta), truth
