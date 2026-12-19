"""Simulated raw data with the *real-data* conventions, to test the chain:
echoes start at the target delay (like the Sentinel-1 replica), the beam is
squinted (Doppler centroid != 0) and has a sinc^2 azimuth antenna pattern."""

from __future__ import annotations

import numpy as np

from ..level0.constants import C_LIGHT


def chirp_replica(fs, pulse_length, bandwidth):
    t = np.arange(int(round(pulse_length * fs))) / fs
    kr = bandwidth / pulse_length
    return np.exp(2j * np.pi * (-bandwidth / 2 * t + kr / 2 * t**2)).astype(np.complex64)


def simulate(targets, n_az, n_rg, prf, fs, r_first, wavelength, v_eff, fdc=0.0,
             pulse_length=20e-6, bandwidth=40e6, antenna_length=12.3, noise=0.0, seed=0):
    """targets: list of (R0 [m], eta0 [s] zero-Doppler time from the first pulse, amplitude).
    Returns (raw (n_az, n_rg) complex64, replica)."""
    rep = chirp_replica(fs, pulse_length, bandwidth)
    eta = np.arange(n_az) / prf
    tau = 2 * (r_first + np.arange(n_rg) * C_LIGHT / (2 * fs)) / C_LIGHT
    kr = bandwidth / pulse_length
    raw = np.zeros((n_az, n_rg), np.complex64)
    for r0, eta0, amp in targets:
        R = np.sqrt(r0**2 + (v_eff * (eta - eta0)) ** 2)
        f_inst = -2 * v_eff**2 * (eta - eta0) / (wavelength * R)        # Doppler history
        # sinc^2 two-way antenna pattern, centred where the Doppler equals f_dc
        theta = wavelength * (f_inst - fdc) / (2 * v_eff)              # angle off beam centre
        pattern = np.sinc(antenna_length * theta / wavelength) ** 2
        lit = np.abs(theta) < wavelength / antenna_length
        for k in np.flatnonzero(lit):
            t = tau - 2 * R[k] / C_LIGHT
            inside = (t >= 0) & (t < pulse_length)
            ph = np.exp(2j * np.pi * (-bandwidth / 2 * t[inside] + kr / 2 * t[inside] ** 2))
            raw[k, inside] += amp * pattern[k] * np.exp(-4j * np.pi * R[k] / wavelength) * ph
    if noise:
        rng = np.random.default_rng(seed)
        raw += (noise / np.sqrt(2) * (rng.standard_normal(raw.shape)
                                      + 1j * rng.standard_normal(raw.shape))).astype(np.complex64)
    return raw, rep


def circular_orbit(t, altitude=700e3, inclination_deg=98.0):
    """A circular orbit in an Earth-fixed frame (Earth rotation ignored)."""
    from .orbit import WGS84_A
    rs = WGS84_A + altitude
    w = np.sqrt(3.986004418e14 / rs**3)
    inc = np.radians(inclination_deg)
    u = w * np.asarray(t, float)
    pos = rs * np.column_stack([np.cos(u), np.sin(u) * np.cos(inc), np.sin(u) * np.sin(inc)])
    vel = rs * w * np.column_stack([-np.sin(u), np.cos(u) * np.cos(inc), np.cos(u) * np.sin(inc)])
    return pos, vel


def _pvt_words(t, pos, vel):
    words = np.frombuffer(np.asarray(pos, ">f8").tobytes() + np.asarray(vel, ">f4").tobytes(), ">u2").astype(int)
    tw = int(round(t * 2**24))
    return np.concatenate([words, [(tw >> s) & 0xFFFF for s in (48, 32, 16, 0)], np.zeros(42, int)])


def write_fake_product(safe_dir, n_az=4096, n_rg=3072, fdc=120.0, n_clutter=400, seed=0,
                       pols=("hh", "hv")):
    """A small synthetic Stripmap .SAFE with a consistent orbit in the headers:
    bright points + random clutter, squinted beam, FDBAQ-encoded packets."""
    from pathlib import Path
    from ..level0.constants import DELTA_T_SUPPL, sampling_frequency
    from ..level0.encode import build_packet, encode_fdbaq
    from .orbit import Orbit, effective_velocity

    safe_dir = Path(safe_dir)
    safe_dir.mkdir(parents=True, exist_ok=True)
    rgdec, prf, txpl, bw = 4, 1700.0, 15e-6, 40e6
    fs = sampling_frequency(rgdec)
    t0 = 1000.0
    t_pk = t0 + np.arange(n_az) / prf
    t_orb = np.arange(t0 - 5, t_pk[-1] + 5, 1.0)
    pos, vel = circular_orbit(t_orb)
    orb = Orbit.from_pvt({"t": t_orb, "pos": pos, "vel": vel})
    r_first = 850e3
    dr = C_LIGHT / (2 * fs)
    geo = effective_velocity(orb, t_pk[n_az // 2], [r_first + n_rg / 2 * dr])
    v_eff = float(geo.v_eff[0])
    lam = C_LIGHT / 5.405e9
    rng = np.random.default_rng(seed)
    n_valid = n_rg - int(round(txpl * fs))
    pts = [(r_first + c * dr, r / prf, a) for c, r, a in
           [(0.3 * n_valid, 0.5 * n_az, 2.0), (0.55 * n_valid, 0.42 * n_az, 1.5), (0.8 * n_valid, 0.58 * n_az, 1.2)]]
    t_first = 2 * r_first / C_LIGHT
    pri = 1 / prf
    rank = int((t_first - DELTA_T_SUPPL) // pri)
    swst = t_first - DELTA_T_SUPPL - rank * pri
    for k, pol in enumerate(pols):
        clutter = [(r_first + rng.uniform(0.05, 0.95) * n_valid * dr, rng.uniform(0.15, 0.85) * n_az / prf,
                    rng.rayleigh(0.5 if pol == "hh" else 0.25)) for _ in range(n_clutter)]
        raw, _ = simulate(pts + clutter, n_az, n_rg, prf, fs, r_first, lam, v_eff, fdc=fdc,
                          pulse_length=txpl, bandwidth=bw, noise=0.3, seed=seed + k)
        scale = 25 / np.std(raw)
        with open(safe_dir / f"s1x-s1-raw-s-{pol}-demo.dat", "wb") as f:
            for i, line in enumerate(raw):
                ud, nq, *_ = encode_fdbaq(line * scale, brc=4)
                pk = bytearray(build_packet(ud, nq, count=i, time_s=t_pk[i], pri_s=pri, swst_s=swst, rank=rank,
                                            txpl_s=txpl, txprr_hz_per_s=bw / txpl, rgdec=rgdec,
                                            polarisation=1 if pol == "hh" else 2))
                j = i % 64
                if j == 0:
                    t_c = t_pk[i]
                    words = _pvt_words(t_c, orb.position(t_c)[0], orb.velocity(t_c)[0])
                pk[26] = j + 1
                pk[27:29] = int(words[j]).to_bytes(2, "big")
                f.write(bytes(pk))
    return safe_dir
