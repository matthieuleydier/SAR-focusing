"""Synthetic Sentinel-1 products for every mode: no download needed.

    write_demo_product("data/S1X_DEMO_IW_RAW.SAFE", "IW", bursts=3)

The timing is the real one (PRF, burst durations, beam rotation, order of the
sub-swaths). To stay small, the sub-swaths are only a few km wide and the chirp is
short. All sub-swaths and bursts look at the *same* ground, so a wrong focusing or a
wrong stitching is immediately visible: broken coast, doubled or shifted points.

How it is simulated: each scatterer is placed directly in the range-compressed
domain (a small sinc at its true distance, with its phase and the antenna gain of
the moment), then everything is convolved with the chirp to get raw echoes. Same
result as summing chirps one by one, much faster. Needs numba (`uv sync --extra fast`)
to take less than a minute.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import fft as sfft

from .level0.constants import C_LIGHT, DELTA_T_SUPPL, F_REF, FC, sampling_frequency
from .level0.encode import build_packet, encode_fdbaq
from .level0.fdbaq import HAVE_NUMBA, njit
from .level0.packets import parse_headers
from .level0.reader import replica_chirp
from .modes import MODES, Mode, SubSwath
from .stripmap.orbit import Orbit, effective_velocity
from .stripmap.simulate import _pvt_words, circular_orbit, write_fake_product
from .tops.steering import steering_doppler_rate

if HAVE_NUMBA:
    from numba import prange
else:
    prange = range

ANTENNA_LENGTH = 12.3
ECC = {"IW": 8, "EW": 32, "WV": 9}
FIRST_SWATH_NUMBER = {"IW": 10, "EW": 13, "WV": 18}
LAM = C_LIGHT / FC


def _ticks(seconds: float) -> float:
    """The instrument counts everything in ticks of its 37.5 MHz clock."""
    return round(seconds * F_REF) / F_REF


# ----------------------------------------------------------------------------- the ground
def coast_scene(rng, n: int, r_span, t_span):
    """Random scatterers (range, azimuth time, amplitude): bright land with fields, dark sea,
    an oblique wavy coastline and a few islands."""
    x, y = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    coast = 0.45 + 0.22 * np.sin(2 * np.pi * 1.1 * y + 0.6) + 0.05 * np.sin(2 * np.pi * 4.3 * y)
    land = x > coast
    for cx, cy, rad in [(0.16, 0.24, 0.08), (0.26, 0.62, 0.06), (0.10, 0.85, 0.07)]:
        land |= (x - cx) ** 2 + ((y - cy) * 1.2) ** 2 < rad**2
    lake = ((x - 0.80) / 0.11) ** 2 + ((y - 0.47) / 0.07) ** 2 < 1
    fields = rng.uniform(0.35, 1.0, (14, 26))[(x * 14).astype(int), (y * 26).astype(int)]
    amp = np.where(land & ~lake, fields, 0.13) * rng.rayleigh(0.8, n)
    return r_span[0] + x * np.ptp(r_span), t_span[0] + y * np.ptp(t_span), amp


def swell_scene(rng, n: int, r_span, t_span, wavelength_m=600.0, direction_deg=35.0, incidence_deg=30.0,
                v_ground=6800.0):
    """Ocean: brightness modulated by a swell of the given wavelength and direction."""
    r, t = rng.uniform(*r_span, n), rng.uniform(*t_span, n)
    k = 2 * np.pi / wavelength_m
    a = np.radians(direction_deg)
    phase = k * ((r - r_span[0]) / np.sin(np.radians(incidence_deg)) * np.cos(a) + (t - t_span[0]) * v_ground * np.sin(a))
    return r, t, rng.rayleigh(0.8, n) * (1 + 0.85 * np.cos(phase))


# ----------------------------------------------------------------------------- the radar
@njit(cache=True, parallel=True, fastmath=True, nogil=True)
def _add_echoes(out, t_pulses, f_beam, r0, t0, amp, v, r_first, dr, half_beam):
    """For each pulse and each scatterer in the beam: a sinc at its distance of the moment."""
    n_col = out.shape[1] - 16
    for i in prange(t_pulses.size):
        for j in range(r0.size):
            eta = t_pulses[i] - t0[j]
            doppler = -2 * v[j] ** 2 * eta / (LAM * r0[j])
            u = (doppler - f_beam[i]) / half_beam                      # position in the beam, -1..1
            if abs(u) >= 1:
                continue
            dist = np.sqrt(r0[j] ** 2 + (v[j] * eta) ** 2)
            pos = (dist - r_first) / dr
            if pos < 0 or pos >= n_col - 1:
                continue
            gain = 1.0 if abs(u) < 1e-9 else (np.sin(np.pi * u) / (np.pi * u)) ** 2
            val = amp[j] * gain * np.exp(-4j * np.pi * dist / LAM)
            base = int(pos)
            frac = pos - base
            s = np.sin(np.pi * frac) / np.pi
            for k in range(-7, 9):                                     # 16-tap sinc: fractional delay
                d = frac - k
                w = 1.0 if abs(d) < 1e-9 else (s if k % 2 == 0 else -s) / d
                out[i, base + k + 8] += val * w * np.cos(np.pi * d / 18) ** 2


def simulate_burst(scat, t_pulses, r_first, fs, n_valid, rep, v_eff, ks, fdc, seed=0, noise=0.1):
    """Raw echoes of one burst. scat = (range, zero-Doppler time, amplitude) arrays; v_eff:
    function of range; the beam points at the Doppler fdc + ks * (t - mid-burst)."""
    r0, t0, amp = (np.ascontiguousarray(a, float) for a in scat)
    v = v_eff(r0)
    ideal = np.zeros((t_pulses.size, n_valid + 16), np.complex128)
    half_beam = 2 * float(np.median(v)) / ANTENNA_LENGTH             # first null of the antenna [Hz]
    _add_echoes(ideal, t_pulses, fdc + ks * (t_pulses - t_pulses.mean()), r0, t0, amp, v, float(r_first),
                C_LIGHT / (2 * fs), half_beam)
    n = n_valid + rep.size
    nfft = sfft.next_fast_len(n + 16)
    raw = sfft.ifft(sfft.fft(ideal, nfft, axis=1, workers=-1) * sfft.fft(rep, nfft), axis=1, workers=-1)[:, 8:n + 8]
    rng = np.random.default_rng(seed)
    return raw + noise * (rng.standard_normal(raw.shape) + 1j * rng.standard_normal(raw.shape))


def _demo_swaths(mode: Mode, n_valid: int, pulse_s: float) -> list[tuple[SubSwath, dict]]:
    """Headers and near range of each (narrow) sub-swath. In IW and EW each one starts
    just before the end of the previous one, as in reality."""
    out = []
    # Start in the far half of the real swath, where the bursts overlap as they really do.
    near = [s.near_range_km * 1e3 for s in mode.swaths]
    r_next = (np.mean(near) + max(near)) / 2
    for sub in mode.swaths:
        fs = sampling_frequency(sub.rgdec)
        pri = _ticks(1 / sub.prf)
        r = sub.near_range_km * 1e3 if mode.key == "WV" else r_next
        t_first = 2 * r / C_LIGHT - DELTA_T_SUPPL
        rank = int(t_first // pri)
        kw = dict(pri_s=pri, swst_s=_ticks(t_first - rank * pri), rank=rank, txpl_s=_ticks(pulse_s),
                  txprr_hz_per_s=sub.bandwidth_mhz * 1e6 / pulse_s, rgdec=sub.rgdec, ecc=ECC[mode.key],
                  swath=FIRST_SWATH_NUMBER[mode.key] + len(out))
        width = n_valid * C_LIGHT / (2 * sampling_frequency(mode.swaths[0].rgdec))   # same width in metres
        n_ok = n_valid if not out else int(width / (C_LIGHT / (2 * fs)))
        n_rep = int(round(_ticks(pulse_s) * fs))
        n_ok += (n_ok + n_rep) % 2                                                     # even number of samples
        out.append((sub, kw, n_ok))
        r_next = r + 0.88 * width
    return out


def write_demo_product(safe_dir, mode: str = "IW", bursts: int = 2, n_valid: int | None = None,
                       n_scatterers: int | None = None, pols=("vv",), fdc: float = 60.0, seed: int = 0,
                       burst_scale: float = 1.0) -> Path:
    """Write a synthetic .SAFE. `bursts`: bursts per sub-swath (vignettes per beam for WV).
    The bright test points are listed in targets.json: [range m, azimuth time s, amplitude]."""
    mode_key = mode.upper()
    safe_dir = Path(safe_dir)
    if mode_key == "SM":
        return write_fake_product(safe_dir, pols=pols if pols != ("vv",) else ("hh", "hv"))
    m = MODES[mode_key]
    safe_dir.mkdir(parents=True, exist_ok=True)
    n_valid = n_valid or {"IW": 1100, "EW": 600, "WV": 1500}[mode_key]
    pulse = {"IW": 8e-6, "EW": 12e-6, "WV": 8e-6}[mode_key]
    n_scatterers = n_scatterers or {"IW": 70_000 * bursts, "EW": 50_000 * bursts, "WV": 60_000}[mode_key]
    rng = np.random.default_rng(seed)
    swaths = _demo_swaths(m, n_valid, pulse)

    # ---- when does each burst start? the beams take turns
    t0 = 1000.0
    plan, t = [], t0
    if mode_key == "WV":
        for k in range(2 * bursts):                                # leapfrog, 14.7 s from one to the next
            plan.append((k % 2, t0 + k * m.cycle_s / 2))
    else:
        for c in range(bursts):
            t = t0 + c * m.cycle_s
            for k, (sub, kw, _) in enumerate(swaths):
                plan.append((k, t))
                t += round(sub.burst_s * burst_scale / kw["pri_s"]) * kw["pri_s"]
    t_end = plan[-1][1] + 4

    # ---- the orbit, and the effective velocity it gives
    t_orb = np.arange(t0 - 5, t_end + 6, 1.0)
    pos, vel = circular_orbit(t_orb - t0)
    orb = Orbit.from_pvt({"t": t_orb, "pos": pos, "vel": vel})
    near = []                                                       # true distance of the first sample
    for _, kw, _ in swaths:
        near.append(C_LIGHT / 2 * (kw["rank"] * kw["pri_s"] + kw["swst_s"] + DELTA_T_SUPPL))
    far = [r + n * C_LIGHT / (2 * sampling_frequency(kw["rgdec"])) for r, (_, kw, n) in zip(near, swaths)]
    grid = np.linspace(min(near), max(far), 12)
    geo = effective_velocity(orb, (t0 + t_end) / 2, grid, half_aperture_s=1.6 if m.technique == "tops" else 0.4)
    v_eff, v_sat = geo.v_eff_at, geo.v_sat

    # ---- the ground, and a few bright points to check the result
    if mode_key == "WV":
        span_t = [(t, t + swaths[k][0].burst_s * burst_scale) for k, t in plan]
        scenes = [swell_scene(rng, n_scatterers, (near[k], far[k]), s, wavelength_m=600 if k == 0 else 800,
                              incidence_deg=float(np.interp(near[k], geo.slant_range, geo.incidence_deg)),
                              v_ground=float(np.median(geo.v_ground)))
                  for (k, _), s in zip(plan, span_t)]
        targets = [[near[k] + 0.5 * (far[k] - near[k]), 0.5 * (a + b), 15.0] for (k, _), (a, b) in zip(plan, span_t)]
    else:
        # a burst sees ground well before and after its own duration: the beam rotates
        t_mid0, t_mid1 = plan[0][1], plan[-1][1] + swaths[-1][0].burst_s
        span = (t_mid0 - 2.0, t_mid1 + 2.0)
        ground = coast_scene(rng, n_scatterers, (min(near), max(far)), span)
        targets = [[a + fr * (b - a), span[0] + fa * (span[1] - span[0]), 15.0]
                   for a, b in zip(near, far) for fr, fa in ((0.25, 0.36), (0.5, 0.5), (0.68, 0.62))]
    (safe_dir / "targets.json").write_text(json.dumps(targets))
    tg = np.array(targets).T

    # ---- pulse after pulse
    for ip, pol in enumerate(pols):
        level = [1.0, 0.45][ip % 2]
        count, pri_count = 0, 0
        with open(safe_dir / f"s1x-{mode_key.lower()}-raw-s-{pol}-demo.dat", "wb") as f:
            for ib, (k, t_start) in enumerate(plan):
                sub, kw, n_ok = swaths[k]
                kw = dict(kw, polarisation={"hh": 1, "hv": 2, "vh": 5, "vv": 6}[pol])
                n_pulses = int(round(sub.burst_s * burst_scale / kw["pri_s"]))
                h = parse_headers(np.frombuffer(build_packet(b"\0" * 8, 2, **kw), np.uint8), np.array([0]))
                rep = replica_chirp(h, 0)
                t_p = t_start + np.arange(n_pulses) * kw["pri_s"]
                ground_b = scenes[ib] if mode_key == "WV" else ground
                scat = [np.concatenate([a, b]) for a, b in zip(ground_b, tg)]
                ks = steering_doppler_rate(sub.steering_deg_s, v_sat, LAM)
                raw = level * simulate_burst(scat, t_p, float(h["near_range_m"][0]), float(h["fs_hz"][0]), n_ok,
                                             rep, v_eff, ks, fdc, seed=seed + 100 * ip + ib)
                raw *= 25 / np.std(raw)
                for i in range(-4, n_pulses):                      # 4 noise pulses, then the echoes
                    line = raw[max(i, 0)] if i >= 0 else 2 * rng.standard_normal(raw.shape[1]) * (1 + 0j)
                    ud, nq, *_ = encode_fdbaq(line, brc=4)
                    tt = t_start + i * kw["pri_s"]
                    pk = bytearray(build_packet(ud, nq, count=pri_count, time_s=tt,
                                                signal_type=1 if i < 0 else 0, **kw))
                    j = count % 64
                    if j == 0:
                        words = _pvt_words(tt, orb.position(tt)[0], orb.velocity(tt)[0])
                    pk[26] = j + 1
                    pk[27:29] = int(words[j]).to_bytes(2, "big")
                    f.write(bytes(pk))
                    count += 1
                    pri_count += 1
    return safe_dir
