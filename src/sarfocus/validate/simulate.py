"""A synthetic pair: the raw data of a scene, and "ESA's" SLC of the same scene.

The second image does not go through our focusing at all. Each scatterer is drawn directly where
a perfect processor would put it: a small sinc, with ESA's bandwidths and windows. So the right
answer of the comparison is known, and a mistake in our chain cannot hide in both images.

The files have the format of the real ones (packets; annotation XML + 16-bit complex TIFF).
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from ..demo import LAM, coast_scene, simulate_burst
from ..level0.constants import C_LIGHT, DELTA_T_SUPPL, F_REF
from ..level0.encode import build_packet, encode_fdbaq
from ..level0.fdbaq import njit
from ..level0.packets import parse_headers
from ..level0.reader import replica_chirp
from ..stripmap.orbit import Orbit, effective_velocity
from ..stripmap.simulate import _pvt_words, circular_orbit
from .esa import gps_to_utc

RAW_NAME = "S1X_S1_RAW__0SHH_20260101T000000_20260101T000003_000001_000001_DEMO.SAFE"
SLC_NAME = "S1X_S1_SLC__1SHH_20260101T000000_20260101T000003_000001_000001_DEMO.SAFE"


def ideal_kernel(bandwidth: float, coef: float, step: float, half: int, over: int = 64) -> np.ndarray:
    """Impulse response of a band weighted by coef + (1 - coef) cos, for the 2 * half + 1 samples
    around a point, tabulated for `over` + 1 sub-sample positions."""
    f = (np.arange(400) + 0.5) / 400 - 0.5
    w = coef + (1 - coef) * np.cos(2 * np.pi * f)
    d = (np.arange(-half, half + 1)[None] - np.arange(over + 1)[:, None] / over) * step * bandwidth
    return np.tensordot(np.cos(2 * np.pi * d[..., None] * f), w, 1) / w.sum()


@njit(cache=True)
def _draw(out, p, q, amp, phase, kp, kq, fdc_cycles):
    hp, hq, over = kp.shape[1] // 2, kq.shape[1] // 2, kp.shape[0] - 1
    for s in range(p.size):
        a, b = int(np.floor(p[s])), int(np.floor(q[s]))
        u, v = int(round((p[s] - a) * over)), int(round((q[s] - b) * over))
        val = amp[s] * np.exp(1j * phase[s])
        for i in range(max(0, a - hp), min(out.shape[0], a + hp + 1)):
            z = val * kp[u, i - a + hp] * np.exp(2j * np.pi * fdc_cycles * (i - p[s]))
            for j in range(max(0, b - hq), min(out.shape[1], b + hq + 1)):
                out[i, j] += z * kq[v, j - b + hq]


def write_pair(folder, n_az: int = 4096, n_valid: int = 1300, n_scatterers: int = 120_000, fdc: float = 80.0,
               bistatic: bool = True, seed: int = 0) -> tuple[Path, Path]:
    """Write both products in `folder`. bistatic: label ESA's lines as ESA does, half the travel
    time of the echo (~2.8 ms) earlier than the packets."""
    folder = Path(folder)
    raw_dir, slc_dir = folder / RAW_NAME, folder / SLC_NAME
    for d in (raw_dir, slc_dir / "annotation", slc_dir / "measurement"):
        d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    pulse, bw, t0, r_near = 10e-6, 59.4e6, 1_000_000.0, 850e3
    pri = round(F_REF / 1900) / F_REF
    rank = int((2 * r_near / C_LIGHT - DELTA_T_SUPPL) // pri)
    kw = dict(pri_s=pri, swst_s=round((2 * r_near / C_LIGHT - DELTA_T_SUPPL - rank * pri) * F_REF) / F_REF, rank=rank,
              txpl_s=round(pulse * F_REF) / F_REF, txprr_hz_per_s=bw / pulse, rgdec=4, polarisation=1, ecc=1)
    h = parse_headers(np.frombuffer(build_packet(b"\0" * 8, 2, **kw), np.uint8), np.array([0]))
    r_first, fs, rep = float(h["near_range_m"][0]), float(h["fs_hz"][0]), replica_chirp(h, 0)
    n_valid += (n_valid + rep.size) % 2
    dr = C_LIGHT / 2 / fs
    t = t0 + np.arange(n_az) * pri

    t_orb = np.arange(t0 - 60, t[-1] + 60, 1.0)
    pos, vel = circular_orbit(t_orb - t0)
    orb = Orbit.from_pvt({"t": t_orb, "pos": pos, "vel": vel})
    v = effective_velocity(orb, t[n_az // 2], np.linspace(r_first, r_first + n_valid * dr, 5)).v_eff_at
    r, tz, amp = coast_scene(rng, n_scatterers, (r_first, r_first + n_valid * dr), (t[0], t[-1]))
    bright = np.array([[a, b] for a in (0.2, 0.5, 0.8) for b in (0.42, 0.58)])
    r = np.append(r, r_first + bright[:, 0] * n_valid * dr)
    tz, amp = np.append(tz, t0 + bright[:, 1] * n_az * pri), np.append(amp, np.full(len(bright), 40.0))

    # ---- what the satellite records
    raw = simulate_burst((r, tz, amp), t, r_first, fs, n_valid, rep, v, 0.0, fdc, seed=seed)
    raw *= 25 / np.std(raw)
    with open(raw_dir / "s1x-s1-raw-s-hh-demo.dat", "wb") as f:
        for i, line in enumerate(raw):
            ud, nq, *_ = encode_fdbaq(line, brc=4)
            pk = bytearray(build_packet(ud, nq, count=i, time_s=t[i], **kw))
            if i % 64 == 0:
                words = _pvt_words(t[i], orb.position(t[i])[0], orb.velocity(t[i])[0])
            pk[26] = i % 64 + 1
            pk[27:29] = int(words[i % 64]).to_bytes(2, "big")
            f.write(bytes(pk))

    # ---- what a perfect processor delivers, on its own grid
    band_az, coef = 1400.0, 0.75
    first, r_esa = 300.37, r_first + 20.6 * dr
    n, k = n_az - 600, n_valid - 41
    late = (r_esa + k / 2 * dr) / C_LIGHT if bistatic else 0.0          # tau_mid / 2
    img = np.zeros((n, k), np.complex128)
    _draw(img, (tz - t0) / pri - first, (r - r_esa) / dr, amp, -4 * np.pi * r / LAM,
          ideal_kernel(band_az, coef, pri, 24), ideal_kernel(bw, coef, 1 / fs, 24), fdc * pri)
    img *= 16000 / np.abs(img).max()
    stem = "s1x-s1-slc-hh-demo"
    write_tiff(slc_dir / "measurement" / f"{stem}.tiff", img)
    grid = []
    from ..geocode import radar_to_ground
    for a in np.linspace(0, n - 1, 4):
        for b in np.linspace(0, k - 1, 4):
            tt = t0 + (first + a) * pri - late
            lon, lat = radar_to_ground(orb, tt, r_esa + b * dr)
            grid.append((tt, 2 * (r_esa + b * dr) / C_LIGHT, lat, lon))
    write_annotation(slc_dir / "annotation" / f"{stem}.xml", (n, k), t0 + first * pri - late, pri, r_esa, fs, rank, fdc,
                     band_az, bw, coef, orb, np.arange(t0 - 50, t[-1] + 50, 10.0), grid)
    return raw_dir, slc_dir


def write_tiff(path, img: np.ndarray):
    """Uncompressed complex int16 TIFF, one strip per line, as in ESA products."""
    n, k = img.shape
    pix = np.empty((n, 2 * k), "<i2")
    pix[:, 0::2], pix[:, 1::2] = np.round(img.real), np.round(img.imag)
    at = 8 + 2 + 9 * 12 + 4
    tags = [(256, 4, 1, k), (257, 4, 1, n), (258, 3, 1, 32), (259, 3, 1, 1), (273, 4, n, at), (277, 3, 1, 1),
            (278, 3, 1, 1), (279, 4, n, at + 4 * n), (339, 3, 1, 5)]
    with open(path, "wb") as f:
        f.write(struct.pack("<2sHIH", b"II", 42, 8, len(tags)))
        for tag in tags:
            f.write(struct.pack("<HHII", *tag))
        f.write(struct.pack("<I", 0))
        f.write((at + 8 * n + 4 * k * np.arange(n)).astype("<u4").tobytes())
        f.write(np.full(n, 4 * k, "<u4").tobytes())
        f.write(pix.tobytes())


def write_annotation(path, shape, t_first, dt, r_first, fs, rank, fdc, band_az, band_rg, coef, orb, t_orb, grid):
    """The part of ESA's annotation that `esa.read_annotation` reads, with the same names."""
    def xyz(v):
        return "".join(f"<{c}>{x:.9e}</{c}>" for c, x in zip("xyz", v))

    def band(tag, hz):
        return (f"<{tag}><windowType>Hamming</windowType><windowCoefficient>{coef}</windowCoefficient>"
                f"<processingBandwidth>{hz}</processingBandwidth></{tag}>")
    states = "".join(f"<orbit><time>{gps_to_utc(t)}</time><position>{xyz(orb.position(t)[0])}</position>"
                     f"<velocity>{xyz(orb.velocity(t)[0])}</velocity></orbit>" for t in t_orb)
    points = "".join(f"<geolocationGridPoint><azimuthTime>{gps_to_utc(t)}</azimuthTime><slantRangeTime>{tau:.15e}"
                     f"</slantRangeTime><latitude>{la:.12e}</latitude><longitude>{lo:.12e}</longitude><height>0</height>"
                     "</geolocationGridPoint>" for t, tau, la, lo in grid)
    t0 = 2 * r_first / C_LIGHT
    Path(path).write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<product><adsHeader><mode>S1</mode></adsHeader>
<generalAnnotation><productInformation><rangeSamplingRate>{fs:.9e}</rangeSamplingRate></productInformation>
<downlinkInformationList><downlinkInformation><prf>{1 / dt:.12e}</prf><downlinkValues><rank>{rank}</rank></downlinkValues>
</downlinkInformation></downlinkInformationList><orbitList>{states}</orbitList></generalAnnotation>
<imageAnnotation><imageInformation><productFirstLineUtcTime>{gps_to_utc(t_first)}</productFirstLineUtcTime>
<slantRangeTime>{t0:.15e}</slantRangeTime><azimuthTimeInterval>{dt:.15e}</azimuthTimeInterval>
<numberOfSamples>{shape[1]}</numberOfSamples><numberOfLines>{shape[0]}</numberOfLines></imageInformation>
<processingInformation><swathProcParamsList><swathProcParams>{band("rangeProcessing", band_rg)}
{band("azimuthProcessing", band_az)}</swathProcParams></swathProcParamsList>
<bistaticDelayCorrectionApplied>true</bistaticDelayCorrectionApplied></processingInformation></imageAnnotation>
<dopplerCentroid><dcEstimateList><dcEstimate><azimuthTime>{gps_to_utc(t_first)}</azimuthTime><t0>{t0:.15e}</t0>
<dataDcPolynomial>{fdc:.6e} 0 0</dataDcPolynomial></dcEstimate></dcEstimateList></dopplerCentroid>
<geolocationGrid><geolocationGridPointList>{points}</geolocationGridPointList></geolocationGrid></product>""")


# ----------------------------------------------------------------------------- faults, to learn to recognise them
def wrong_velocity(slc, dv: float):
    """The image we would get with an effective velocity `dv` m/s too high: the azimuth matched
    filter exp(j 4 pi R (D - 1) / lambda) is replaced by the one of the other velocity."""
    from ..slc import SLC
    from ..stripmap.rda import doppler_axis, migration_factor
    m, v = slc.meta, float(np.mean(slc.meta["v_eff_m_s"]))
    f = doppler_axis(slc.shape[0], m["prf_hz"], float(np.mean(m["doppler_centroid_hz"])))
    lam = m["wavelength_m"]
    H = np.exp(4j * np.pi / lam * slc.slant_ranges()[None] * (migration_factor(f, lam, v + dv) - migration_factor(f, lam, v)))
    return SLC(np.fft.ifft(np.fft.fft(slc.data, axis=0) * H, axis=0).astype(np.complex64), dict(m))


def lost_echoes(slc, n: int):
    """The image if n echoes are missing in the middle and nobody noticed (simplified: the lines
    near the gap would also be blurred)."""
    from ..slc import SLC
    k = slc.shape[0] // 2
    return SLC(np.concatenate([slc.data[:k], slc.data[k + n:]]), dict(slc.meta))
