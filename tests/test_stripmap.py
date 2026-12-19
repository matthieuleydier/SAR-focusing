"""Focusing chain for real data, tested on simulated squinted point targets
and on a synthetic orbit."""

import numpy as np
import pytest

from sarfocus.level0.constants import C_LIGHT
from sarfocus.stripmap import doppler, orbit, rda
from sarfocus.stripmap import simulate as sim

PRF, FS, LAM, V = 1700.0, 60e6, C_LIGHT / 5.405e9, 7100.0
R_FIRST = 850e3
DR = C_LIGHT / (2 * FS)


@pytest.fixture(scope="module", params=[0.0, 180.0])
def focused(request):
    fdc = request.param
    n_az, n_rg = 3072, 2048
    targets = [(R_FIRST + 500 * DR, 1536 / PRF, 1.0), (R_FIRST + 1100 * DR, 1300 / PRF, 0.6)]
    raw, rep = sim.simulate(targets, n_az, n_rg, PRF, FS, R_FIRST, LAM, V, fdc=fdc,
                            pulse_length=10e-6, bandwidth=40e6, noise=0.02)
    rc = rda.range_compress(raw, rep)
    cols, f = doppler.accc(rc, PRF, 8)
    fit, _ = doppler.fit_doppler(cols, f, rc.shape[1], degree=0)
    g = rda.FocusGeometry(PRF, FS, LAM, R_FIRST, np.full(rc.shape[1], V), fit)
    slc = rda.azimuth_compress(rda.rcmc(rda.azimuth_fft(rc), g), g)
    return fdc, targets, slc, g, fit


def test_doppler_centroid_estimate(focused):
    fdc, _, _, _, fit = focused
    assert np.median(fit) == pytest.approx(fdc, abs=15)


def test_targets_focus_at_zero_doppler_position(focused):
    _, targets, slc, g, _ = focused
    for r0, eta0, _ in targets:
        i, j = round(eta0 * PRF), round((r0 - R_FIRST) / DR)
        w = np.abs(slc[i - 15:i + 16, j - 15:j + 16])
        k = np.unravel_index(np.argmax(w), w.shape)
        assert abs(k[0] - 15) <= 1 and abs(k[1] - 15) <= 1
        assert w.max() > 100 * np.median(np.abs(slc))


def test_azimuth_resolution(focused):
    _, targets, slc, g, _ = focused
    r0, eta0, _ = targets[0]
    i, j = round(eta0 * PRF), round((r0 - R_FIRST) / DR)
    cut = np.abs(np.fft.ifft(np.fft.fft(slc[i - 32:i + 32, j]), 1024)) ** 2   # ~16x upsampled
    cut = np.abs(np.fft.ifft(np.concatenate([np.fft.fft(slc[i - 32:i + 32, j])[:32], np.zeros(960),
                                              np.fft.fft(slc[i - 32:i + 32, j])[32:]]))) ** 2
    width_m = np.sum(cut > cut.max() / 2) / 16 * V / PRF      # -3 dB width
    assert 4 < width_m < 12                                     # La/2 = 6.2 m, widened by the window


def test_effective_velocity_circular_orbit():
    """Circular equatorial orbit over a sphere-like Earth: Vr ~ sqrt(Vs * Vg)."""
    rs, w = orbit.WGS84_A + 700e3, 1.0e-3
    t = np.arange(-10, 11, 1.0)
    pos = np.column_stack([rs * np.cos(w * t), rs * np.sin(w * t), 0 * t])
    vel = np.column_stack([-rs * w * np.sin(w * t), rs * w * np.cos(w * t), 0 * t])
    orb = orbit.Orbit.from_pvt({"t": t, "pos": pos, "vel": vel})
    geo = orbit.effective_velocity(orb, 0.0, [850e3, 900e3])
    p = geo.targets[0]
    assert (p[0]**2 + p[1]**2) / orbit.WGS84_A**2 + p[2]**2 / orbit.WGS84_B**2 == pytest.approx(1)  # on the ellipsoid
    assert (p - pos[10]) @ vel[10] == pytest.approx(0, abs=1e-3 * 850e3 * 7e3)                        # zero Doppler
    assert np.linalg.norm(p - pos[10]) == pytest.approx(850e3, rel=1e-9)
    vs, vg = rs * w, np.linalg.norm(p) * w
    assert geo.v_eff[0] == pytest.approx(np.sqrt(vs * vg), rel=3e-3)
    assert geo.history["R"].min() == pytest.approx(geo.history["R0"], rel=1e-9)


def test_decode_pvt_from_subcom_words():
    pos, vel, tt = np.array([1e6, -2e6, 6.5e6]), np.array([100.5, -7000.25, 1234.0]), 1234567.75
    words = np.frombuffer(pos.astype(">f8").tobytes() + vel.astype(">f4").tobytes(), ">u2").astype(int)
    tw = int(tt * 2**24)
    t_words = [(tw >> s) & 0xFFFF for s in (48, 32, 16, 0)]
    allw = np.concatenate([words, t_words, np.zeros(64 - 22, int)])
    h = {"subcom_index": np.tile(np.arange(1, 65), 2), "subcom_word": np.tile(allw, 2)}
    p = orbit.decode_pvt(h)
    assert p["t"].size == 1 and p["t"][0] == pytest.approx(tt)
    assert np.allclose(p["pos"][0], pos) and np.allclose(p["vel"][0], vel)
