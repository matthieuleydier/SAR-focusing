"""Phase against altitude: the change of refractive index must come back from the simulated air."""

import json

import numpy as np
import pytest

from sarfocus.features import atmosphere as at
from sarfocus.features import interferogram as ig
from sarfocus.features.pair_demo import INCIDENCE, LAM, VAPOUR_M, simulate_pair
from sarfocus.features.baseline import pair_baseline
from test_interferogram import PLACE, hill, two_grids

K = 4 * np.pi / LAM


def ifg_of(phase, height, ramp_right=0.0, coherence=0.9, noise=0.3, bn=13.0, seed=0):
    """An interferogram made by hand. ramp_right: turns already removed by step 6."""
    rng = np.random.default_rng(seed)
    z = np.exp(1j * (phase + noise * rng.standard_normal(height.shape))).astype(np.complex64)
    n, k = height.shape
    meta = {"baseline": {"bn": bn, "incidence_deg": 35.0, "range_m": 850e3}, "wavelength_m": LAM, "sea_level_m": 50.0,
            "range_span_m": 7000.0, "cell_m": [15.0, 15.0], "ramp_turns": [0.0, ramp_right]}
    full = np.full((n, k), coherence, np.float32)
    zero = np.zeros((n, k), np.float32)
    return ig.Interferogram(z, zero, zero, zero, height + 50, full, full, full, z, (1, 1), meta)


def valleys(shape=(400, 500), top=2500.0):
    y, x = np.mgrid[:shape[0], :shape[1]] / 100
    return 1000 + (top - 1000) * (0.5 + 0.5 * np.sin(2.1 * x + 0.7 * y) * np.cos(1.7 * y))


def layers(dn0, h):
    """Phase of an air that changed by dn0 exp(-h / H)."""
    return K * 1e-6 * dn0 * VAPOUR_M * np.exp(-h / VAPOUR_M) / np.cos(np.radians(35))


def test_the_sign_and_the_size():
    """Summed by brute force: the air above each altitude, slice by slice."""
    z = np.arange(0, 30000, 1.0)
    dn = np.where(z < 5000, 10.0, 0.0)
    path = lambda h: 1e-6 * dn[z >= h].sum() / np.cos(np.radians(35))      # noqa: E731
    assert K * (path(2000) - path(1000)) == pytest.approx(1000 * at.phase_per_metre(10, LAM, 35), rel=1e-6)
    assert 1000 * at.phase_per_metre(10, LAM, 35) == pytest.approx(-2.77, abs=0.02)


@pytest.mark.parametrize("dn", [-40.0, 12.0, 60.0])
def test_several_turns_from_valley_to_summit(dn):
    """The phase wraps up to 2.7 times over the relief, and the image is tilted by one more turn."""
    h = valleys()
    tilt = 2 * np.pi * 0.9 * at._axes(h.shape)[0][:, None]
    t = at.fit_height_trend(ifg_of(at.phase_per_metre(dn, LAM, 35) * h + tilt + 1.0, h))
    assert t.dn == pytest.approx(dn, abs=0.2) and t.clear and t.tilt[0] == pytest.approx(2 * np.pi * 0.9, abs=0.05)
    assert np.abs(t.layer_dn - dn).max() < 1.5


def test_profile_of_an_air_in_layers():
    h = valleys()
    t = at.fit_height_trend(ifg_of(layers(30.0, h), h))
    middle = (t.edges[1:] + t.edges[:-1]) / 2
    truth = 30 * np.exp(-middle / VAPOUR_M)
    assert np.abs(t.layer_dn - truth).max() < 1.5 and truth[0] - truth[-1] > 6
    corrected = at.without_trend(ifg_of(layers(30.0, h), h), t)
    assert np.std(np.angle(corrected)) < 0.45


def test_an_error_of_the_baseline_is_not_air():
    """3 m of error on Bn, exact geometry: a tilt, and a phase proportional to height."""
    h = valleys()
    per_h, per_r = at.look_angle_slopes(850e3, 35.0)
    r = np.linspace(-3500, 3500, h.shape[1])[None]
    t = at.fit_height_trend(ifg_of(-K * 3.0 * (per_h * h + per_r * r) + at.phase_per_metre(8.0, LAM, 35) * h, h))
    assert t.orbit_removed and t.orbit_bn == pytest.approx(3.0, abs=0.05)
    assert t.dn == pytest.approx(8.0, abs=0.3) and 4 < t.orbit_dn < 6.5
    # the same when the tilt was removed before, by leftover_ramp
    turns = -K * 3.0 * per_r * 7000 / (2 * np.pi)
    t = at.fit_height_trend(ifg_of(-K * 3.0 * per_h * h + at.phase_per_metre(8.0, LAM, 35) * h, h, ramp_right=turns))
    assert t.dn == pytest.approx(8.0, abs=0.3)


def test_geometry_of_the_baseline_error():
    """Against the exact distances of two simulated orbits."""
    ref, sec = two_grids(100, 0)
    b = pair_baseline(ref, sec, 0.0, LAM)
    geo = ig.PairGeometry(ref, sec, 0, 1000)
    per_h, per_r = at.look_angle_slopes(b.range_m, b.incidence_deg)
    mid = ref.shape[0] / 2
    dr = lambda col, h: geo("dr", mid, col, h)[0, 0]                      # noqa: E731
    assert (dr(1100, 1000) - dr(1100, 0)) / 1000 == pytest.approx(-100 * per_h, rel=0.03)
    # along the range: the difference of two baselines, because a parallel one tilts the image a little too
    assert (dr(2199, 0) - dr(0, 0)) / (2199 * ref.dr) == pytest.approx(-100 * per_r, rel=0.03)


def test_nothing_to_find_is_said():
    h = valleys()
    rng = np.random.default_rng(1)
    assert at.fit_height_trend(ifg_of(0 * h, 1000 + 0.05 * h)) is None                     # flat country
    assert at.fit_height_trend(ifg_of(0 * h, h, coherence=0.1)) is None                    # water, forest
    # smooth turbulence only: the uncertainty must cover what is found, most of the time
    from scipy.ndimage import gaussian_filter
    pulls = []
    for k in range(12):
        noise = gaussian_filter(rng.standard_normal(h.shape), 40)
        t = at.fit_height_trend(ifg_of(0.8 * noise / noise.std(), h, seed=k))
        pulls.append(t.dn / t.dn_error)
    assert np.sum(np.abs(pulls) < 3) >= 11


def test_from_simulated_images(capsys):
    """The air is put in the echoes of the second pass, reflector by reflector. Everything else is the usual chain."""
    terrain = hill(PLACE, top=1200)
    ref, sec, terrain, ground = simulate_pair(bn=13, days=6, uplift=0.0, terrain=terrain, aoi=PLACE, dn=40.0)
    f = ig.make_interferogram(ref, sec, terrain)
    t = at.fit_height_trend(f)
    middle = (t.edges[1:] + t.edges[:-1]) / 2
    error = t.layer_dn - 40 * np.exp(-middle / VAPOUR_M)
    assert t.clear and np.nanmax(np.abs(error)) < 5 and abs(np.nanmean(error)) < 2
    assert t.agreement.max() > 0.5 and f.meta["demo_air"]["dn_sea_level"] == 40 and INCIDENCE == 35
    d = json.loads(json.dumps(t.to_dict(), allow_nan=False))
    assert d["clear"] is True and len(d["layer_dn"]) == len(d["edges"]) - 1


def test_a_summit_that_rises_is_not_weather():
    """No air at all, but one bump of movement on one summit: a slope is found, and must not be trusted."""
    h = valleys()
    y, x = np.mgrid[:h.shape[0], :h.shape[1]]
    i, j = np.unravel_index(np.argmax(h), h.shape)
    bump = 6.0 * np.exp(-((y - i) ** 2 + (x - j) ** 2) / (2 * 35.0**2))
    t = at.fit_height_trend(ifg_of(-bump, h))
    assert not t.clear and t.vote < at.MIN_VOTE


def test_a_steep_wrong_line_cannot_look_good():
    """The trap of the first version: pure noise, unwrapped along any steep line, looks explained by it. Here there is nothing to win."""
    h = valleys()
    rng = np.random.default_rng(4)
    t = at.fit_height_trend(ifg_of(rng.uniform(-np.pi, np.pi, h.shape), h))
    assert not t.clear and np.ptp(t.agreement) < 0.1


def test_turbulence_over_several_turns():
    """Like the first real pair: the turbulence alone turns more than the trend. The first version, with one line through the whole
    image, was wrong by up to 20 units here."""
    h = valleys()
    for k in range(3):
        rough = 3.0 * at.turbulence(h.shape, np.random.default_rng(k))[0]
        t = at.fit_height_trend(ifg_of(at.phase_per_metre(16.0, LAM, 35) * h + rough, h, seed=k))
        assert (t.slope / at.phase_per_metre(1.0, LAM, 35)) == pytest.approx(16.0, abs=6.0)


def test_the_uncertainty_is_honest():
    """The same air under twelve different turbulences, and an error of 4 m on Bn: is the true dN where we say it is?"""
    h = valleys()
    per_h, per_r = at.look_angle_slopes(850e3, 35.0)
    r = np.linspace(-3500, 3500, h.shape[1])[None]
    pulls = []
    for k in range(6):
        for rough in at.turbulence(h.shape, np.random.default_rng(100 + k)):
            t = at.fit_height_trend(ifg_of(-K * 4.0 * (per_h * h + per_r * r) + at.phase_per_metre(16.0, LAM, 35) * h + rough, h, seed=k), say=lambda _: None)
            pulls.append((t.dn - 16) / t.dn_error)
    assert np.abs(pulls).max() < 3.5 and 0.4 < np.sqrt(np.mean(np.square(pulls))) < 1.6
