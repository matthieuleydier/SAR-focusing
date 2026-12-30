"""Finding ships: the false alarm rate must be the one asked for, and the ships must be where we put them."""

import json

import numpy as np
import pytest
from scipy.special import gammaincc, kv, gamma

from sarfocus.features import ships as sh
from sarfocus.features.ships_demo import AZ_M, FLEET, simulate_sea
from sarfocus.slc import SLC


@pytest.fixture(scope="module")
def scene():
    slc, truth = simulate_sea()
    return slc, truth, sh.detect_ships(slc)


def test_the_law_of_equal_looks_is_the_textbook_one():
    """Speckle: Gamma law. With waves, one look: the closed form of the K distribution, with a Bessel function."""
    t = np.array([0.5, 1, 3, 6, 10])
    assert sh.SeaLaw([0.25] * 4).tail(t) == pytest.approx(gammaincc(4, 4 * t), rel=1e-3)
    nu, x = 3.0, 2 * np.sqrt(3.0 * t)
    assert sh.SeaLaw([1.0], nu).tail(t) == pytest.approx(2 / gamma(nu) * (x / 2) ** nu * kv(nu, x), rel=1e-3)


def test_unequal_looks_against_a_draw():
    w = np.array([0.55, 0.19, 0.19, 0.07])
    r = np.random.default_rng(0).exponential(1, (2_000_000, 4)) @ w
    law = sh.SeaLaw(w)
    for p in (1e-1, 1e-2, 1e-3):
        assert (r > law.threshold(p)).mean() == pytest.approx(p, rel=0.08)
    assert law.enl == pytest.approx(1 / r.var(), rel=0.02)


def test_the_weights_of_the_looks():
    """Independent samples: equal weights. Every sample repeated twice: only half of them count."""
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((1024, 1024)) + 1j * rng.standard_normal((1024, 1024))).astype(np.complex64)
    assert sh.look_weights(x, (2, 2)) == pytest.approx([0.25] * 4, abs=0.01)
    assert sh.look_weights(np.repeat(x[:512], 2, axis=0) * 1.0, (1, 2)) == pytest.approx([0.5, 0.5], abs=0.01)
    # a Doppler centroid turns the phase from line to line: not another correlation
    y = x + np.roll(x, 1, axis=0)
    turned = y * np.exp(2j * np.pi * 0.3 * np.arange(1024))[:, None]
    assert sh.look_weights(turned, (2, 1)) == pytest.approx(sh.look_weights(y, (2, 1)), abs=0.02)


def test_ring_mean_against_brute_force():
    rng = np.random.default_rng(1)
    x, sea = rng.exponential(1, (40, 50)).astype(np.float32), rng.uniform(size=(40, 50)) > 0.2
    got = sh.ring_mean(x, sea, (2, 3), (6, 8))
    for i, j in ((20, 25), (0, 0), (39, 10)):
        values = [x[a, b] for a in range(max(0, i - 6), min(40, i + 7)) for b in range(max(0, j - 8), min(50, j + 9))
                  if sea[a, b] and not (abs(a - i) <= 2 and abs(b - j) <= 3)]
        assert got[i, j] == pytest.approx(np.mean(values), rel=1e-5)


@pytest.mark.parametrize("nu", [np.inf, 8.0])
def test_the_false_alarm_rate_is_the_one_asked(nu):
    """An empty sea, half calm half windy. With waves, the threshold of speckle alone would be wrong by a factor > 5."""
    slc, _ = simulate_sea([], nu=nu, seed=5)
    d = sh.detect_ships(slc)
    k = d.ratio.shape[1]
    for part in (np.s_[:, :k // 3], np.s_[:, -k // 3:]):
        # one nu for the whole image: waves show a little more in the wind, less in the calm where the noise covers them
        for pfa, factor in ((1e-2, 1.15), (1e-3, 1.5), (1e-4, 2.5)):
            assert pfa / factor < np.nanmean(d.ratio[part] > d.law.threshold(pfa)) < pfa * factor
    if np.isfinite(nu):
        speckle = sh.SeaLaw(d.law.weights)
        assert np.nanmean(d.ratio > speckle.threshold(1e-4)) > 5e-4
    assert len(d.ships) <= 8


def test_the_ships_are_found_where_they_are(scene):
    slc, truth, d = scene
    r = sh.score(d.ships, truth, slc)
    must = {k for k, s in enumerate(truth) if s["length_m"] >= (25 if s["sea_db"] < -17 else 90)}
    assert must <= set(r["found"])
    assert len(r["false"]) <= 6
    for k in must:
        s, f = truth[k], d.ships[r["found"][k]]
        assert np.hypot((f.row - s["row"]) * AZ_M, (f.col - s["col"]) * 4.0) < 5 + 0.3 * s["length_m"]
        if s["length_m"] >= 200:
            assert f.length_m == pytest.approx(s["length_m"], rel=0.25)


def test_a_big_ship_does_not_hide_its_neighbour(scene):
    """The second pass: the sea around the small boat is measured without the big ship."""
    slc, truth, d = scene
    i, j = int(truth[-1]["row"] / 2), int(truth[-1]["col"] / 2)
    alone = np.nanmedian(d.sea[:, j - 60:j + 60])
    assert d.first_sea[i, j] > 1.7 * alone
    assert d.sea[i, j] == pytest.approx(alone, rel=0.4)


def test_the_unit_does_not_matter(scene):
    """No calibration needed: another gain gives the same ships."""
    slc, _, d = scene
    e = sh.detect_ships(SLC(slc.data * 37, slc.meta))
    assert len(e.ships) == len(d.ships)
    assert np.array([(s.row, s.col) for s in e.ships]) == pytest.approx(np.array([(s.row, s.col) for s in d.ships]), abs=0.1)


def test_masked_land_gives_no_ship(scene):
    slc, truth, d = scene
    data = slc.data.copy()
    data[:800] *= 30                                                           # land, 30 dB brighter
    water = np.ones(d.intensity.shape, bool)
    water[:400] = False
    e = sh.detect_ships(SLC(data, slc.meta), water=water)
    assert all(s.row >= 800 for s in e.ships)
    below = {k for k, s in enumerate(truth) if s["row"] > 1100 and s["length_m"] >= 90}
    assert below <= set(sh.score(e.ships, truth, slc)["found"])
    with pytest.raises(ValueError, match="mask"):
        sh.detect_ships(slc, water=water[:10])


def test_the_demo_command(tmp_path, monkeypatch):
    from sarfocus.cli import main
    monkeypatch.setenv("SARFOCUS_HOME", str(tmp_path))
    main(["ships", "--demo"])
    out = tmp_path / "outputs" / "S1X_DEMO_SHIPS"
    assert len(list((out / "figures").glob("ships_*.png"))) == 6
    got = json.loads((out / "ships.json").read_text())
    assert len(got["simulated_ships"]) == len(FLEET) and got["ships"]
    assert main(["ships"]) == 1                                                # a real image: not before land is masked
