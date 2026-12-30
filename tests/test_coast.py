"""Land mask and positions of the ships: brute force, and ships placed by longitude and latitude."""

import json

import numpy as np
import pytest

from sarfocus.catalog.geoid import geoid_height
from sarfocus.catalog.terrain import Terrain
from sarfocus.features import coast
from sarfocus.features.ships import Ship, score
from sarfocus.features.ships_demo import COAST_FLEET, simulate_coast
from sarfocus.geocode import ground_to_radar
from sarfocus.mapping import RadarGrid, ground_pixel
from sarfocus.mapping_demo import ISCHIA, island_terrain
from sarfocus.pipeline import find_ships


@pytest.fixture(scope="module")
def scene():
    """An invented island (no internet) and eight ships."""
    return simulate_coast(island_terrain(ISCHIA))


@pytest.fixture(scope="module")
def result(scene, tmp_path_factory):
    slc, terrain, truth = scene
    out = tmp_path_factory.mktemp("ships")
    return out, find_ships(slc, out, terrain=terrain, truth=truth)


def test_a_cliff_leans_over_the_sea(scene):
    """A plateau of 300 m: seen by the radar, it starts height / tan(incidence) before its foot."""
    slc, terrain, _ = scene
    x = np.zeros_like(terrain.height)
    n, k = x.shape
    x[n // 3:2 * n // 3, k // 3:2 * k // 3] = 300.0
    radar = RadarGrid.from_slc(slc)
    m = coast.land_mask(slc, Terrain(x, terrain.zoom, terrain.x0, terrain.y0, "plateau"), radar)
    i = m.land.shape[0] // 2
    lean = (np.flatnonzero(m.flat[i])[0] - np.flatnonzero(m.land[i])[0]) * m.step[1] * ground_pixel(slc)[1]
    inc = radar.look(*ISCHIA.centre, 0.0)[0]
    assert lean == pytest.approx(300 / np.tan(inc), abs=60)
    # no hole inside, margin around
    row = np.flatnonzero(m.land[i])
    assert m.land[i, row[0]:row[-1] + 1].all()
    j = row[0]
    assert not m.water[i, j - 2] and m.water[i, j - 6]


def test_every_piece_of_land_is_masked(scene):
    """Points of land drawn at random, sent one by one to the image: none may fall in the water."""
    slc, terrain, _ = scene
    radar, m = RadarGrid.from_slc(slc), coast.land_mask(slc, terrain)
    rng = np.random.default_rng(0)
    w, s, e, n = ISCHIA.bounds
    lon, lat = rng.uniform(w, e, 20000), rng.uniform(s, n, 20000)
    h = terrain.smooth_at(lon, lat)
    lon, lat, h = lon[h > 1], lat[h > 1], h[h > 1]
    t, r, _ = ground_to_radar(radar.orbit, lon, lat, h + geoid_height(lon, lat))
    a, b = (np.rint(v).astype(int) for v in radar.pixel(t, r))
    ok = (a >= 0) & (a < slc.shape[0]) & (b >= 0) & (b < slc.shape[1])
    shape = tuple(v // 2 for v in slc.shape)
    water = m.water_for(shape, (2, 2))
    assert ok.sum() > 3000
    assert not water[np.minimum(a[ok] // 2, shape[0] - 1), np.minimum(b[ok] // 2, shape[1] - 1)].any()
    assert 0.3 < water.mean() < 0.95


def test_line_and_column_to_the_map(scene):
    slc, _, truth = scene
    radar = RadarGrid.from_slc(slc)
    for s in truth:
        lon, lat = coast.locate(radar, s["row"], s["col"])
        assert np.hypot((lon - s["lon"]) * 84400, (lat - s["lat"]) * 111200) < 0.5


def test_ships_around_an_island(scene, result):
    slc, _, truth = scene
    _, found = result
    r = score(found["ships"], truth, slc)
    must = {k for k, s in enumerate(truth) if s["length_m"] >= 40}
    assert must <= set(r["found"]) and len(r["false"]) <= 3
    for k in must:
        lon, lat = found["positions"][r["found"][k]]
        assert np.hypot((lon - truth[k]["lon"]) * 84400, (lat - truth[k]["lat"]) * 111200) < 5 + 0.3 * truth[k]["length_m"]


def test_files(result):
    out, found = result
    data = json.loads((out / "ships" / "ships.geojson").read_text())
    assert len(data["features"]) == len(found["ships"])
    first = data["features"][0]
    assert first["geometry"]["coordinates"] == pytest.approx(found["positions"][0], abs=1e-5)
    page = (out / "ships" / "index.html").read_text()
    assert "__DATA__" not in page and "ships.geojson" not in page
    assert {p.name for p in (out / "figures").glob("*.png")} == {"ships_4_tail.png", "ships_7_land.png", "ships_8_map.png", "ships_9_chips.png"}


def test_what_can_not_be_a_ship():
    ships = [Ship(0, 0, length, 20, 20, 50) for length in (300, 2000)]
    assert [len(v) for v in coast.split_too_large(ships)] == [1, 1]


def test_the_brightest_ships_are_not_thrown_away():
    """Seen on the first real image (Strait of Hormuz): the side lobes of a very bright ship made it 'longer than 600 m'."""
    from scipy.fft import fft2, ifft2
    from sarfocus.features.ships import detect_ships
    from sarfocus.features.ships_demo import add_ship, radar_response
    from sarfocus.slc import SLC
    rng, shape, cell = np.random.default_rng(1), (1500, 2400), (13.9, 2.33 / np.sin(np.radians(38)))
    img = ((rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / 2**0.5).astype(np.complex64)
    truth = [(300, 700, 120), (750, 1700, 250), (1200, 700, 330)]
    for row, col, length in truth:
        add_ship(img, row, col, length, length / 6, 10, 10**6, cell, rng)          # 60 dB, spread over the ship
    img = ifft2(fft2(img) * radar_response(shape)).astype(np.complex64)
    d = detect_ships(SLC(img, {"mode": "IW", "range_pixel_m": 2.33, "azimuth_pixel_m": 13.9, "incidence_deg": [38, 38]}))
    ok, _ = coast.split_too_large(d.ships)
    for row, col, length in truth:
        s = min(ok, key=lambda s: np.hypot((s.row - row) * cell[0], (s.col - col) * cell[1]))
        assert np.hypot((s.row - row) * cell[0], (s.col - col) * cell[1]) < length / 2
        assert s.contrast_db > 40 and s.length_m == pytest.approx(length, abs=60)


def test_what_is_too_long_is_still_shown(scene, tmp_path, monkeypatch):
    slc, terrain, _ = scene
    monkeypatch.setattr(coast, "MAX_SHIP_M", 100.0)
    found = find_ships(slc, tmp_path, terrain=terrain, plots=False)
    data = json.loads((tmp_path / "ships" / "ships.json").read_text())
    assert found["too_large"] and len(data["too_large"]["features"]) == len(found["too_large"])
    assert len(data["ships"]["features"]) == len(found["ships"])


def test_refusals(scene, tmp_path):
    slc, terrain, _ = scene
    with pytest.raises(ValueError, match="terrain"):
        coast.land_mask(slc, Terrain.constant(0))
    from sarfocus.slc import SLC
    with pytest.raises(ValueError, match="WV"):
        find_ships(SLC(slc.data, {**slc.meta, "mode": "WV"}), tmp_path, terrain=terrain)
    with pytest.raises(ValueError, match="no sea"):
        find_ships(slc, tmp_path, terrain=terrain, margin_m=1e5, plots=False)


def test_the_command_on_a_focused_product(scene, tmp_path, monkeypatch):
    """`sarfocus ships` finds the image of the product, as `sarfocus map` does."""
    from sarfocus import mapping
    from sarfocus.cli import main
    slc, terrain, _ = scene
    monkeypatch.setenv("SARFOCUS_HOME", str(tmp_path))
    monkeypatch.setattr(mapping, "map_bounds", lambda radar, t=None: ISCHIA.bounds)
    monkeypatch.setattr(mapping, "terrain_for_map", lambda bounds, height=None: terrain)
    name = "S1C_S1_RAW__0SDH_TEST"
    (tmp_path / "data" / f"{name}.SAFE").mkdir(parents=True)
    assert main(["ships", "--no-plots"]) == 1                                  # not focused yet
    slc.save(tmp_path / "outputs" / name / "slc_hh.npz")
    assert main(["ships", "--no-plots", "--margin", "50"]) == 0
    got = json.loads((tmp_path / "outputs" / name / "ships" / "ships.geojson").read_text())
    assert len(got["features"]) >= len([s for s in COAST_FLEET if s[2] >= 40])
    assert main(["ships", "--pol", "vv"]) == 1


# ----------------------------------------------------------------------------- IW
def test_ships_in_iw_from_the_raw_data(tmp_path):
    """Five ships in raw echoes, three (short) bursts -> TOPS focusing -> detection -> longitude and latitude. The sea is the noise
    of the receiver. One ship is on the seam of two bursts."""
    pytest.importorskip("numba", reason="needs numba: uv sync --extra fast")
    from raw_echoes import write_raw
    from sarfocus.features.ships import detect_ships
    from sarfocus.geocode import radar_to_ground
    from sarfocus.level0.constants import C_LIGHT
    from sarfocus.mapping_demo import pass_over
    from sarfocus.pipeline import focus_product
    from sarfocus.stripmap.orbit import Orbit
    pvt, t0, r0 = pass_over(13.9, 40.7)
    orb, sea = Orbit.from_pvt(pvt), float(geoid_height(13.9, 40.7))
    where = [(-1.3, 300, 0.004), (-0.62, 900, 0.003), (0.1, 500, 0.008), (0.6, 1100, 0.002), (1.2, 700, 0.003)]
    lon, lat = np.array([radar_to_ground(orb, t0 + a, r0 + b, sea) for a, b, _ in where]).T

    def scat(orbit, tx):
        t, r, _ = ground_to_radar(orbit, lon, lat, sea)
        return r, t + tx - r / C_LIGHT, np.array([w[2] for w in where]) + 0j
    safe = write_raw(tmp_path / "S1X_SHIPS.SAFE", pvt, scat, [t0 + 1.25 * j - 0.225 for j in (-1, 0, 1)], 770, 1000, r0, 60.0, 1, swath="IW1")
    slc = focus_product(safe, bursts=None, plots=False)["hh_iw1"]
    d = detect_ships(slc)
    assert d.looks == (1, 3) or d.looks == (1, 4)
    # the running Doppler must not disturb the law of the speckle
    assert np.nanmean(d.ratio > d.law.threshold(1e-3)) == pytest.approx(1e-3, rel=0.6)
    radar = RadarGrid.from_slc(slc)
    got = [coast.locate(radar, s.row, s.col) for s in d.ships]
    assert len(got) <= 7
    for a, b in zip(lon, lat):
        assert min(np.hypot((x - a) * 84400, (y - b) * 111200) for x, y in got) < 12


def test_ghosts_are_where_the_pulse_rate_says():
    """IW1: 1717 pulses per second, Doppler rate 2 V^2 / (lambda R)."""
    meta = {"mode": "IW", "v_eff_m_s": [7110, 7110], "r_first_m": 838e3, "range_pixel_m": 2.33, "wavelength_m": 0.05547, "prf_hz": 486.5,
            "pulse_prf_hz": 1717.1, "incidence_deg": [34, 34], "azimuth_pixel_m": 13.9}
    lines = 1717.1 / (2 * 7110**2 / (0.05547 * 838e3)) * 486.5
    ship = lambda row, col, db: Ship(row, col, 50, 20, db, 9)                                         # noqa: E731
    ships = [ship(2000, 100, 45), ship(2000 + lines, 110, 18), ship(2000 - lines, 95, 20), ship(2000 + lines, 105, 40),
             ship(2000 + lines / 2, 100, 18), ship(2000 + lines, 900, 18)]
    assert coast.find_ghosts(ships, meta) == [None, 0, 0, None, None, None]


def test_two_sub_swaths_count_a_ship_once(scene, tmp_path):
    """The same image cut in two pieces that overlap: same ships as in one piece, and none twice."""
    from sarfocus.slc import SLC
    slc, terrain, truth = scene
    k = slc.shape[1]
    parts = {}
    for name, cols in (("iw1", (0, int(0.62 * k))), ("iw2", (int(0.4 * k), k))):
        p = slc.crop(cols=cols)
        parts[f"hh_{name}"] = p.save(tmp_path / f"slc_hh_{name}.npz")
    whole = find_ships(slc, tmp_path / "a", terrain=terrain, plots=False)
    both = find_ships(parts, tmp_path / "b", terrain=terrain)
    assert set(both["sources"]) == {"hh_iw1", "hh_iw2"}
    a, b = (np.array(sorted(r["positions"])) for r in (whole, both))
    big = [s for s in truth if s["length_m"] >= 40]
    assert abs(len(a) - len(b)) <= 2 and len(b) >= len(big)
    for i in range(len(b)):
        assert (np.hypot(*(b - b[i]).T) > 5e-4).sum() == len(b) - 1
    assert (tmp_path / "b" / "figures" / "ships_7_land_hh_iw2.png").exists()
    with pytest.raises(ValueError, match="one polarisation"):
        find_ships({"hh_iw1": slc, "hv_iw1": SLC(slc.data, {**slc.meta, "polarisation": "hv"})}, tmp_path, terrain=terrain)


def test_which_images_are_searched(tmp_path):
    from sarfocus.pipeline import images_for_ships
    with pytest.raises(FileNotFoundError):
        images_for_ships(tmp_path)
    for k in ("vv_iw1", "vh_iw1", "vh_iw2"):
        (tmp_path / f"slc_{k}.npz").touch()
    assert list(images_for_ships(tmp_path)) == ["vh_iw1", "vh_iw2"]
    assert list(images_for_ships(tmp_path, "vv")) == ["vv_iw1"] and list(images_for_ships(tmp_path, "VH_IW2")) == ["vh_iw2"]
    with pytest.raises(FileNotFoundError, match="HH"):
        images_for_ships(tmp_path, "hh")
