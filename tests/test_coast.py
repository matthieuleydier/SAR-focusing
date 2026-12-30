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


def test_refusals(scene, tmp_path):
    slc, terrain, _ = scene
    with pytest.raises(ValueError, match="terrain"):
        coast.land_mask(slc, Terrain.constant(0))
    from sarfocus.slc import SLC
    with pytest.raises(ValueError, match="Stripmap"):
        find_ships(SLC(slc.data, {**slc.meta, "mode": "IW"}), tmp_path, terrain=terrain)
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
