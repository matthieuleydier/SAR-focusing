"""Putting the image on the map: timing, terrain, table, files."""

import json

import numpy as np
import pytest

from sarfocus import cli, mapping, mapping_export
from sarfocus.catalog.geoid import geoid_height
from sarfocus.catalog.terrain import Terrain, _mercator
from sarfocus.geocode import geodetic_to_ecef, radar_to_ground
from sarfocus.level0.constants import C_LIGHT
from sarfocus.mapping_demo import DR, ISCHIA, PRF, TX_DELAY, island_terrain, pass_over, simulate_place
from sarfocus.slc import SLC
from sarfocus.stripmap.orbit import Orbit


@pytest.fixture(scope="module")
def island():
    """A simulated image of an invented island (no internet), on the map."""
    slc, terrain, aoi = simulate_place(terrain=island_terrain(ISCHIA), spacing_m=4.0)
    return slc, terrain, mapping.geocode_slc(slc, terrain)


def test_geoid():
    # test values given with the EGM96 model by the NGA
    for lat, lon, n in [(38.628155, 269.779155, -31.628), (-14.621217, 305.021114, -2.969), (46.874319, 102.448729, -43.575)]:
        assert geoid_height(lon, lat) == pytest.approx(n, abs=0.4)
    assert geoid_height(-90.220845, 38.628155) == pytest.approx(geoid_height(269.779155, 38.628155))
    assert geoid_height([2.35, 179.9, -179.9], [48.85, 0, 0]).shape == (3,)


def test_terrain_interpolation_is_centred():
    x, _ = np.meshgrid(np.arange(20.0), np.arange(20.0))
    t = Terrain(x, 12, 1000, 1000)
    lon = (1000 + 7.5) / (256 * 2**12) * 360 - 180            # centre of column 7
    assert _mercator(lon, 80.0, 12)[0] == pytest.approx(1007.5)
    lat = float(np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * 1010 / (256 * 2**12))))))
    assert t.smooth_at(lon, lat) == pytest.approx(7) and t.smooth_at(lon + 180 / (256 * 2**12), lat) == pytest.approx(7.5)


def test_line_and_column_from_the_physics():
    """No formula of the package here: a pulse leaves, reaches the point, comes back. Which packet has the
    shortest trip, and how long is it?"""
    pvt, t0, r = pass_over(13.9, 40.7)
    orb = Orbit.from_pvt(pvt)
    lon, lat = radar_to_ground(orb, t0 + 0.2, r + 5000, 300.0)
    p = geodetic_to_ecef(lon, lat, 300.0)[0]
    packet = t0 + 0.2 + np.arange(-300, 300) / PRF
    sent = packet - TX_DELAY
    trip = np.full(sent.size, 2 * r / C_LIGHT)
    for _ in range(5):
        trip = (np.linalg.norm(orb.position(sent) - p, axis=1) + np.linalg.norm(orb.position(sent + trip) - p, axis=1)) / C_LIGHT
    k = np.polyfit(np.arange(-300, 300), (trip - trip.min()) * 1e9, 2)
    line, distance = -k[1] / (2 * k[0]) + 300, trip.min() * C_LIGHT / 2
    radar = mapping.RadarGrid(orb, packet[0], PRF, r, DR, (600, 5000), TX_DELAY)
    from sarfocus.geocode import ground_to_radar
    t, d, _ = ground_to_radar(orb, lon, lat, 300.0)
    row, col = radar.pixel(t, d)
    assert row[0] == pytest.approx(line, abs=0.05) and col[0] == pytest.approx((distance - r) / DR, abs=0.05)
    # without the correction, ~4 lines (17 m) wrong
    assert abs((t[0] - packet[0]) * PRF - line) > 3
    back = radar.time_range(row, col)
    assert back[0][0] == pytest.approx(t[0], abs=1e-9) and back[1][0] == pytest.approx(d[0], abs=1e-3)


def test_the_map_grid_is_the_one_of_web_maps():
    g = mapping.MapGrid.around((13.8, 40.6, 14.0, 40.8), 12)
    w, s, e, n = g.bounds
    assert w <= 13.8 and e >= 14.0 and s <= 40.6 and n >= 40.8
    i, j = g.pixel(*g.lonlat(100, 200))
    assert i == pytest.approx(100) and j == pytest.approx(200)
    assert g.ground_step(0) == pytest.approx(156543.034 / 2**12, rel=1e-6)
    # another date, slightly shifted: the same pixels where they overlap
    h = mapping.MapGrid.around((13.9, 40.65, 14.1, 40.85), 12)
    a, b = g.lonlat(0, 256 * (h.tx - g.tx))[0], h.lonlat(0, 0)[0]
    assert a == pytest.approx(b, abs=1e-12)


def test_the_coast_falls_in_place(island):
    slc, terrain, g = island
    land, sea = g.inside & (g.height > 15), g.inside & (g.height < 0.1)
    assert np.nanmean(g.power[land]) > 8 * np.nanmean(g.power[sea])
    c = mapping.check_with_relief(g)
    assert c.reliable and abs(c.east) < 15 and abs(c.north) < 15
    # a wrong timing is seen: 20 lines = 80 m along the flight (towards the north here)
    late = mapping.geocode_slc(SLC(slc.data, dict(slc.meta, azimuth_time_s=slc.meta["azimuth_time_s"] + 20 / PRF)), terrain, grid=g.grid)
    d = mapping.check_with_relief(late)
    assert 50 < d.north - c.north < 110 and abs(d.east - c.east) < 30


def test_a_plain_cannot_be_checked(island):
    slc, _, g = island
    plain = mapping.geocode_slc(slc, Terrain.constant(20), grid=g.grid)
    assert mapping.check_with_relief(plain) is None


def test_the_table_projects_anything(island):
    slc, _, g = island
    row, col = np.meshgrid(np.arange(slc.shape[0], dtype=np.float32), np.arange(slc.shape[1], dtype=np.float32), indexing="ij")
    ok = np.isfinite(g.row) & (g.row > 3) & (g.row < slc.shape[0] - 4) & (g.col > 3) & (g.col < slc.shape[1] - 4)
    x = g.project(row + 1j * col)
    assert np.abs(x.real - g.row)[ok].max() < 0.02 and np.abs(x.imag - g.col)[ok].max() < 0.02
    assert np.isnan(x[~g.inside]).all()
    # a smooth phase (an interferogram) survives
    p = np.angle(g.project(np.exp(1j * row / 50)) * np.exp(-1j * np.nan_to_num(g.row) / 50))
    assert np.abs(p[ok]).max() < 0.05
    with pytest.raises(ValueError, match="is expected"):
        g.project(row[1:])


def test_layover_and_shadow(island):
    slc, terrain, g = island
    lon0, lat0 = ISCHIA.centre
    x0, y0 = _mercator(lon0, lat0, terrain.zoom)
    y, x = np.mgrid[:terrain.height.shape[0], :terrain.height.shape[1]]
    step = 156543.034 * np.cos(np.radians(lat0)) / 2**terrain.zoom
    across = (x + terrain.x0 - x0) * step                        # ridge along the north, 45 deg on both sides
    ridge = Terrain(np.clip(800 - np.abs(across), 0, None), terrain.zoom, terrain.x0, terrain.y0)
    m = mapping.geocode_slc(slc, ridge, grid=g.grid)
    middle = m.grid.shape[0] // 2
    lon = m.grid.lonlat(np.full(m.grid.shape[1], middle), np.arange(m.grid.shape[1]))[0]
    west = (lon - lon0) * 84_300
    line = m.mask[middle]
    assert (line[(west > -600) & (west < -200)] == mapping.LAYOVER).all()         # faces the radar, 45 > 34 deg
    assert (line[(west > 200) & (west < 600)] == 0).all()                         # 45 < 90 - 34: still lit
    assert not line[np.abs(west) > 1000].any()


def test_files(island, tmp_path):
    from PIL import Image
    slc, _, g = island
    page = mapping_export.write_map(tmp_path / "map", {"hh": g, "hv": g}, flat=g, title="</script><script>alert(1)</script>")
    assert "<script>alert" not in page.read_text() and "__INFO__" not in page.read_text()
    info = json.loads((tmp_path / "map" / "map.json").read_text())
    assert [d["id"] for d in info["layers"]][:3] == ["hh", "hv", "flat"]
    z, tx, ty = g.grid.zoom, g.grid.tx, g.grid.ty
    k = next((i, j) for i in range(g.grid.nty) for j in range(g.grid.ntx) if g.inside[i * 256 + 128, j * 256 + 128])
    im = Image.open(tmp_path / "map" / "hh" / str(z) / str(tx + k[1]) / f"{ty + k[0]}.png")
    alpha = np.asarray(im.convert("RGBA"))[..., 3]
    s = np.s_[k[0] * 256:(k[0] + 1) * 256, k[1] * 256:(k[1] + 1) * 256]
    assert ((alpha > 0) == g.inside[s]).all()
    zooms = sorted(int(p.name) for p in (tmp_path / "map" / "hh").iterdir())
    assert zooms == list(range(info["layers"][0]["zmin"], z + 1)) and len(zooms) > 2
    with Image.open(tmp_path / "map" / "hh.tif") as t:
        assert t.size == g.grid.shape[::-1] and t.tag_v2[34735][-1] == 3857
        x, y = t.tag_v2[33922][3:5]
        step = t.tag_v2[33550][0]
    w, _, _, n = g.grid.bounds
    assert x / 6378137 == pytest.approx(np.radians(w)) and np.degrees(np.arctan(np.sinh(y / 6378137))) == pytest.approx(n)
    assert step == pytest.approx(g.grid.mercator_step)


def test_zooming_in_loses_nothing(island, tmp_path):
    """The tiles made piece by piece, against the whole map computed directly with small pixels."""
    from PIL import Image
    slc, terrain, g = island
    zoom = mapping.detail_zoom(g, slc)
    assert zoom > g.grid.zoom
    step = g.grid.ground_step(40.7) / 2 ** (zoom - g.grid.zoom)
    assert step <= 1.05 * min(mapping.ground_pixel(slc)) < 2 * step
    assert mapping.detail_zoom(g, slc, max_pixels=1) == g.grid.zoom           # too large: no finer tiles
    f = 2 ** (zoom - g.grid.zoom)
    b = g.grid
    fine = mapping.geocode_slc(slc, terrain, grid=mapping.MapGrid(zoom, b.tx * f, b.ty * f, b.ntx * f, b.nty * f))
    x = mapping.read_detail(g, slc, zoom, slice(0, b.shape[0]), slice(0, b.shape[1]))
    ok = np.isfinite(x)
    assert x.shape == fine.power.shape and not (ok & ~fine.inside).any() and ok.sum() > 0.98 * fine.inside.sum()
    assert np.corrcoef(x[ok], fine.power[ok])[0, 1] > 0.98
    # the files: same place, same pixels, and the page knows how deep it can go
    mapping_export.write_map(tmp_path / "map", {"hh": g}, slcs={"hh": slc.save(tmp_path / "slc_hh.npz")}, tif=False)
    info = json.loads((tmp_path / "map" / "map.json").read_text())
    assert info["layers"][0]["zmax"] == zoom and info["pixel_m"] == pytest.approx(step, abs=0.06)
    levels, seen = mapping_export.grey_range(g.power), 0
    for p in (tmp_path / "map" / "hh" / str(zoom)).rglob("*.png"):
        i, j = (int(p.stem) - b.ty * f) * 256, (int(p.parent.name) - b.tx * f) * 256
        grey = np.asarray(Image.open(p)).astype(int)
        want = mapping_export.to_grey(x[i:i + 256, j:j + 256], levels)
        assert ((grey > 0) == (want > 0)).mean() > 0.999 and np.abs(grey - want).max() <= 1
        seen += np.count_nonzero(grey)
    assert seen == ok.sum()


def test_one_bright_point_stays_one_point(island):
    """A single bright sample is lost in the average of the whole map, not in the deepest zoom."""
    slc, _, g = island
    zoom = mapping.detail_zoom(g, slc)
    i, j = np.argwhere(g.inside & (g.height < 0.1))[5000]
    row, col = int(round(float(g.row[i, j]))), int(round(float(g.col[i, j])))
    data = np.zeros_like(slc.data)
    data[row, col] = 1
    x = mapping.read_detail(g, SLC(data, slc.meta), zoom, slice(i - 8, i + 9), slice(j - 8, j + 9))
    assert np.nanmax(x) > 0.3 and np.count_nonzero(x > 0) <= 9
    k, l = np.unravel_index(np.nanargmax(x), x.shape)
    f = 2 ** (zoom - g.grid.zoom)
    assert abs((k + 0.5) / f - 8.5) < 1.1 and abs((l + 0.5) / f - 8.5) < 1.1


def test_coarser_tiles_line_up():
    grid = mapping.MapGrid(10, 5, 7, 2, 1)
    x = np.full(grid.shape, np.nan, np.float32)
    x[:, :256] = 3
    y, up = mapping_export._coarser(x, grid)
    assert (up.zoom, up.tx, up.ty, up.ntx, up.nty) == (9, 2, 3, 2, 1) and y.shape == up.shape
    assert (y[128:, 128:256] == 3).all() and np.isnan(y[:128]).all() and np.isnan(y[:, 256:]).all()


def test_old_slc_reads_the_orbit_in_the_product(tmp_path):
    pytest.importorskip("numba", reason="needs numba: uv sync --extra fast")
    from sarfocus.pipeline import focus_product
    from sarfocus.stripmap.simulate import write_fake_product
    safe = write_fake_product(tmp_path / "data" / "S1X_OLD_RAW.SAFE", n_az=3000, n_rg=2048, n_clutter=20, pols=("hh",))
    slc = focus_product(safe, count=3000, plots=False)["hh"]
    new = mapping.RadarGrid.from_slc(slc)
    old = SLC(slc.data, {k: v for k, v in slc.meta.items() if k not in ("orbit", "tx_delay_s")})
    with pytest.raises(ValueError, match="Level-0 product is needed"):
        mapping.RadarGrid.from_slc(old)
    r = mapping.RadarGrid.from_slc(old, safe)
    assert r.tx_delay == new.tx_delay > 1e-3 and np.allclose(r.orbit.coef, new.orbit.coef)
    # the command, on the saved file; heights given: nothing is downloaded
    slc.save(tmp_path / "outputs" / "S1X_OLD_RAW" / "slc_hh.npz")
    assert cli.main(["--workspace", str(tmp_path), "map", "--height", "0", "--zoom", "12"]) == 0
    out = tmp_path / "outputs" / "S1X_OLD_RAW"
    assert (out / "map" / "index.html").exists() and (out / "figures" / "map_4_result_hh.png").exists()
    from sarfocus.app.server import App
    from sarfocus.workspace import Workspace
    m = App(Workspace.default(tmp_path)).api_figures({"product": "S1X_OLD_RAW.SAFE"})["map"]
    assert m["format"] == mapping_export.FORMAT and not m["outdated"]
    # a map made before the deep zooms: the app makes it again
    old_map = json.loads((out / "map" / "map.json").read_text())
    old_map.pop("format")
    (out / "map" / "map.json").write_text(json.dumps(old_map))
    assert App(Workspace.default(tmp_path)).api_figures({"product": "S1X_OLD_RAW.SAFE"})["map"]["outdated"]
    assert m["folder"] == "/files/S1X_OLD_RAW/map" and m["layers"][0]["id"] == "hh"
