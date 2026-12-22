"""Focusing only an area: SAR-coding, cutting the raw data, full resolution pictures."""

import json
import re

import numpy as np
import pytest

from sarfocus import cli, geocode, pipeline
from sarfocus.catalog import terrain
from sarfocus.catalog.aoi import AOI
from sarfocus.fullres import export_fullres
from sarfocus.level0 import Level0Product
from sarfocus.slc import SLC
from sarfocus.stripmap import orbit
from sarfocus.stripmap.simulate import circular_orbit, write_fake_product


@pytest.fixture(scope="module")
def orb():
    t = np.arange(990.0, 1031.0)
    pos, vel = circular_orbit(t - 1000)
    return orbit.Orbit.from_pvt({"t": t, "pos": pos, "vel": vel})


# ----------------------------------------------------------------------------- geometry
def test_map_to_radar_and_back(orb):
    for t, r, h in [(1001.3, 800e3, 0.0), (1010.0, 850e3, 1500.0), (1025.7, 930e3, 300.0)]:
        lon, lat = geocode.radar_to_ground(orb, t, r, h)
        t2, r2, right = geocode.ground_to_radar(orb, lon, lat, h)
        assert t2[0] == pytest.approx(t, abs=1e-5) and r2[0] == pytest.approx(r, abs=0.5) and right[0]
        assert abs(geocode.doppler_history(orb, lon, lat, h, np.array([t]))[0]) < 0.1      # zero Doppler


def test_height_moves_a_point_towards_the_radar(orb):
    lon, lat = geocode.radar_to_ground(orb, 1010.0, 850e3)
    r = geocode.ground_to_radar(orb, [lon, lon], [lat, lat], [0.0, 1000.0])[1]
    inc = np.radians(orbit.effective_velocity(orb, 1010.0, [850e3]).incidence_deg[0])
    assert r[0] - r[1] == pytest.approx(1000 * np.cos(inc), rel=0.02)


def box_at(orb, t, r, half_deg=0.05, name="box"):
    lon, lat = geocode.radar_to_ground(orb, t, r)
    return AOI.from_bbox(lon - half_deg, lat - half_deg, lon + half_deg, lat + half_deg, name)


def test_window_contains_the_area_plus_the_buffer(orb):
    aoi = box_at(orb, 1010.0, 850e3)
    bare, w = geocode.aoi_window(aoi, orb, buffer=0), geocode.aoi_window(aoi, orb, buffer=0.05)
    assert w.r1 - w.r0 == pytest.approx(1.1 * (bare.r1 - bare.r0)) and w.t1 - w.t0 == pytest.approx(1.1 * (bare.t1 - bare.t0))
    assert bare.t0 == pytest.approx(w.outline_t.min()) and bare.r1 == pytest.approx(w.outline_r.max())
    # a summit in the middle of the area, higher than its edges, stays in the window
    hill = terrain.Terrain.constant(0)
    lon0, lat0 = aoi.centre
    hill.at = lambda lon, lat: 9000 * np.exp(-((lon - lon0) ** 2 + (lat - lat0) ** 2) / 0.01**2)
    top = geocode.ground_to_radar(orb, lon0, lat0, 9000)[1][0]
    assert top < bare.r0 and geocode.aoi_window(aoi, orb, hill).r0 < top
    # a point without a radius is a 5 km circle
    p = geocode.aoi_window(AOI([aoi.centre]), orb, buffer=0)
    assert (p.t1 - p.t0) * 6800 == pytest.approx(10e3, rel=0.05)


def test_area_outside_says_where(orb):
    boxes = [geocode.Box("SM", 0, 1005.0, 1015.0, 840e3, 860e3)]
    for t, r, text in [(1028, 850e3, "after the last image line"), (992, 850e3, "before the first"),
                       (1010, 900e3, "beyond the swath"), (1010, 780e3, "nearer than the swath")]:
        with pytest.raises(ValueError, match=text):
            geocode.clip_to_product(geocode.aoi_window(box_at(orb, t, r), orb), boxes)
    with pytest.raises(ValueError, match="did not pass beside"):
        geocode.aoi_window(AOI.from_bbox(100, -60, 100.1, -59.9), orb)
    lon, lat = geocode.ecef_to_geodetic(orbit.locate_target(orb.position(1010)[0], orb.velocity(1010)[0], 850e3,
                                                            right_looking=False)[None])[1::-1]
    with pytest.raises(ValueError, match="left"):
        geocode.aoi_window(AOI.from_point(float(lat[0]), float(lon[0]), 3), orb)
    half = geocode.clip_to_product(geocode.aoi_window(box_at(orb, 1010, 860e3), orb), boxes)
    assert 0.3 < half.covered < 0.7 and half.r1 == 860e3


def test_terrain_tiles(monkeypatch):
    asked = []

    def tile(z, x, y, timeout):
        asked.append((z, x, y))
        return np.full((256, 256), 100.0 * len(asked))
    monkeypatch.setattr(terrain, "_tile", tile)
    t = terrain.terrain_for(AOI.from_bbox(1.3, 43.5, 1.6, 43.7))
    assert 1 <= len(asked) <= 4 and t.at(1.45, 43.6) > 0 and t.at([1.31, 1.59], [43.51, 43.69]).shape == (2,)
    monkeypatch.setattr(terrain, "_tile", lambda *a: (_ for _ in ()).throw(OSError("offline")))
    assert terrain.terrain_for(AOI.from_bbox(1.3, 43.5, 1.6, 43.7)).at(1.4, 43.6) == 0        # still works offline
    assert terrain.terrain_for(None, height=250).at(1.4, 43.6) == 250


# ----------------------------------------------------------------------------- full resolution picture
def test_fullres_has_every_pixel(tmp_path):
    from PIL import Image
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((1100, 700)) + 1j * rng.standard_normal((1100, 700))).astype(np.complex64)
    x[1099, 699] = 1000
    page = export_fullres(SLC(x, {"polarisation": "hh"}), tmp_path, "slc_hh")
    im = np.asarray(Image.open(tmp_path / "slc_hh.png"))
    assert im.shape == x.shape and im[1099, 699] == 255 and im.std() > 20
    tiles = {p.relative_to(tmp_path / "slc_hh").as_posix() for p in (tmp_path / "slc_hh").rglob("*.jpg")}
    assert tiles == {"0/0_0.jpg", "1/0_0.jpg", "1/0_1.jpg"} | {f"2/{c}_{r}.jpg" for c in (0, 1) for r in (0, 1, 2)}
    t = np.asarray(Image.open(tmp_path / "slc_hh" / "2" / "1_2.jpg")).astype(int)
    assert t.shape == (512, 512) and abs(t[70, 180] - im[1024 + 70, 512 + 180]) < 25          # not averaged
    assert "__INFO__" not in page.read_text()


def test_page_is_safe_with_any_name(tmp_path):
    meta = {"polarisation": "hh", "product": "</script><script>alert(1)</script>"}
    page = export_fullres(SLC(np.ones((20, 20), np.complex64), meta), tmp_path, "slc_hh").read_text()
    assert "<script>alert" not in page


# ----------------------------------------------------------------------------- whole products
@pytest.fixture(scope="module")
def stripmap(tmp_path_factory):
    pytest.importorskip("numba", reason="end-to-end tests need numba: uv sync --extra fast")
    safe = write_fake_product(tmp_path_factory.mktemp("ws") / "data" / "S1X_AOI_RAW.SAFE", n_az=4000, n_rg=2400,
                              n_clutter=60, pols=("hh",))
    whole = pipeline.focus_product(safe, count=4000, plots=False)["hh"]
    l0 = Level0Product(safe).open("hh")
    return safe, whole, orbit.Orbit.from_pvt(orbit.decode_pvt(l0.headers)), geocode.acquisition_boxes(l0)[0]


def same_as(part: SLC, whole: SLC):
    """Coherence between an image of an area and the same pixels of the whole image."""
    i = (part.meta["azimuth_time_s"] - whole.meta["azimuth_time_s"]) * whole.meta["prf_hz"]
    j = (part.meta["r_first_m"] - whole.meta["r_first_m"]) / whole.meta["range_pixel_m"]
    assert abs(i - round(i)) < 0.05 and abs(j - round(j)) < 1e-3
    i, j = round(i), round(j)
    assert i >= 0 and j >= 0
    ref = whole.data[i:i + part.shape[0], j:j + part.shape[1]]
    assert ref.shape == part.shape
    return abs(np.vdot(ref, part.data)) / np.linalg.norm(ref) / np.linalg.norm(part.data)


def test_stripmap_area_is_the_same_image_only_smaller(stripmap, tmp_path):
    safe, whole, orb, box = stripmap
    t, r = (box.t0 + box.t1) / 2, (box.r0 + box.r1) / 2
    aoi = box_at(orb, t, r, 0.007, "my <area>")
    s = pipeline.focus_product(safe, aoi=aoi, out_dir=tmp_path)["hh"]
    assert s.shape[0] < whole.shape[0] / 3 and s.shape[1] < whole.shape[1] / 2
    assert same_as(s, whole) > 0.99
    # the four corners of the area are in the image, and the grid gives their longitude and latitude back
    from sarfocus.geocode_viz import aoi_pixels
    (row, col), (vr, vc) = aoi_pixels(s)
    assert 0 < row.min() < 0.08 * s.shape[0] and 0.92 * s.shape[0] < row.max() < s.shape[0]
    assert 0 < col.min() < 0.08 * s.shape[1] and 0.92 * s.shape[1] < col.max() < s.shape[1]
    from scipy.interpolate import RegularGridInterpolator
    g = s.meta["geolocation_grid"]
    lat = RegularGridInterpolator((np.linspace(0, s.shape[0] - 1, 9), np.linspace(0, s.shape[1] - 1, 9)), g["lat"])
    assert np.allclose(lat(np.column_stack([vr, vc])), [v[1] for v in aoi.ring[:4]], atol=2e-5)
    back = SLC.load(tmp_path / "slc_hh.npz").crop((50, None), (20, None))
    assert aoi_pixels(back)[0][0] == pytest.approx(row - 50, abs=1e-3)                          # still right after a crop
    figs = {p.name for p in (tmp_path / "figures").iterdir()}
    assert {"focus_0_aoi.png", "focus_4_pipeline.png", "focus_9_aoi_hh.png"} <= figs
    assert all(pipeline.caption(f) != f for f in figs)
    assert (tmp_path / "fullres" / "slc_hh.html").exists() and (tmp_path / "fullres" / "slc_hh.png").exists()


def test_long_area_in_blocks(stripmap, monkeypatch):
    """Cutting the azimuth in blocks to save memory changes nothing, and uncovered parts are left out."""
    safe, whole, orb, box = stripmap
    aoi = box_at(orb, (box.t0 + box.t1) / 2, (box.r0 + box.r1) / 2, 0.2)                      # larger than the product
    one = pipeline.focus_product(safe, aoi=aoi, plots=False)["hh"]
    assert one.meta["aoi"]["covered"] < 0.3 and same_as(one, whole) > 0.99
    monkeypatch.setattr(pipeline, "MAX_BLOCK_BYTES", 1)
    l0 = Level0Product(safe).open("hh")
    w = geocode.clip_to_product(geocode.aoi_window(aoi, orb), [box])
    assert len(pipeline._aoi_blocks(l0, l0.echo_index(), w)[2]) == 3
    three = pipeline.focus_product(safe, aoi=aoi, plots=False)["hh"]
    # the ends can differ by a few lines: the Doppler centroid is estimated on the middle block only
    d = round((one.meta["azimuth_time_s"] - three.meta["azimuth_time_s"]) * one.meta["prf_hz"])
    assert abs(d) < 20 and abs(three.shape[0] - one.shape[0]) < 40
    x, y = one.data[20:-20], three.data[20 + d:20 + d + one.shape[0] - 40]
    coherence = np.abs(np.sum(x * np.conj(y), axis=1)) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1)
    assert coherence.min() > 0.9 and np.median(coherence) > 0.99                               # line by line: no seam


def test_iw_area_across_two_bursts_and_two_subswaths(tmp_path):
    pytest.importorskip("numba", reason="end-to-end tests need numba: uv sync --extra fast")
    from sarfocus.demo import write_demo_product
    from test_modes import check_targets
    safe = write_demo_product(tmp_path / "S1X_IW_AOI_RAW.SAFE", "IW", bursts=2, n_valid=400, n_scatterers=8000)
    l0 = Level0Product(safe).open("vv")
    orb = orbit.Orbit.from_pvt(orbit.decode_pvt(l0.headers))
    whole = pipeline.focus_product(safe, bursts=0, plots=False)
    a, b = [x for x in geocode.acquisition_boxes(l0) if x.name == "IW1"]
    t, r = (a.t1 + b.t0) / 2, a.r1 - 100
    ring = [geocode.radar_to_ground(orb, t + i, r + j) for i, j in ((-0.8, -350), (-0.8, 350), (0.8, 350), (0.8, -350))]
    slcs = pipeline.focus_product(safe, aoi=AOI(ring + ring[:1], "seam"), out_dir=tmp_path / "out")
    assert set(slcs) == {"vv_iw1", "vv_iw2"}
    # together, the two sub-swaths contain the whole area and its buffer (these
    # synthetic ones, 900 m wide, overlap less than the real ones: up to 50 m missing in between)
    w = geocode.aoi_window(AOI(ring + ring[:1]), orb)
    near, far = (slcs[k].slant_ranges() for k in ("vv_iw1", "vv_iw2"))
    assert near[0] <= w.r0 and near[-1] > far[0] - 50 and far[-1] >= w.r1
    assert len(slcs["vv_iw1"].meta["bursts"]) == 2 and same_as(slcs["vv_iw1"], whole["vv_iw1"]) > 0.99
    n = min(slcs["vv_iw2"].shape[0], whole["vv_iw2"].shape[0])
    assert n > 700 and check_targets(safe, slcs, 1.1) >= 0
    # an area inside one sub-swath only needs that one
    boxes = [x for x in geocode.acquisition_boxes(l0) if x.name == "IW3"]
    aoi = box_at(orb, boxes[0].t0 + 1.2, (boxes[0].r0 + boxes[0].r1) / 2 + 100, 0.0015)
    assert set(pipeline.focus_product(safe, aoi=aoi, plots=False)) == {"vv_iw3"}


def test_wave_area(tmp_path):
    pytest.importorskip("numba", reason="end-to-end tests need numba: uv sync --extra fast")
    from sarfocus.demo import write_demo_product
    safe = write_demo_product(tmp_path / "S1X_WV_AOI_RAW.SAFE", "WV", bursts=1, n_valid=500, n_scatterers=2000,
                              burst_scale=0.7)
    l0 = Level0Product(safe).open("vv")
    orb = orbit.Orbit.from_pvt(orbit.decode_pvt(l0.headers))
    b = geocode.acquisition_boxes(l0)[1]
    slcs = pipeline.focus_product(safe, aoi=box_at(orb, (b.t0 + b.t1) / 2, (b.r0 + b.r1) / 2, 0.004), out_dir=tmp_path / "o")
    assert set(slcs) == {"vv_wv2_000"} and "aoi" in slcs["vv_wv2_000"].meta


# ----------------------------------------------------------------------------- command line, app
def save_search(ws, safe, aoi):
    from sarfocus.catalog import save_results
    from sarfocus.catalog.cdse import Product
    p = Product("0", safe.name, "2025-01-01T00:00:00Z", "2025-01-01T00:00:25Z")
    save_results(ws / "data" / "search.json", [p], aoi, {})


def test_command_line_uses_the_area_of_the_search(stripmap, capsys):
    safe, _, orb, box = stripmap
    ws = safe.parents[1]
    lon, lat = geocode.radar_to_ground(orb, (box.t0 + box.t1) / 2, (box.r0 + box.r1) / 2)
    args = ["--workspace", str(ws), "focus", "--no-plots", "--height", "0"]
    assert cli.main(args + ["--aoi", f"{lat},{lon},0.5km", "--buffer", "10"]) == 0
    s = SLC.load(ws / "outputs" / safe.stem / "slc_hh.npz")
    assert s.meta["aoi"]["buffer"] == 0.1 and s.shape[0] * s.meta["azimuth_pixel_m"] == pytest.approx(1200, rel=0.05)
    assert "full resolution" in capsys.readouterr().out
    save_search(ws, safe, box_at(orb, (box.t0 + box.t1) / 2, (box.r0 + box.r1) / 2, 0.005, "searched"))
    assert cli.main(args) == 0 and "searched" in capsys.readouterr().out
    assert SLC.load(ws / "outputs" / safe.stem / "slc_hh.npz").meta["aoi"]["name"] == "searched"
    assert cli.main(args + ["--aoi", "none", "--no-fullres", "--count", "2500"]) == 0
    assert "aoi" not in SLC.load(ws / "outputs" / safe.stem / "slc_hh.npz").meta
    assert cli.main(args + ["--aoi", "10,10,1km"]) == 1                                        # not in this acquisition


def test_app_focuses_the_area(stripmap):
    from sarfocus.app.server import App
    from sarfocus.workspace import Workspace
    import time
    safe, _, orb, box = stripmap
    app = App(Workspace.default(safe.parents[1]))
    ring = box_at(orb, (box.t0 + box.t1) / 2, (box.r0 + box.r1) / 2, 0.005).ring
    with pytest.raises(ValueError, match="buffer"):
        app.api_focus({"product": safe.name, "ring": ring, "buffer": 500})
    job = app.api_focus({"product": safe.name, "ring": ring, "name": "drawn", "height": "0", "plots": False})
    for _ in range(300):
        j = app.api_job(job["id"])
        if j["state"] != "running":
            break
        time.sleep(0.2)
    assert j["state"] == "done", j["log"][-5:]
    (page,) = j["result"]["viewers"]
    assert re.search(r"/fullres/slc_hh\.html$", page)
    text = (app.ws.outputs / page.removeprefix("/files/")).read_text()
    info = json.loads(re.search(r"const I = (.*);\n", text)[1])
    assert info["title"].startswith("drawn") and len(info["corners"]) == 4 and info["grid"]
