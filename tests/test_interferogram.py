"""Interferograms: every step against a known answer."""

import json

import numpy as np
import pytest

from sarfocus import cli
from sarfocus.catalog.geoid import geoid_height
from sarfocus.catalog.terrain import Terrain, _mercator
from sarfocus.features import interferogram as ig
from sarfocus.features.baseline import overlap, pair_baseline
from sarfocus.features.pair_demo import LAM, second_pass, simulate_pair
from sarfocus.features.pairs import find_pairs
from sarfocus.geocode import geodetic_to_ecef, ground_to_radar, radar_to_ground
from sarfocus.catalog.aoi import AOI
from sarfocus.mapping import RadarGrid
from sarfocus.mapping_demo import DR, PRF, TX_DELAY, pass_over
from sarfocus.slc import SLC
from sarfocus.stripmap.orbit import Orbit
from sarfocus.workspace import Workspace

K = 4 * np.pi / LAM
PLACE = AOI.from_bbox(13.88, 40.71, 13.92, 40.74, "small place")


def hill(aoi=PLACE, top=300.0) -> Terrain:
    """One smooth hill, on the grid of the terrain tiles."""
    (x0, x1), (y1, y0) = _mercator(np.array([aoi.bounds[0], aoi.bounds[2]]), np.array([aoi.bounds[1], aoi.bounds[3]]), 13)
    y, x = np.mgrid[int(y0) - 80:int(y1) + 80, int(x0) - 80:int(x1) + 80]
    r2 = ((x - (x0 + x1) / 2) / (x1 - x0)) ** 2 + ((y - (y0 + y1) / 2) / (y1 - y0)) ** 2
    return Terrain(5 + top * np.exp(-r2 / 0.08), 13, int(x0) - 80, int(y0) - 80, "one hill")


@pytest.fixture(scope="module")
def pair():
    return simulate_pair(bn=200, days=12, uplift=0.05, terrain=hill(), aoi=PLACE, spacing_m=3.0)


@pytest.fixture(scope="module")
def made(pair):
    ref, sec, terrain, _ = pair
    return ig.make_interferogram(ref, sec, terrain)


def two_grids(bn, bpar, days=12.0):
    pvt, t0, r = pass_over(13.9, 40.7)
    pvt2 = second_pass(pvt, t0, 13.9, 40.7, bn, bpar, days)
    grids = [RadarGrid(Orbit.from_pvt(p), t - 0.5, PRF, r - 2500, DR, (1700, 2200), TX_DELAY) for p, t in ((pvt, t0), (pvt2, t0 + pvt2["t"][0] - pvt["t"][0]))]
    return grids


def test_baselines_of_a_known_shift():
    for bn, bpar in ((150, 40), (-80, 0), (30, -200)):
        ref, sec = two_grids(bn, bpar)
        b = pair_baseline(ref, sec, 0.0, LAM, 42e6)
        assert b.bn == pytest.approx(bn, abs=0.5) and b.bpar == pytest.approx(bpar, abs=0.5)
        assert b.bt_days == pytest.approx(12, abs=0.01) and overlap(ref, sec) > 0.9
        # the height of ambiguity, without its formula: raise the ground, at constant distance, until the phase makes a turn
        t, r = ref.time_range(850, 1100)
        phase = []
        for h in (0.0, 1.0):
            lon, lat = radar_to_ground(ref.orbit, float(t), float(r), h)
            phase.append(K * (ground_to_radar(sec.orbit, lon, lat, h)[1][0] - ground_to_radar(ref.orbit, lon, lat, h)[1][0]))
        slope = phase[1] - phase[0]
        assert 2 * np.pi / abs(slope) == pytest.approx(b.height_of_ambiguity, rel=0.02)
        assert np.sign(slope) == -np.sign(bn)                             # the convention written in baseline.py
        assert 3000 < b.critical < 6000


def test_no_baseline_no_relief():
    ref, sec = two_grids(0, 0)
    b = pair_baseline(ref, sec, 0.0, LAM)
    assert b.height_of_ambiguity == float("inf") and b.to_dict()["height_of_ambiguity"] is None and b.critical is None


def test_geometry_against_the_exact_computation():
    ref, sec = two_grids(200, 50)
    geo = ig.PairGeometry(ref, sec, 0, 1500)
    rng = np.random.default_rng(0)
    for i, j, h in zip(rng.uniform(0, 1699, 20), rng.uniform(0, 2199, 20), rng.uniform(0, 1500, 20)):
        t, r = ref.time_range(i, j)
        lon, lat = radar_to_ground(ref.orbit, float(t), float(r), h)
        r1, (t2, r2, _) = ground_to_radar(ref.orbit, lon, lat, h)[1], ground_to_radar(sec.orbit, lon, lat, h)
        assert geo("dr", i, j, h)[0, 0] == pytest.approx(r2[0] - r1[0], abs=2e-4)      # 0.2 mm = 1/140 fringe
        p, q = sec.pixel(t2, r2)
        assert geo("row2", i, j, h)[0, 0] == pytest.approx(p[0], abs=1e-3) and geo("col2", i, j, h)[0, 0] == pytest.approx(q[0], abs=1e-3)


def test_height_seen_by_each_pixel():
    ref, sec = two_grids(200, 50)
    t, r = ref.time_range(850, 1100)
    lon, lat = radar_to_ground(ref.orbit, float(t), float(r), 50)
    terrain = hill(AOI.from_bbox(lon - 0.02, lat - 0.015, lon + 0.02, lat + 0.015, "x"))
    sea = float(geoid_height(lon, lat))
    # from the map to the image, then back
    lo, la = lon + np.linspace(-0.012, 0.012, 9), lat + np.linspace(-0.008, 0.008, 9)
    h = terrain.smooth_at(lo, la) + geoid_height(lo, la)
    row, col = ref.pixel(*ground_to_radar(ref.orbit, lo, la, h)[:2])
    geo = ig.PairGeometry(ref, sec, sea - 10, sea + 330)
    found = np.array([ig.radar_heights(geo, terrain, i, j)[0, 0] for i, j in zip(row, col)])
    assert np.abs(found - h).max() < 0.3 and np.ptp(h) > 100


def test_resampling_keeps_the_phase():
    n = np.arange(120)
    f_az, f_rg = 0.05 + 0.3, 0.2                                           # a Doppler centroid of 0.3 cycle per line
    wave = lambda p, q: np.exp(2j * np.pi * (f_az * p + f_rg * q))         # noqa: E731
    i, j = np.meshgrid(np.arange(40), np.arange(50), indexing="ij")
    p, q = 30.37 + i * 1.001, 25.81 + j + 0.002 * i
    out = ig.resample(wave(n[:, None], n[None]).astype(np.complex64), p, q, 0.3)
    assert np.abs(out * np.conj(wave(p, q)) - 1).max() < 0.02
    assert not ig.resample(np.ones((50, 50), np.complex64), p + 500, q).any()       # outside: nothing


def test_the_movement_is_found(pair, made):
    """The fringes come out of the simulated distances. After removing sea and relief, only the uplift must be left."""
    ref, sec, terrain, ground = pair
    f = made
    la, lr = f.looks
    r1, r2 = ig.check_pair(ref, sec)
    geo = ig.PairGeometry(r1, r2, 0, 500)
    rows, cols = np.arange(f.z.shape[0]) * la + (la - 1) / 2, np.arange(f.z.shape[1]) * lr + (lr - 1) / 2
    lon, lat = geo("lon", rows, cols, f.height), geo("lat", rows, cols, f.height)
    inc = np.radians(f.baseline["incidence_deg"])
    expected = -K * ground.movement(lon, lat) * np.cos(inc)
    good = f.coherence > 0.7
    assert good.mean() > 0.3 and np.ptp(expected[good]) > 1.5 * np.pi and np.ptp(f.topo) > 6 * np.pi
    err = np.angle(f.filtered * np.exp(-1j * expected))[good]
    assert abs(np.mean(err)) < 0.1 and np.std(err) < 0.25                  # 0.25 rad = 1 mm
    assert f.towards_satellite()[good].max() > 0.012                       # sign: rising = closer
    assert np.abs(f.meta["shift_px"]).max() < 0.05 and f.meta["ramp_turns"] == [0.0, 0.0]
    # the coherence is that of the fields (a bit less: thermal noise), and the average hides nothing
    truth = ground.coherence(lon, lat, 12)
    for lo, hi in ((0.3, 0.5), (0.7, 0.9), (0.9, 1.0)):
        m = (truth > lo) & (truth < hi)
        assert abs(f.coherence[m].mean() - truth[m].mean()) < 0.1


def test_steps_add_up(made):
    f = made
    turn = lambda z: np.exp(1j * np.angle(z))                              # noqa: E731
    assert np.abs(turn(f.raw()) - turn(f.z) * np.exp(1j * (f.flat + f.topo)))[f.z != 0].max() < 1e-3
    assert np.abs(turn(f.flattened()) - turn(f.z) * np.exp(1j * f.topo))[f.z != 0].max() < 1e-3


def test_a_wrong_orbit_is_repaired(pair):
    """The second orbit is announced 3 m, and 2 ms, from where it was."""
    ref, sec, terrain, _ = pair
    m = json.loads(json.dumps(sec.meta))
    b = second_pass({k: np.array(v) for k, v in m["orbit"].items()}, np.mean(m["orbit"]["t"]), *PLACE.centre, 25.0, 3.0, 1.0, drift=0.0)
    m["orbit"] = {"t": m["orbit"]["t"], "pos": b["pos"].tolist(), "vel": b["vel"].tolist()}
    m["azimuth_time_s"] += 0.002
    f = ig.make_interferogram(ref, SLC(sec.data, m), terrain)
    assert f.meta["shift_px"][0] == pytest.approx(0.002 * PRF, abs=0.1) and f.meta["shift_px"][1] == pytest.approx(3.0 / DR, abs=0.1)
    assert max(np.abs(f.meta["ramp_turns"])) > 1                            # 25 m of Bn: several fringes, removed
    kept = ig.make_interferogram(ref, SLC(sec.data, m), terrain, keep_ramp=True)
    assert kept.meta["ramp_turns"] == [0.0, 0.0]
    w = lambda x: abs(np.mean((x.z / np.maximum(np.abs(x.z), 1e-30))[x.coherence > 0.7]))      # noqa: E731
    assert w(f) > 2 * w(kept)


def test_no_coherence_no_fringes(pair):
    ref, _, terrain, _ = pair
    rng = np.random.default_rng(3)
    noise = (rng.standard_normal(ref.shape) + 1j * rng.standard_normal(ref.shape)).astype(np.complex64)
    f = ig.make_interferogram(ref, SLC(noise, dict(ref.meta)), terrain)
    assert f.coherence.mean() < 0.25 and not f.offsets.used.sum() >= 6


def test_clear_messages(pair):
    ref, sec, terrain, _ = pair
    for change, words in (({"mode": "IW"}, "Stripmap"), ({"polarisation": "hv"}, "HV"), ({"relative_orbit": 12}, "relative orbit"),
                          ({"azimuth_time_s": sec.meta["azimuth_time_s"] + 5}, "ground in common")):
        a = SLC(ref.data, dict(ref.meta, relative_orbit=44)) if "relative_orbit" in change else ref
        with pytest.raises(ValueError, match=words):
            ig.make_interferogram(a, SLC(sec.data, dict(sec.meta, **change)), terrain)


def test_pairs_files_and_command(pair, tmp_path, monkeypatch, capsys):
    ref, sec, terrain, _ = pair
    ws = Workspace.default(tmp_path)
    for s, name in ((ref, "S1A_S3_RAW__0SDH_20260101T170500_20260101T170530_000001_000001_AAAA"),
                    (sec, "S1A_S3_RAW__0SDH_20260113T170500_20260113T170530_000002_000002_BBBB")):
        SLC(s.data, dict(s.meta, product=name + ".SAFE", relative_orbit=44)).save(ws.outputs / name / "slc_hh.npz")
    head = SLC.peek(next(ws.outputs.glob("*AAAA/slc_hh.npz")))
    assert head.shape == ref.shape and head.meta["relative_orbit"] == 44
    (group,) = find_pairs(ws)
    assert [i["date"] for i in group["images"]] == ["2026-01-01", "2026-01-13"] and group["images"][1]["bn"] == pytest.approx(200, abs=1)
    assert group["pairs"][0]["bn"] == pytest.approx(200, abs=1) and "44" in group["name"]
    monkeypatch.setattr("sarfocus.mapping.terrain_for_map", lambda bounds, height=None: terrain)
    root = ["--workspace", str(tmp_path)]
    assert cli.main([*root, "pairs"]) == 0 and "+200" in capsys.readouterr().out
    assert cli.main([*root, "ifg", "7"]) == 1
    assert cli.main([*root, "ifg"]) == 0
    out = ws.outputs / "interferograms" / "S1A_20260101T170500_AAAA__S1A_20260113T170500_BBBB__hh"
    assert len(list((out / "figures").glob("ifg_*.png"))) == 7
    info = json.loads((out / "ifg.json").read_text())
    w, s, e, n = info["bounds"]
    assert w < 13.88 and e > 13.92 and s < 40.71 and n > 40.74 and info["a"].endswith("AAAA")
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "__INFO__" not in page and '"map"' in page
    back = ig.Interferogram.load(out / "ifg.npz")
    assert back.looks == (4, 4) and back.baseline["bn"] == pytest.approx(200, abs=1)
    # the app gives the same
    from sarfocus.app.server import App
    got = App(ws).api_pairs({})
    json.dumps(got)
    assert got["made"][0]["fringes"].startswith("/files/interferograms/") and len(got["made"][0]["captions"]) == 7


def write_raw(folder, pvt, scat, t0, n_az, n_valid, r_near, fdc, seed):
    """A Level-0 product: the echoes of `scat` = (distance, packet time, complex amplitude)."""
    from sarfocus.demo import simulate_burst
    from sarfocus.level0.constants import C_LIGHT, DELTA_T_SUPPL, F_REF
    from sarfocus.level0.encode import build_packet, encode_fdbaq
    from sarfocus.level0.packets import parse_headers
    from sarfocus.level0.reader import replica_chirp
    from sarfocus.stripmap.orbit import effective_velocity
    from sarfocus.stripmap.simulate import _pvt_words
    orb = Orbit.from_pvt(pvt)
    pri = round(F_REF / 1900) / F_REF
    rank = int((2 * r_near / C_LIGHT - DELTA_T_SUPPL) // pri)
    kw = dict(pri_s=pri, swst_s=round((2 * r_near / C_LIGHT - DELTA_T_SUPPL - rank * pri) * F_REF) / F_REF, rank=rank,
              txpl_s=round(8e-6 * F_REF) / F_REF, txprr_hz_per_s=59.4e6 / 8e-6, rgdec=4, polarisation=1, ecc=1)
    h = parse_headers(np.frombuffer(build_packet(b"\0" * 8, 2, **kw), np.uint8), np.array([0]))
    r_first, fs, rep = float(h["near_range_m"][0]), float(h["fs_hz"][0]), replica_chirp(h, 0)
    n_valid += (n_valid + rep.size) % 2
    t = t0 + np.arange(n_az) * pri
    v = effective_velocity(orb, t[n_az // 2], np.linspace(r_first, r_first + n_valid * C_LIGHT / 2 / fs, 5)).v_eff_at
    r, tz, amp = scat(orb, rank * pri)
    # the simulator wants real amplitudes: the real and the imaginary parts, one after the other
    raw = sum(k * simulate_burst((r, tz, part), t, r_first, fs, n_valid, rep, v, 0.0, fdc, seed=seed + i, noise=0.05)
              for i, (k, part) in enumerate(((1, amp.real), (1j, amp.imag))))
    raw *= 25 / np.std(raw)
    folder.mkdir(parents=True)
    with open(folder / "s1x-s3-raw-s-hh-test.dat", "wb") as f:
        for i, line in enumerate(raw):
            ud, nq, *_ = encode_fdbaq(line, brc=4)
            pk = bytearray(build_packet(ud, nq, count=i, time_s=t[i], **kw))
            if i % 64 == 0:
                words = _pvt_words(t[i], orb.position(t[i])[0], orb.velocity(t[i])[0])
            pk[26] = i % 64 + 1
            pk[27:29] = int(words[i % 64]).to_bytes(2, "big")
            f.write(bytes(pk))
    return folder


def test_from_the_raw_data(tmp_path):
    """The whole chain: raw echoes of two passes -> our focusing, twice -> interferogram. If the focusing damaged the phase
    or the position, it would show here."""
    pytest.importorskip("numba", reason="needs numba: uv sync --extra fast")
    from sarfocus.level0.constants import C_LIGHT
    from sarfocus.pipeline import focus_product
    pvt, t0, r0 = pass_over(13.9, 40.7)
    passes = [pvt, second_pass(pvt, t0, 13.9, 40.7, 200, 30, 12.0)]
    lon0, lat0 = radar_to_ground(Orbit.from_pvt(pvt), t0, r0 + 900, 50)
    terrain = hill(AOI.from_bbox(lon0 - 0.015, lat0 - 0.012, lon0 + 0.015, lat0 + 0.012, "x"), top=150)
    rng = np.random.default_rng(0)
    n = 90_000
    lon, lat = lon0 + rng.uniform(-0.026, 0.026, n), lat0 + rng.uniform(-0.055, 0.055, n)
    h = terrain.smooth_at(lon, lat) + geoid_height(lon, lat)
    amp = rng.standard_normal(n) + 1j * rng.standard_normal(n)

    def scat(orb, tx):
        t, r, _ = ground_to_radar(orb, lon, lat, h)
        return r, t + tx - r / C_LIGHT, amp                                # packet times, see RadarGrid._late
    slcs = []
    for k, p in enumerate(passes):
        mid = t0 + (p["t"][0] - pvt["t"][0])
        safe = write_raw(tmp_path / f"S1X_P{k}.SAFE", p, scat, mid - 0.7 + 0.013 * k, 2700, 700, r0 + 60 * k, 60.0 - 25 * k, k)
        slcs.append(focus_product(safe, count=2700, plots=False)["hh"])
    f = ig.make_interferogram(*slcs, terrain)
    assert f.baseline["bn"] == pytest.approx(200, abs=2)
    ok = f.coherence > 0.6
    assert ok.mean() > 0.6 and np.ptp(f.topo[ok]) > 2 * np.pi
    assert np.abs(f.meta["shift_px"]).max() < 0.1 and f.meta["ramp_turns"] == [0.0, 0.0]
    phase = np.angle(f.filtered[ok])
    assert abs(np.mean(phase)) < 0.15 and np.std(phase) < 0.35


def test_ecef_shift_is_what_we_think():
    """second_pass moves the satellite by exactly sqrt(bn^2 + bpar^2)."""
    pvt, t0, _ = pass_over(13.9, 40.7)
    moved = second_pass(pvt, t0, 13.9, 40.7, 300, 400, 6, drift=0)
    assert np.linalg.norm(moved["pos"] - pvt["pos"], axis=1) == pytest.approx(500, abs=1e-3)
    assert geodetic_to_ecef(13.9, 40.7).shape == (1, 3)
