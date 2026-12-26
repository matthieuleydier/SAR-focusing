"""Interferograms of IW images: bursts, running Doppler, seams."""

import json

import numpy as np
import pytest
from raw_echoes import write_raw
from test_interferogram import hill

from sarfocus.catalog.aoi import AOI
from sarfocus.catalog.geoid import geoid_height
from sarfocus.features import interferogram as ig
from sarfocus.features.pair_demo import second_pass, simulate_pair
from sarfocus.features.pairs import find_pairs
from sarfocus.features.strips import strips_of
from sarfocus.geocode import ground_to_radar, radar_to_ground
from sarfocus.level0.constants import C_LIGHT
from sarfocus.mapping_demo import pass_over
from sarfocus.slc import SLC
from sarfocus.stripmap.orbit import Orbit
from sarfocus.workspace import Workspace

PLACE = AOI.from_bbox(6.62, 44.80, 6.65, 44.99, "narrow place")


@pytest.fixture(scope="module")
def pair():
    """Two seams, and no movement of the ground: the final phase must be 0 everywhere."""
    return simulate_pair(bn=100, days=6, uplift=0.0, terrain=hill(PLACE), aoi=PLACE, spacing_m=8.0, mode="IW")


def shifted(slc, lines):
    """The same image, announced `lines` too late."""
    meta = json.loads(json.dumps(slc.meta))
    meta["azimuth_time_s"] += lines / meta["prf_hz"]
    return SLC(slc.data, meta, slc.extra)


def test_the_image_has_the_doppler_we_say(pair):
    """Phase step between two lines, averaged: the Doppler, modulo the line rate."""
    for s in strips_of(pair[0]):
        for a in range(0, s.data.shape[0] - 40, 90):
            x = s.data[a:a + 40]
            measured = np.angle(np.sum(x[1:] * np.conj(x[:-1]))) * s.prf / (2 * np.pi)
            expected = s.doppler(s.row0 + a + 20, x.shape[1] / 2)
            assert abs((measured - expected + s.prf / 2) % s.prf - s.prf / 2) < 40


def test_both_bursts_agree_at_the_seams(pair):
    ref = pair[0]
    a, b, c = strips_of(ref)
    assert (a.first, b.first, c.first, c.last) == (0, a.last, b.last, ref.shape[0])
    assert a.end > b.row0 and b.end > c.row0                                # the shared lines were kept
    assert np.array_equal(b.data[b.first - b.row0:b.last - b.row0], ref.data[b.first:b.last])


def test_the_seams_give_the_last_thousandths(pair):
    """Announce the images aligned, when they are 0.02 line apart: only the seams can tell."""
    ref, sec, terrain, _ = pair
    wrong = shifted(sec, 0.02)
    geo = ig.PairGeometry(*ig.check_pair(ref, wrong), 0, 400)
    k = 4 * np.pi / ref.meta["wavelength_m"]
    second = ig.Aligned(ref, wrong, geo)
    s = ig.align_bursts(ref, second, terrain, k)
    assert s.corrected and s.line.size == 2
    good = s.weight > 0.1
    assert np.abs(np.mean(s.before[good])) == pytest.approx(0.02 / s.lines_per_radian, abs=0.1) and np.abs(np.mean(s.after[good])) < 0.02
    cols = np.array([0.0, ref.shape[1] - 1.0])
    found = second.fits[0][0] + second.fits[0][2] * cols
    assert found == pytest.approx([0.02, 0.02], abs=1e-3)


def test_no_jump_from_burst_to_burst(pair):
    ref, sec, terrain, _ = pair
    f = ig.make_interferogram(ref, shifted(sec, -0.8), terrain)
    assert f.meta["shift_px"][0] == pytest.approx(-0.8, abs=0.01)
    ok = f.coherence > 0.7
    assert ok.mean() > 0.4 and np.ptp(f.topo) > 2 * np.pi
    phase = np.where(ok, np.angle(f.filtered), np.nan)
    assert np.nanstd(phase) < 0.15 and abs(np.nanmean(phase)) < 0.05
    for seam in f.meta["seams"]:
        assert abs(np.nanmean(phase[seam - 40:seam]) - np.nanmean(phase[seam:seam + 40])) < 0.05
    # and without looking at the seams' data: the slope inside a burst
    a, b = f.meta["seams"]
    assert abs(np.polyfit(np.arange(b - a), np.nanmean(phase[a:b], axis=1), 1)[0]) * (b - a) < 0.05


def test_noise_at_the_seams_changes_nothing(pair):
    ref, sec, terrain, _ = pair
    rng = np.random.default_rng(5)
    noise = lambda x: (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)).astype(np.complex64)      # noqa: E731
    other = SLC(noise(sec.data), sec.meta, {k: noise(v) for k, v in sec.extra.items()})
    second = ig.Aligned(ref, other, ig.PairGeometry(*ig.check_pair(ref, other), 0, 400))
    s = ig.align_bursts(ref, second, terrain, 200.0)
    assert not s.corrected and not second.fits[0].any()


def test_one_burst_only(pair):
    """An area smaller than a burst: no seam, the patches are enough for a clean result."""
    ref, sec, terrain, _ = pair
    a, z = ref.meta["bursts"][1]["first_line"] + 50, ref.meta["bursts"][1]["last_line"] - 50
    meta = json.loads(json.dumps(ref.meta))
    b = dict(meta["bursts"][1], first_line=0, last_line=z - a - 1, mid_line=meta["bursts"][1]["mid_line"] - a)
    meta |= {"bursts": [b], "azimuth_time_s": meta["azimuth_time_s"] + a / meta["prf_hz"]}
    f = ig.make_interferogram(SLC(ref.data[a:z], meta), sec, terrain)
    assert f.offsets.seams is None and np.std(np.angle(f.filtered[f.coherence > 0.7])) < 0.2


def test_messages_files_and_pairs(pair, tmp_path):
    ref, sec, terrain, _ = pair
    old = json.loads(json.dumps(ref.meta))
    for b in old["bursts"]:
        del b["doppler_slope_hz_per_s"]
    with pytest.raises(ValueError, match="Focus it again"):
        ig.check_pair(SLC(ref.data, old), sec)
    with pytest.raises(ValueError, match="IW2"):
        ig.check_pair(ref, SLC(sec.data, dict(sec.meta, swath="IW2"), sec.extra))
    with pytest.raises(ValueError, match="Focus it again"):
        ig.check_pair(ref.crop((10, 900), (0, None)), sec)
    ws = Workspace.default(tmp_path)
    for s in (ref, sec):
        for swath in ("IW1", "IW2"):
            SLC(s.data, dict(s.meta, swath=swath), s.extra).save(ws.outputs / s.meta["product"] / f"slc_vv_{swath.lower()}.npz")
    back = SLC.load(ws.outputs / ref.meta["product"] / "slc_vv_iw1.npz")
    assert back.extra.keys() == ref.extra.keys() and np.array_equal(back.extra["burst_1_before"], ref.extra["burst_1_before"])
    (group,) = find_pairs(ws)
    assert group["pairs"][0]["pols"] == ["vv_iw1", "vv_iw2"] and "IW" in group["name"]
    assert group["pairs"][0]["bn"] == pytest.approx(100, abs=1)


def test_iw_from_the_raw_data(tmp_path):
    """Raw echoes of two passes, three (short) bursts each -> our TOPS focusing, twice -> interferogram."""
    pytest.importorskip("numba", reason="needs numba: uv sync --extra fast")
    from sarfocus.pipeline import focus_product
    pvt, t0, r0 = pass_over(13.9, 40.7)
    orb0 = Orbit.from_pvt(pvt)
    lon0, lat0 = radar_to_ground(orb0, t0, r0 + 800, 50)
    terrain = hill(AOI.from_bbox(lon0 - 0.03, lat0 - 0.06, lon0 + 0.03, lat0 + 0.06, "x"), top=250)
    # reflectors along the track: a smooth function (time, distance) -> (lon, lat), exact on a few points
    def terms(t, r):
        u, v = t - t0, (r - r0) / 1000
        return np.stack([np.ones(u.shape), u, v, u * v, u * u, v * v, u * u * v], -1)
    t, r = (g.ravel() for g in np.meshgrid(np.linspace(t0 - 2.5, t0 + 2.5, 7), np.linspace(r0 - 400, r0 + 1600, 4), indexing="ij"))
    coef = np.linalg.lstsq(terms(t, r), np.array([radar_to_ground(orb0, a, b, 50) for a, b in zip(t, r)]), rcond=None)[0]
    rng = np.random.default_rng(0)
    n = 120_000
    lon, lat = (terms(t0 + rng.uniform(-2.4, 2.4, n), r0 + rng.uniform(-300, 1400, n)) @ coef).T
    h = terrain.smooth_at(lon, lat) + geoid_height(lon, lat)
    amp = rng.standard_normal(n) + 1j * rng.standard_normal(n)

    def scat(orb, tx):
        t, r, _ = ground_to_radar(orb, lon, lat, h)
        return r, t + tx - r / C_LIGHT, amp
    slcs = []
    for k, p in enumerate((pvt, second_pass(pvt, t0, 13.9, 40.7, 120, 30, 12.0))):
        mid = t0 + (p["t"][0] - pvt["t"][0])
        safe = write_raw(tmp_path / f"S1X_P{k}.SAFE", p, scat, [mid + 1.25 * j - 0.225 + 0.003 * k for j in (-1, 0, 1)], 770, 450,
                         r0 + 60 * k, 60.0 - 25 * k, k, swath="IW1")
        slcs.append(focus_product(safe, bursts=None, plots=False)["hh_iw1"])
    f = ig.make_interferogram(*slcs, terrain)
    assert len(f.meta["seams"]) == 2 and f.offsets.seams.corrected and f.meta["ramp_turns"] == [0.0, 0.0]
    ok = f.coherence > 0.6
    assert ok.mean() > 0.8 and np.ptp(f.topo[ok]) > 2 * np.pi and np.abs(f.meta["shift_px"]).max() < 0.02
    phase = np.angle(f.filtered[ok])
    assert abs(np.mean(phase)) < 0.05 and np.std(phase) < 0.12
