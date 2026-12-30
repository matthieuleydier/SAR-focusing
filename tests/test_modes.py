"""IW, EW and WV: bursts, beam rotation, TOPS focusing, and whole synthetic products."""

import json

import numpy as np
import pytest

from sarfocus import cli
from sarfocus.level0 import Level0Product, encode
from sarfocus.level0.bursts import find_bursts, pulse_rows, select_bursts
from sarfocus.level0.constants import C_LIGHT, HUFFMAN_CODES
from sarfocus.modes import MODES, mode_of
from sarfocus.slc import SLC
from sarfocus.tops import focus, steering
from sarfocus.tops.process import read_burst, remove_offset

LAM, V = C_LIGHT / 5.405e9, 7100.0


# ----------------------------------------------------------------------------- bursts
def fake_headers(sequence, n=200, prf=1700.0, ecc=8, skip=()):
    """Headers of consecutive bursts of the given swath numbers. skip: pulses lost on the way."""
    sw = np.repeat(sequence, n)
    k = np.arange(sw.size)
    keep = ~np.isin(k, skip)
    k, sw = k[keep], sw[keep]
    return {"swath_number": sw, "time_s": 100 + k / prf, "pri_s": np.full(k.size, 1 / prf), "pri_count": k,
            "ssb_flag": np.zeros(k.size, int), "signal_type": np.zeros(k.size, int), "ecc": np.full(k.size, ecc),
            "near_range_m": 800e3 + 40e3 * (sw - sw.min())}


def test_mode_and_bursts_from_headers():
    h = fake_headers([10, 11, 12] * 3)
    assert mode_of(h) == "IW"
    b = find_bursts(h)
    assert [x.swath for x in b] == ["IW1", "IW2", "IW3"] * 3
    assert [x.number for x in b] == [0, 0, 0, 1, 1, 1, 2, 2, 2] and all(x.n_echoes == 200 for x in b)
    assert [mode_of(fake_headers([1], ecc=e)) for e in (1, 6, 9, 10, 32)] == ["SM", "SM", "WV", "SM", "EW"]
    # EW: named from near to far range, whatever the codes
    assert {x.swath for x in find_bursts(fake_headers([14, 13, 15, 17, 16], ecc=32))} == {f"EW{i}" for i in range(1, 6)}


def test_select_bursts():
    h = fake_headers([11, 12] + [10, 11, 12] * 4 + [10])
    b = find_bursts(h)
    mid = select_bursts(b, None, 2)
    assert [(x.swath, x.t_start) for x in mid] == sorted([(x.swath, x.t_start) for x in mid], key=lambda x: x[1])
    assert {s: sum(x.swath == s for x in mid) for s in ("IW1", "IW2", "IW3")} == {"IW1": 2, "IW2": 2, "IW3": 2}
    assert np.ptp([x.t_mid for x in mid]) < 6 * 200 / 1700            # neighbours in time
    assert {x.swath for x in select_bursts(b, ["iw2"], None)} == {"IW2"} and len(select_bursts(b, ["iw2"], 0)) == 5
    with pytest.raises(ValueError):
        select_bursts(b, ["iw7"], 1)
    # a burst cut by the end of the product is not used
    h2 = {k: v[:-150] for k, v in fake_headers([10, 11, 12] * 2).items()}
    assert [x.swath for x in select_bursts(find_bursts(h2), None, None)] == ["IW1", "IW2", "IW3", "IW1", "IW2"]


def test_lost_pulses_keep_their_place():
    h = fake_headers([10, 11], skip=(50, 51, 120))
    b = find_bursts(h)[0]
    rows = pulse_rows(h, b)
    assert b.n_echoes == 197 and rows[-1] == 199 and 50 not in rows and 120 not in rows


def test_fast_encoder_writes_the_same_bits():
    rng = np.random.default_rng(0)
    brc = 3
    x = rng.normal(0, 20, 128)
    s, m, _ = encode.quantise(x, brc, 60)
    slow = encode._Bits()
    for a, b in zip(s, m):
        slow.put(int(a), 1)
        slow.put_code(HUFFMAN_CODES[brc][b])
    slow.align16()
    assert encode._pack(encode._VALUE[brc, s, m], encode._LENGTH[brc, m]) == slow.tobytes()


# ----------------------------------------------------------------------------- beam rotation
def burst_geometry(swath="IW1", n_rg=512, fdc=50.0, shift=0.0):
    mode = MODES[swath[:2]]
    sub = mode.swath(swath)
    n = int(sub.burst_s * sub.prf)
    ks = steering.steering_doppler_rate(sub.steering_deg_s, 7590.0, LAM)
    fs = 64.345e6
    return focus.BurstGeometry(prf=sub.prf, fs=fs, wavelength=LAM, r_first=sub.near_range_km * 1e3,
                               range_pixel=C_LIGHT / (2 * fs), n_az=n, t_first=-n / 2 / sub.prf + shift,
                               v_eff=np.full(n_rg, V), fdc=np.full(n_rg, fdc), ks=ks, line_step=mode.azimuth_step_s)


def point_burst(g, targets):
    """Range-compressed burst of a few points: (column, zero-Doppler time, amplitude)."""
    t = g.t_first + np.arange(g.n_az) / g.prf
    j = np.arange(g.v_eff.size)
    x = np.zeros((g.n_az, j.size), complex)
    beam = 2 * V / 12.3
    for col, t0, amp in targets:
        r0 = g.r_first + col * g.range_pixel
        R = np.hypot(r0, V * (t - t0))
        u = (-2 * V**2 * (t - t0) / (LAM * R) - g.f0 - g.ks * t) / beam
        d = j[None, :] - ((R - g.r_first) / g.range_pixel)[:, None]
        x += (amp * np.sinc(u) ** 2 * (np.abs(u) < 1) * np.exp(-4j * np.pi * R / LAM))[:, None] \
            * np.sinc(0.85 * d) * np.exp(-(d / 30) ** 2)
    return x.astype(np.complex64)


def test_steering_is_measured():
    g = burst_geometry(fdc=80.0)
    rng = np.random.default_rng(1)
    targets = [(c, t0, 1.0) for c, t0 in zip(rng.uniform(0, 500, 500), rng.uniform(-2.2, 2.2, 500))]
    rc = point_burst(g, targets)
    t = g.t_first + np.arange(g.n_az) / g.prf
    c = steering.measure_steering(rc, t, g.prf, g.ks)
    assert abs(c.error) < 0.04 and c.fdc == pytest.approx(80, abs=80)
    assert np.abs(c.folded).max() <= g.prf / 2 and np.ptp(c.unfolded) > 2.5 * g.prf       # folded / unfolded
    # wrong nominal value: the data corrects it
    c = steering.measure_steering(rc, t, g.prf, g.ks * 1.3)
    ks, nominal_used = steering.choose_ks(c)
    assert not nominal_used and ks == pytest.approx(g.ks, rel=0.05)
    # pure noise: keep the nominal value
    noise = rng.standard_normal((g.n_az, 64)) + 1j * rng.standard_normal((g.n_az, 64))
    assert steering.choose_ks(steering.measure_steering(noise, t, g.prf, g.ks)) == (g.ks, True)


# ----------------------------------------------------------------------------- focusing one burst
@pytest.mark.parametrize("swath", ["IW1", "IW2", "EW1", "EW4"])
def test_tops_points_land_at_their_place(swath):
    g = burst_geometry(swath, shift=0.0003)
    lines = g.lines()
    assert (lines[-1] - lines[0]) * g.line_step > 2.5 * g.duration      # more ground than a fixed beam
    # on the grid: near the start, the middle and the end of the burst
    where = [(100, lines[0] + 15), (230, 3), (360, lines[-1] - 15)]
    img = focus.focus_burst(point_burst(g, [(c, n * g.line_step, 1.0) for c, n in where]), g, taper=0.75)
    assert img.shape == (lines.size, 512)
    peaks, phases = [], []
    for c, n in where:
        i = n - lines[0]
        w = np.abs(img[max(0, i - 10):i + 11, c - 10:c + 11])
        k = np.unravel_index(np.argmax(w), w.shape)
        assert (k[0] + max(0, i - 10), k[1] + c - 10) == (i, c)
        peaks.append(w.max())
        phases.append(np.angle(img[i, c] * np.exp(4j * np.pi * (g.r_first + c * g.range_pixel) / LAM)))
        width = np.sum(np.abs(img[i - 10:i + 11, c]) > w.max() / np.sqrt(2)) * g.line_step * 6800
        assert width < (45 if swath.startswith("IW") else 65)
    assert np.std(peaks) / np.mean(peaks) < 0.03                         # same gain everywhere: no scalloping
    assert np.ptp(np.unwrap(phases)) < 0.15                              # phase = -4 pi R0 / lambda, as in Stripmap
    assert np.mean(peaks) > 100 * np.median(np.abs(img))


def test_no_rotation_still_focuses():
    """ks = 0: nothing to unfold, the same functions give a plain (Stripmap-like) image."""
    g = burst_geometry()
    g.ks = 0.0
    lines = g.lines()
    img = np.abs(focus.focus_burst(point_burst(g, [(100, 3 * g.line_step, 1.0)]), g, lines))
    i, j = np.unravel_index(img.argmax(), img.shape)
    assert lines[i] == 3 and j == 100


def test_two_bursts_agree_where_they_overlap():
    """The same point seen at the end of one burst and at the start of the next one."""
    n_cycle = round(2.7565 / 2.0555563e-3)
    g = burst_geometry()
    n1 = g.lines()[-1] - 20                                              # line in burst 1
    n2 = n1 - n_cycle
    assert n2 >= g.lines()[0]
    a = focus.focus_burst(point_burst(g, [(200, n1 * g.line_step, 1.0)]), g)[n1 - g.lines()[0], 200]
    b = focus.focus_burst(point_burst(g, [(200, n2 * g.line_step, 1.0)]), g)[n2 - g.lines()[0], 200]
    assert abs(a) == pytest.approx(abs(b), rel=0.03) and abs(np.angle(a * np.conj(b))) < 0.15


def test_constant_offset_makes_bands_and_is_removed():
    """Noise + the same constant at every pulse: bands where the beam meets a multiple of the PRF, none once removed."""
    g = burst_geometry("IW1", 456, fdc=0.0)
    rng = np.random.default_rng(3)
    noise = ((rng.standard_normal((g.n_az, 456)) + 1j * rng.standard_normal((g.n_az, 456))) / np.sqrt(2)).astype(np.complex64)
    lines = g.lines()
    t = lines * g.line_step
    spacing = g.prf / abs(np.median(g.ks / g.alpha()))
    assert 0.95 < spacing < 1.05
    on = np.abs(t - spacing * np.round(t / spacing)) < 0.02                 # where the bands must be
    off = np.abs(t - spacing * np.round(t / spacing)) > 0.2

    def band_db(x):
        p = np.mean(np.abs(focus.focus_burst(x, g, lines, 0.75, slice(0, 400))) ** 2, axis=1)
        return 10 * np.log10(p[on].mean() / p[off].mean())

    clean = band_db(noise)
    assert abs(clean) < 0.4                                                 # only the chance of the draw
    dirty = noise + np.complex64(0.2 * np.exp(1j))
    assert 1.1 < band_db(dirty) - clean < 1.6                               # 10 log10(1 + 0.37): the constant focused alone
    assert abs(remove_offset(dirty) - 0.2 * np.exp(1j)) < 0.01
    assert abs(band_db(dirty) - clean) < 0.02


def test_offset_leaves_lost_pulses_empty():
    x = np.full((5, 4), 2 - 1j, np.complex64)
    x[2] = 0
    assert remove_offset(x, np.array([0, 1, 3, 4])) == 2 - 1j
    assert not x.any()


def test_interpolator_numpy_equals_numba():
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((5, 60)) + 1j * rng.standard_normal((5, 60))).astype(np.complex64)
    pos = np.sort(rng.uniform(-2, 62, (5, 40)), axis=1)
    pos[0, :5] = [10, 11, 12, 13, 14]                                    # exactly on a sample
    loop = np.empty(pos.shape, np.complex64)
    focus._read_shifted_loop(x, pos, loop)
    assert np.allclose(loop, focus._read_shifted(x, pos), atol=1e-4)
    assert np.allclose(loop[0, :5], x[0, 10:15], atol=1e-5)


# ----------------------------------------------------------------------------- whole products
@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """Small synthetic products, written once per mode when a test asks for them."""
    pytest.importorskip("numba", reason="end-to-end tests need numba: uv sync --extra fast")
    from sarfocus.demo import write_demo_product
    root, sizes = tmp_path_factory.mktemp("ws"), {"IW": (400, 8000), "EW": (300, 6000), "WV": (700, 12000)}

    def get(mode, pols=("vv",)):
        safe = root / "data" / f"S1X_{mode}_TEST_RAW.SAFE"
        if not safe.exists():
            n_valid, n = sizes[mode]
            write_demo_product(safe, mode, bursts=2 if mode != "WV" else 1, n_valid=n_valid, n_scatterers=n, pols=pols,
                               burst_scale=0.8 if mode == "WV" else 1.0)
        return safe
    return get


def check_targets(safe, slcs, tol_lines=0.6, tol_cols=0.6):
    """Every bright point of the scene is where it should be. Returns how many were checked."""
    n = 0
    for r, t, _ in json.loads((safe / "targets.json").read_text()):
        for s in slcs.values():
            m = s.meta
            i, j = (t - m["azimuth_time_s"]) * m["prf_hz"], (r - m["r_first_m"]) / m["range_pixel_m"]
            if 12 < i < s.shape[0] - 12 and 12 < j < s.shape[1] - 12:
                w = np.abs(s.data[round(i) - 10:round(i) + 11, round(j) - 10:round(j) + 11])
                k = np.unravel_index(np.argmax(w), w.shape)
                assert abs(k[0] - 10 + round(i) - i) < tol_lines and abs(k[1] - 10 + round(j) - j) < tol_cols, s
                assert w.max() > 30 * np.median(np.abs(s.data))
                n += 1
    return n


def test_iw_product_with_two_polarisations(demo, tmp_path):
    from sarfocus.pipeline import caption, decode_product, focus_product
    safe = demo("IW", ("vv", "vh"))
    l0 = Level0Product(safe).open("vv")
    assert l0.mode == "IW" and [b.swath for b in l0.bursts()] == ["IW1", "IW2", "IW3"] * 2
    slcs = focus_product(safe, out_dir=tmp_path, bursts=2)
    assert set(slcs) == {f"{p}_iw{i}" for p in ("vv", "vh") for i in (1, 2, 3)}
    assert check_targets(safe, slcs) >= 12
    s = slcs["vv_iw2"]
    assert s.meta["mode"] == "IW" and s.meta["swath"] == "IW2" and len(s.meta["bursts"]) == 2
    assert 13 < s.meta["azimuth_pixel_m"] < 15 and np.all(np.any(s.data != 0, axis=1))     # no empty line
    # the lines of the sub-swaths are on the same grid
    d = (s.meta["azimuth_time_s"] - slcs["vv_iw1"].meta["azimuth_time_s"]) * s.meta["prf_hz"]
    assert d == pytest.approx(round(d), abs=1e-3)
    back = SLC.load(tmp_path / "slc_vv_iw2.npz")
    assert np.array_equal(back.data, s.data) and back.meta["bursts"] == s.meta["bursts"]
    figs = sorted(p.name for p in (tmp_path / "figures").iterdir())
    for start in ("focus_0_scan", "focus_1", "focus_2", "focus_3_steering", "focus_4_unfolding", "focus_5", "focus_6",
                  "focus_7_stitching_vv", "focus_8_merged_vh", "focus_9_dual_pol"):
        assert any(f.startswith(start) for f in figs), start
    assert all(caption(f) != f for f in figs)                             # every figure has its caption
    raw = decode_product(safe, pol="vv", swath="iw3", fig_dir=tmp_path / "l0")
    assert raw.decode_errors == 0 and raw.data.shape[0] == l0.bursts()[2].n_echoes
    assert (tmp_path / "l0" / "l0_0_bursts.png").exists()


def test_offset_of_the_receiver_is_removed_from_a_product(demo, monkeypatch):
    """The same burst, with and without a constant added to its samples: same result."""
    l0 = Level0Product(demo("IW", ("vv", "vh"))).open("vv")
    burst = l0.bursts()[0]
    _, want, _ = read_burst(l0, burst)
    read = type(l0).read_echoes

    def with_offset(self, *a, **k):
        raw = read(self, *a, **k)
        raw.data = raw.data + np.complex64(3 + 4j)
        return raw

    monkeypatch.setattr(type(l0), "read_echoes", with_offset)
    raw, got, _ = read_burst(l0, burst)
    assert abs(raw.extra["offset"] - (3 + 4j)) < 0.2
    assert np.abs(got - want).max() < 1e-3 * np.abs(want).max()


def test_ew_product_some_swaths_from_the_command_line(demo, capsys):
    safe = demo("EW")
    ws = ["--workspace", str(safe.parents[1])]
    assert cli.main(ws + ["info", safe.name]) == 0
    assert "mode EW" in (text := capsys.readouterr().out) and "EW5: 2 bursts" in text
    assert cli.main(ws + ["focus", safe.name, "--swaths", "ew1,ew4", "--bursts", "2", "--no-plots"]) == 0
    files = sorted((safe.parents[1] / "outputs" / safe.stem).glob("slc_*.npz"))
    assert [f.name for f in files] == ["slc_vv_ew1.npz", "slc_vv_ew4.npz"]
    assert check_targets(safe, {f.stem: SLC.load(f) for f in files}) >= 4
    assert cli.main(ws + ["focus", safe.name, "--swaths", "iw1"]) == 1     # not in this product


def test_wave_product(demo, tmp_path):
    from sarfocus.pipeline import focus_product
    from sarfocus.wave import swell_spectrum
    safe = demo("WV")
    slcs = focus_product(safe, out_dir=tmp_path, bursts=1)
    assert set(slcs) == {"vv_wv1_000", "vv_wv2_000"} and check_targets(safe, slcs, 1.1) == 2
    a, b = slcs["vv_wv1_000"], slcs["vv_wv2_000"]
    assert a.meta["incidence_deg"][0] < 30 < b.meta["incidence_deg"][0]
    # the swell put in the scene: 600 m, 35 deg from the range direction
    *_, wavelength, direction = swell_spectrum(a)
    assert wavelength == pytest.approx(600, rel=0.12) and direction == pytest.approx(35, abs=10)
    assert {"focus_0_leapfrog.png", "focus_9_vignettes_vv.png"} <= {p.name for p in (tmp_path / "figures").iterdir()}
