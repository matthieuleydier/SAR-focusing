"""`sarfocus compare`: right on a correct image, and able to see the classic faults."""

import json
import os
import urllib.parse

import numpy as np
import pytest

pytest.importorskip("numba")

from sarfocus.catalog import cdse  # noqa: E402
from sarfocus.cli import main  # noqa: E402
from sarfocus.pipeline import focus_product  # noqa: E402
from sarfocus.slc import SLC  # noqa: E402
from sarfocus.validate import EsaSLC, compare_product, esa, simulate  # noqa: E402
from sarfocus.workspace import Workspace  # noqa: E402

RAW = "S1C_S1_RAW__0SDH_20261219T121033_20261219T121101_010843_015B5A_CB4D.SAFE"


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    d = tmp_path_factory.mktemp("pair")
    raw, ref = simulate.write_pair(d)
    return raw, ref, focus_product(raw, plots=False)["hh"]


def grades(report):
    return {c["question"]: c["grade"] for c in report["checks"]}


def test_a_correct_image_passes_every_check(pair, tmp_path):
    raw, ref, slc = pair
    r = compare_product(slc, ref, raw_safe=raw, out_dir=tmp_path)
    assert r["verdict"] == "ok" and len(r["checks"]) == 10
    assert r["time_shift_ms"] == pytest.approx(r["time_convention_ms"], abs=0.01) and r["time_convention_ms"] > 2.5
    assert abs(r["range_shift_m"]) < 0.05
    assert r["coherence"] > 0.98 * r["coherence_best"]
    assert np.abs(r["vr_error_m_s"]).max() < 0.3
    assert len(list((tmp_path / "figures").glob("compare_*_hh.png"))) == 7
    assert json.loads((tmp_path / "compare_hh.json").read_text())["verdict"] == "ok"


@pytest.mark.parametrize("dv", [-6.0, 8.0])
def test_a_wrong_velocity_is_measured(pair, dv):
    r = compare_product(simulate.wrong_velocity(pair[2], dv), pair[1])
    assert np.median(r["vr_error_m_s"]) == pytest.approx(dv, abs=0.4)
    assert grades(r)["Focus (Vr)"] != "ok"
    assert r["coherence"] < 0.98 * r["coherence_best"]           # 0.99 when the velocity is right


def test_wrong_times_and_ranges_are_measured(pair):
    slc = SLC(pair[2].data, dict(pair[2].meta))
    slc.meta["azimuth_time_s"] += 0.3                         # ~570 lines: beyond the first search window
    slc.meta["r_first_m"] += 143.0
    r = compare_product(slc, pair[1])
    assert r["time_shift_ms"] - r["time_convention_ms"] == pytest.approx(300, abs=0.02)
    assert r["range_shift_m"] == pytest.approx(143, abs=0.05)
    g = grades(r)
    assert g["Position, azimuth"] == g["Position, range"] == "bad" and g["Focus (Vr)"] == "ok"
    assert "DELTA_T_SUPPL" in r["notes"][0]


def test_lost_echoes_are_seen(pair):
    g = grades(compare_product(simulate.lost_echoes(pair[2], 3), pair[1]))
    assert g["Distortion"] != "ok" and g["Coherence"] != "ok"


def test_another_image_is_refused(pair):
    noise = np.random.default_rng(0).standard_normal((*pair[2].shape, 2)).astype(np.float32).view(np.complex64)[..., 0]
    with pytest.raises(ValueError, match="do not match"):
        compare_product(SLC(noise, dict(pair[2].meta)), pair[1])


def test_tiff_window_and_errors(pair, tmp_path):
    ref = EsaSLC.open(pair[1], "hh")
    whole = ref.data[:]
    assert whole.shape == ref.shape and np.array_equal(ref.data[10:20, 5:9], whole[10:20, 5:9])
    img = (np.arange(12).reshape(3, 4) - 5) * (1 - 2j)
    simulate.write_tiff(tmp_path / "a.tiff", img)
    assert np.array_equal(esa.ComplexTiff(tmp_path / "a.tiff")[:], img)
    (tmp_path / "b.tiff").write_bytes((tmp_path / "a.tiff").read_bytes()[:-8])
    with pytest.raises(ValueError, match="truncated"):
        esa.ComplexTiff(tmp_path / "b.tiff")


def test_utc_and_gps_times():
    # GPS week 2345, day 0 = 2024-12-15 00:00:00 GPS = 18 s earlier in UTC
    assert esa.utc_to_gps("2024-12-14T23:59:42.000000") == 2345 * 604800
    assert esa.gps_to_utc(2345 * 604800 + 0.5) == "2024-12-14T23:59:42.500000"


def slc_name(start, stop, take="015B5A", pol="DH"):
    return f"S1C_S1_SLC__1S{pol}_20261219T{start}_20261219T{stop}_010843_{take}_ABCD.SAFE"


def test_which_slc_goes_with_the_raw_data():
    a, b = slc_name("121034", "121100"), slc_name("121059", "121125")
    names = [a, b, slc_name("121034", "121100", take="015B5B"), RAW]
    t = esa.utc_to_gps("2026-12-19T12:11:10")
    assert esa.best_match(RAW, names) == a                    # the longest overlap
    assert esa.best_match(RAW, names, t) == b                 # the one that contains our image
    assert esa.best_match(RAW, names, t + 60) is None


def test_compare_command_finds_the_slc_and_says_how_to_get_it(tmp_path, monkeypatch, capsys):
    ws = Workspace(tmp_path)
    (ws.data / RAW).mkdir(parents=True)
    assert main(["--workspace", str(tmp_path), "compare"]) == 1
    assert f"focus {RAW}` first" in capsys.readouterr().out
    meta = {"polarisation": "hh", "azimuth_time_s": esa.utc_to_gps("2026-12-19T12:10:40"), "prf_hz": 1900.0, "mode": "SM"}
    SLC(np.zeros((8, 8), np.complex64), meta).save(ws.output_dir(ws.data / RAW) / "slc_hh.npz")
    asked = []

    def catalogue(url, timeout=60):
        asked.append(urllib.parse.unquote(url))
        return {"value": [{"Id": "1", "Name": slc_name("121034", "121100"), "ContentLength": 4e9}]}
    monkeypatch.setattr(cdse, "_get_json", catalogue)
    assert main(["--workspace", str(tmp_path), "compare"]) == 1
    text = capsys.readouterr().out
    assert "4.0 GB" in text and "--download" in text
    assert "S1C_S1_SLC_" in asked[0] and "_010843_015B5A_" in asked[0]
    # once ESA's SLC is in data/, the other commands still pick the raw product
    (ws.data / slc_name("121034", "121100")).mkdir()
    assert ws.find_product().name == RAW


def test_compare_skips_a_newer_product_of_another_mode(tmp_path, capsys):
    ws = Workspace(tmp_path)
    ew = "S1A_EW_RAW__0SDH_20150107T054342_20150107T054450_004061_004E75_F21D.SAFE"
    (ws.data / ew).mkdir(parents=True)
    assert main(["--workspace", str(tmp_path), "compare"]) == 1
    assert "no Stripmap product" in capsys.readouterr().out
    (ws.data / RAW).mkdir()
    os.utime(ws.data / RAW, (1, 1))                            # older than the EW one
    assert main(["--workspace", str(tmp_path), "compare"]) == 1
    assert f"product: {RAW}" in capsys.readouterr().out
    SLC(np.zeros((8, 8), np.complex64), {"polarisation": "hh", "mode": "EW"}).save(ws.output_dir(ws.data / ew) / "slc_hh_ew1.npz")
    assert main(["--workspace", str(tmp_path), "compare", ew]) == 1
    assert "is EW: only Stripmap" in capsys.readouterr().out


def test_the_delay_inside_the_instrument(pair, tmp_path):
    """Removed from the ranges when the file comes from a known satellite, and the comparison says
    how much of a range error it explains."""
    from sarfocus.level0 import Level0File
    from sarfocus.level0.constants import C_LIGHT, INTERNAL_DELAY_S
    dat = next(pair[0].glob("*.dat"))
    (tmp_path / dat.name.replace("s1x", "s1c")).symlink_to(dat)
    x, c = Level0File(dat), Level0File(tmp_path / dat.name.replace("s1x", "s1c"))
    assert x.internal_delay_s == pair[2].meta["internal_delay_s"] == 0
    d = INTERNAL_DELAY_S["S1C"] * C_LIGHT / 2
    assert d == pytest.approx(64.56, abs=0.02)
    assert np.allclose(x.headers["near_range_m"] - c.headers["near_range_m"], d)

    ref = EsaSLC.open(pair[1], "hh")
    ref.info["internal_delay_s"] = INTERNAL_DELAY_S["S1C"]          # ESA removed it, "we" forgot it
    slc = SLC(pair[2].data, dict(pair[2].meta, r_first_m=pair[2].meta["r_first_m"] + d))
    r = compare_product(slc, ref)
    assert r["range_shift_m"] == pytest.approx(d, abs=0.05) and grades(r)["Position, range"] == "bad"
    assert "explains +64.56 m" in r["notes"][0]
    slc.meta["r_first_m"] -= 2.34                                   # what remained on the first real image
    r = compare_product(slc, ref)
    assert r["notes"][1].startswith("-2.3") and "SWST bias" in r["notes"][1]
