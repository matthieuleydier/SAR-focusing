"""The whole chain on a small synthetic .SAFE: decode -> focus -> SLC file -> SLC object."""

import numpy as np
import pytest

from sarfocus import cli
from sarfocus.pipeline import decode_product, focus_product, plot_slc_file
from sarfocus.slc import SLC
from sarfocus.stripmap.simulate import write_fake_product

# Encoding + decoding 2048 FDBAQ packets takes minutes in pure Python, seconds with numba.
pytest.importorskip("numba", reason="end-to-end tests need numba: uv sync --extra fast")


@pytest.fixture(scope="module")
def safe(tmp_path_factory):
    d = tmp_path_factory.mktemp("ws") / "data" / "S1X_TEST_RAW.SAFE"
    return write_fake_product(d, n_az=2048, n_rg=2048, n_clutter=8, pols=("hh",))


def test_focus_product_saves_slc_and_figures(safe, tmp_path):
    slcs = focus_product(safe, count=2048, out_dir=tmp_path, plots=True)
    s = slcs["hh"]
    assert s.data.dtype == np.complex64 and s.shape[0] > 500
    m = s.meta
    assert m["product"] == "S1X_TEST_RAW.SAFE" and m["polarisation"] == "hh"
    assert 100 < max(m["doppler_centroid_hz"]) < 140    # squinted by 120 Hz (sparse scene: the fit is rough)
    assert 3 < m["azimuth_pixel_m"] < 5 and 30 < m["incidence_deg"][0] < 40
    a = np.abs(s.data)
    assert a.max() > 50 * np.median(a)                             # bright points are focused
    figs = {p.name for p in (tmp_path / "figures").iterdir()}
    assert {"focus_1_orbit.png", "focus_4_pipeline.png", "focus_5_target_journey.png",
            "focus_7_slc_hh.png"} <= figs
    back = SLC.load(tmp_path / "slc_hh.npz")
    assert np.array_equal(back.data, s.data) and back.meta.keys() == m.keys()
    assert back.meta["prf_hz"] == m["prf_hz"]
    plot_slc_file(back, tmp_path / "ql.png")
    assert (tmp_path / "ql.png").stat().st_size > 10_000


def test_focus_without_plots_and_decode(safe, tmp_path):
    slcs = focus_product(safe, count=2048, out_dir=tmp_path, plots=False)
    assert (tmp_path / "slc_hh.npz").exists() and not (tmp_path / "figures").exists()
    raw = decode_product(safe, count=512, fig_dir=None, out_dir=tmp_path, plots=False)
    assert raw.data.shape[0] == 512 and list(tmp_path.glob("raw_hh_*_512.npz"))
    assert slcs["hh"].shape[1] == 2048 - 1001                      # range samples minus the replica length


def test_cli_info_and_focus(safe, capsys):
    ws = ["--workspace", str(safe.parents[1])]
    assert cli.main(ws + ["info"]) == 0
    assert "2048 imaging echoes" in capsys.readouterr().out
    assert cli.main(ws + ["-q", "focus", "--count", "2048", "--no-plots"]) == 0
    assert (safe.parents[1] / "outputs" / "S1X_TEST_RAW" / "slc_hh.npz").exists()
    assert cli.main(ws + ["focus", "--pols", "vv"]) == 1           # not in this product
