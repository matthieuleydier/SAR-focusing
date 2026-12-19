"""The SLC object: what later features (interferograms, segmentation) build on."""

import numpy as np
import pytest

from sarfocus.slc import SLC


def test_slc_multilook_and_crop():
    rng = np.random.default_rng(0)
    d = (rng.standard_normal((40, 30)) + 1j * rng.standard_normal((40, 30))).astype(np.complex64)
    s = SLC(d, {"r_first_m": 850e3, "range_pixel_m": 2.0, "azimuth_pixel_m": 4.0, "prf_hz": 1700.0,
                "azimuth_time_s": 10.0, "polarisation": "hh"})
    ml = s.multilook(4, 2)
    assert ml.shape == (10, 15) and ml.meta["looks"] == [4, 2] and ml.meta["azimuth_pixel_m"] == 16
    assert np.allclose(ml.intensity()[0, 0], np.mean(np.abs(d[:4, :2]) ** 2), rtol=1e-5)
    c = s.crop((10, 20), (5, 15))
    assert c.shape == (10, 10) and c.meta["r_first_m"] == 850e3 + 10 and c.meta["first_echo"] == 10
    assert c.meta["azimuth_time_s"] == pytest.approx(10 + 10 / 1700)
    assert c.slant_ranges()[0] == 850e3 + 10


def test_slc_save_load(tmp_path):
    s = SLC(np.ones((4, 5), np.complex64), {"polarisation": "vv", "incidence_deg": [30.0, 40.0], "x": np.float32(2)})
    back = SLC.load(s.save(tmp_path / "a.npz"))
    assert back.meta == {"polarisation": "vv", "incidence_deg": [30.0, 40.0], "x": 2.0} and back.pol == "vv"
