import numpy as np
import pytest

from sarfocus import RadarParams, range_doppler_algorithm
from sarfocus.simulate import simulate_point_targets


@pytest.fixture(scope="module")
def focused():
    p = RadarParams(n_range=512, n_azimuth=2048)
    raw = simulate_point_targets(p, [(0, 0, 1.0)])
    return p, range_doppler_algorithm(raw, p)


def test_range_compression_peak_at_target_range(focused):
    p, steps = focused
    rc = steps["range_compressed"]
    centre_line = np.abs(rc[p.n_azimuth // 2])
    assert abs(np.argmax(centre_line) - p.n_range // 2) <= 1


def test_target_focused_at_expected_pixel(focused):
    p, steps = focused
    ia, ir = np.unravel_index(np.argmax(np.abs(steps["slc"])), steps["slc"].shape)
    assert abs(ia - p.n_azimuth // 2) <= 1
    assert abs(ir - p.n_range // 2) <= 1


def test_focusing_gain(focused):
    """Focusing piles the energy of the whole aperture into one pixel."""
    p, steps = focused
    gain_raw = np.abs(steps["raw"]).max()
    gain_slc = np.abs(steps["slc"]).max()
    assert gain_slc > 50 * gain_raw


def test_azimuth_resolution_close_to_theory(focused):
    p, steps = focused
    slc = steps["slc"]
    ia, ir = np.unravel_index(np.argmax(np.abs(slc)), slc.shape)
    cut = np.abs(slc[:, ir]) ** 2
    cut /= cut.max()
    width_px = np.sum(cut > 0.5)  # crude -3 dB width in pixels
    width_m = width_px * p.v_eff / p.prf
    assert width_m < 3 * p.azimuth_resolution
