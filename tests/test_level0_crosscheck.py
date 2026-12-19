"""Compare our decoder with an independent one (sentinel1decoder, R. Hall).

Runs only with `uv sync --group crosscheck`. Uses synthetic packets, and also
the first real product found in data/ if there is one:

    uv run pytest tests/test_level0_crosscheck.py -v
"""

from pathlib import Path

import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore", module="sentinel1decoder")

s1d = pytest.importorskip("sentinel1decoder")

from sarfocus.level0 import Level0File, find_measurement_files  # noqa: E402

from l0_synth import random_fdbaq_packet  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
REAL = sorted(DATA.glob("*.SAFE"))


def _compare(path, n_echoes):
    ours = Level0File(path)
    echoes = ours.echo_indices()[:n_echoes]
    ref = s1d.Level0Decoder(str(path))
    meta = ref.decode_metadata()
    assert len(meta) == len(ours)
    h = ours.headers
    for mine_key, ref_key in [("pri_s", "PRI"), ("swst_s", "SWST"), ("swl_s", "SWL"),
                              ("chirp_rate", "Tx Ramp Rate"), ("chirp_start_freq", "Tx Pulse Start Frequency"),
                              ("pulse_length", "Tx Pulse Length"), ("rx_gain_db", "Rx Gain"),
                              ("rank", "Rank"), ("swath_number", "Swath Number"),
                              ("number_of_quads", "Number of Quads"), ("pri_count", "PRI Count")]:
        np.testing.assert_allclose(h[mine_key], meta[ref_key].astype(float), rtol=1e-9, err_msg=mine_key)
    np.testing.assert_array_equal(h["signal_type"], [v.value for v in meta["Signal Type"]])
    sel = meta.iloc[echoes]
    theirs = ref.decode_packets(sel)
    mine = ours.decode(echoes)[:, : theirs.shape[1]]
    np.testing.assert_allclose(mine, theirs, rtol=1e-5, atol=1e-5)


def test_crosscheck_synthetic(tmp_path):
    rng = np.random.default_rng(1)
    pk = [random_fdbaq_packet(700, rng, swath_number=1, coarse_time=1, fine_time=k)[0] for k in range(4)]
    path = tmp_path / "s1c-s1-raw-s-hh-synthetic.dat"
    path.write_bytes(b"".join(pk))
    _compare(path, 4)


@pytest.mark.skipif(not REAL, reason="no .SAFE product in data/")
@pytest.mark.parametrize("pol", ["hh", "hv", "vv", "vh"])
def test_crosscheck_real_product(pol):
    files = find_measurement_files(REAL[0])
    if pol not in files:
        pytest.skip(f"no {pol} channel")
    _compare(files[pol], 50)
