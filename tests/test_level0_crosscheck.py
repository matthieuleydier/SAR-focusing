"""Compare our decoder with an independent one (sentinel1decoder, R. Hall).

Runs only with `uv sync --group crosscheck` (skipped otherwise). Uses synthetic
packets, and also the first real product found in data/ if there is one:

    uv sync --extra fast --group crosscheck
    uv run pytest tests/test_level0_crosscheck.py -v
"""

import warnings
from pathlib import Path

import numpy as np
import pytest

warnings.filterwarnings("ignore", module="sentinel1decoder")
s1d = pytest.importorskip("sentinel1decoder")

from sarfocus.level0 import Level0File, Level0Product, encode  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
REAL = sorted(DATA.glob("*.SAFE"))

FIELDS = [("pri_s", "PRI"), ("swst_s", "SWST"), ("swl_s", "SWL"),
          ("txprr_hz_per_s", "Tx Ramp Rate"), ("txpsf_hz", "Tx Pulse Start Frequency"),
          ("txpl_s", "Tx Pulse Length"), ("rx_gain_db", "Rx Gain"), ("rank", "Rank"),
          ("swath_number", "Swath Number"), ("nq", "Number of Quads"), ("pri_count", "PRI Count")]


def _compare(path, n_echoes):
    ours = Level0File(path)
    ref = s1d.Level0Decoder(str(path))
    meta = ref.decode_metadata()
    assert len(meta) == len(ours)
    h = ours.headers
    for mine, theirs in FIELDS:
        np.testing.assert_allclose(h[mine], meta[theirs].astype(float), rtol=1e-9, err_msg=mine)
    st = [getattr(v, "value", v) for v in meta["Signal Type"]]
    np.testing.assert_array_equal(h["signal_type"], st)

    echoes = ours.read_echoes(first=0, count=n_echoes, align=False)
    theirs = ref.decode_packets(meta.iloc[echoes.packet_index])
    np.testing.assert_allclose(echoes.data[:, :theirs.shape[1]], theirs, rtol=1e-5, atol=1e-5)


def test_crosscheck_synthetic(tmp_path):
    rng = np.random.default_rng(1)
    nq = 700
    pk = []
    for k in range(4):
        x = rng.choice([0.5, 5, 40]) * (rng.standard_normal(2 * nq) + 1j * rng.standard_normal(2 * nq))
        user, *_ = encode.encode_fdbaq(x, rng.integers(0, 5, (nq + 127) // 128))
        pk.append(encode.build_packet(user, nq, count=k, time_s=1e9 + k / 1700))
    path = tmp_path / "s1c-s1-raw-s-hh-synthetic.dat"
    path.write_bytes(b"".join(pk))
    _compare(path, 4)


@pytest.mark.skipif(not REAL, reason="no .SAFE product in data/")
@pytest.mark.parametrize("pol", ["hh", "hv", "vv", "vh"])
def test_crosscheck_real_product(pol):
    product = Level0Product(REAL[0])
    if pol not in product.polarisations:
        pytest.skip(f"no {pol} channel")
    _compare(product.files[pol], 50)
