"""Level-0 decoder tests. No real product needed: we write packets with our
own FDBAQ encoder (whose output was also cross-checked once against the
independent `sentinel1decoder` package) and check that decoding gives them back."""

import numpy as np
import pytest

from sarfocus import RadarParams, range_doppler_algorithm
from sarfocus.level0 import Level0File, Level0Product, RawEchoes, encode, fdbaq, packets
from sarfocus.level0.constants import HUFFMAN_CODES, sampling_frequency
from sarfocus.simulate import simulate_point_targets


@pytest.mark.parametrize("brc", range(5))
def test_huffman_codes_are_complete_prefix_codes(brc):
    codes = HUFFMAN_CODES[brc]
    assert sum(2.0 ** -len(c) for c in codes) == pytest.approx(1.0)   # Kraft equality
    for a in codes:
        assert not any(b != a and b.startswith(a) for b in codes)


@pytest.mark.parametrize("scale", [0.4, 3.0, 25.0, 150.0])   # simple and normal reconstruction
def test_fdbaq_roundtrip_every_brc(scale):
    rng = np.random.default_rng(int(scale * 10))
    nq = 1000                                   # 8 blocks, the last one partial
    x = scale * (rng.standard_normal(2 * nq) + 1j * rng.standard_normal(2 * nq))
    brc = rng.integers(0, 5, 8)
    user, nq, expected, brc, thidx = encode.encode_fdbaq(x, brc)
    pkt = np.frombuffer(encode.build_packet(user, nq), np.uint8)
    dec = fdbaq.decode_packet(pkt, nq, 12)
    assert dec["bytes_used"] == dec["bytes_available"]
    np.testing.assert_array_equal(dec["brc"], brc)
    np.testing.assert_array_equal(dec["thidx"], thidx)
    np.testing.assert_allclose(dec["samples"], expected, atol=1e-3 * scale)
    # quantisation keeps the signal (weak blocks use integer levels: coarser)
    assert np.abs(np.vdot(dec["samples"], x)) / (np.linalg.norm(dec["samples"]) * np.linalg.norm(x)) > (0.75 if scale < 1 else 0.95)


def test_bypass_decoding():
    nq = 37
    rng = np.random.default_rng(0)
    vals = rng.integers(-511, 512, (4, nq))
    bits = encode._Bits()
    for ch in range(4):
        for v in vals[ch]:
            bits.put(int(v < 0) << 9 | abs(int(v)), 10)
        bits.align16()
    pkt = np.frombuffer(encode.build_packet(bits.tobytes(), nq, baq_mode=0), np.uint8)
    dec = fdbaq.decode_packet(pkt, nq, 0)
    np.testing.assert_array_equal(dec["samples"][0::2], vals[0] + 1j * vals[2])
    np.testing.assert_array_equal(dec["samples"][1::2], vals[1] + 1j * vals[3])


def test_headers_roundtrip():
    pkt = encode.build_packet(b"\0" * 8, 4, count=7, time_s=1.25e9 + 0.5, pri_s=1 / 1685.0,
                              swst_s=93e-6, txpl_s=41.7e-6, txprr_hz_per_s=1.08e12, rgdec=0,
                              rank=10, signal_type=1)
    buf = np.frombuffer(pkt * 3, np.uint8)
    off = packets.packet_offsets(buf)
    np.testing.assert_array_equal(off, [0, len(pkt), 2 * len(pkt)])
    h = packets.parse_headers(buf, off)
    assert h["sync_ok"].all()
    assert h["nq"][0] == 4 and h["rank"][0] == 10 and h["signal_type"][0] == 1
    assert h["space_packet_count"][0] == 7
    assert h["time_s"][0] == pytest.approx(1.25e9 + 0.5, abs=1e-4)
    assert h["prf_hz"][0] == pytest.approx(1685.0, rel=2e-5)   # PRI quantised to clock ticks
    assert h["swst_s"][0] == pytest.approx(93e-6, abs=3e-8)          # 1 clock tick = 27 ns
    assert h["txpl_s"][0] == pytest.approx(41.7e-6, abs=3e-8)
    assert h["txprr_hz_per_s"][0] == pytest.approx(1.08e12, rel=1e-3)
    assert h["txpsf_hz"][0] == pytest.approx(-1.08e12 * 41.7e-6 / 2, rel=1e-3)
    assert h["fs_hz"][0] == pytest.approx(sampling_frequency(0))


@pytest.fixture(scope="module")
def synthetic_file(tmp_path_factory):
    p = RadarParams(fs=sampling_frequency(6), n_range=512, n_azimuth=2048)
    raw = simulate_point_targets(p, [(0, 0, 1.0)], noise_db=-20)
    path = tmp_path_factory.mktemp("l0") / "s1c-s1-raw-s-hh-synthetic.dat"
    encode.write_synthetic_level0(path, raw, p, rgdec=6, n_noise=4)
    return path, p, raw


def test_read_echoes_skips_noise_and_matches_input(synthetic_file):
    path, p, raw = synthetic_file
    l0 = Level0File(path)
    assert len(l0) == p.n_azimuth + 4
    assert packets.is_echo(l0.headers).sum() == p.n_azimuth
    echoes = l0.read_echoes()
    assert echoes.decode_errors == 0
    assert echoes.data.shape == raw.shape
    c = np.abs(np.vdot(echoes.data, raw)) / (np.linalg.norm(echoes.data) * np.linalg.norm(raw))
    assert c > 0.99
    assert echoes.params.prf == pytest.approx(p.prf, rel=1e-4)
    assert echoes.params.r_near == pytest.approx(p.r_near, abs=10)    # SWST quantised to clock ticks


def test_decoded_synthetic_product_focuses(synthetic_file):
    """Closed loop: simulate -> encode to Level-0 -> decode -> RDA -> point at the right pixel."""
    path, p, _ = synthetic_file
    echoes = Level0File(path).read_echoes()
    q = echoes.params
    q.v_eff = p.v_eff                       # the headers don't know the velocity (orbit does)
    slc = range_doppler_algorithm(echoes.data.astype(complex), q)["slc"]
    ia, ir = np.unravel_index(np.argmax(np.abs(slc)), slc.shape)
    assert abs(ia - p.n_azimuth // 2) <= 1 and abs(ir - p.n_range // 2) <= 1
    assert np.abs(slc).max() > 50 * np.abs(echoes.data).max()


def test_product_and_save_load(synthetic_file, tmp_path):
    path, p, _ = synthetic_file
    prod = Level0Product(path.parent)
    assert prod.polarisations == ["hh"]
    echoes = prod.open("hh").read_echoes(first=100, count=50)
    echoes.save(tmp_path / "raw.npz")
    back = RawEchoes.load(tmp_path / "raw.npz")
    np.testing.assert_array_equal(back.data, echoes.data)
    assert back.params.fs == echoes.params.fs
