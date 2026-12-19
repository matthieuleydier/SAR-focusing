import numpy as np
import pytest

from sarfocus.level0 import Level0File
from sarfocus.level0 import fdbaq
from sarfocus.level0.headers import extract_field, FIELDS, physical_values
from sarfocus.level0.tables import F_REF, HUFFMAN_CODES

from l0_synth import make_packet, random_fdbaq_packet, set_field


def test_huffman_trees_decode_every_code_word():
    for brc, codes in HUFFMAN_CODES.items():
        for value, word in enumerate(codes):
            node = 0
            for ch in word:
                node = fdbaq.TREES[brc, node, int(ch)]
            assert node == -(value + 1)


def test_reconstruction_simple_vs_normal():
    # BRC 0 at THIDX 0 is "simple": codes 0,1,2 then B = 3.0
    assert list(fdbaq.RECON[0, 0, :4]) == [0, 1, 2, 3.0]
    # BRC 0 at THIDX 4 is "normal": NRL * sigma factor 2.51
    assert fdbaq.RECON[0, 4, 0] == pytest.approx(0.3637 * 2.51, rel=1e-6)


def test_header_field_round_trip():
    h = np.zeros((1, 68), dtype=np.uint8)
    for name, (pos, n) in FIELDS.items():
        set_field(h[0], pos, n, (1 << n) - 1 if n < 4 else (0b1011 << (n - 4)) | 1)
    for name, (pos, n) in FIELDS.items():
        expected = (1 << n) - 1 if n < 4 else (0b1011 << (n - 4)) | 1
        assert extract_field(h, pos, n)[0] == expected, name


def test_physical_conversions():
    f = {k: np.array([0]) for k in FIELDS}
    f.update(txpl=np.array(int(40e-6 * F_REF)), pri=np.array(int(F_REF / 1700)),
             txprr=np.array([(1 << 15) | 1000]), range_decimation=np.array([4]),
             number_of_quads=np.array([100]))
    p = physical_values(f)
    assert p["pulse_length"] == pytest.approx(40e-6, abs=1 / F_REF)
    assert p["prf"] == pytest.approx(1700, rel=1e-4)
    assert p["chirp_rate"] > 0                       # top bit set = positive
    assert p["range_sampling_rate"] == pytest.approx(4 / 9 * 4 * F_REF)
    assert p["n_samples"][0] == 200


@pytest.mark.parametrize("nq", [1, 128, 300, 1000])
def test_fdbaq_decode_matches_encoder(nq):
    rng = np.random.default_rng(nq)
    packet, mags, signs, brc, thidx = random_fdbaq_packet(nq, rng)
    data = np.frombuffer(packet[68:], dtype=np.uint8)
    out = np.zeros(2 * nq, np.complex64)
    nb = len(brc)
    brc_out, th_out = np.zeros(nb, np.uint8), np.zeros(nb, np.uint8)
    used = fdbaq.decode_fdbaq_user_data(data, nq, fdbaq.TREES, fdbaq.RECON, out, brc_out, th_out)
    assert used > 0
    assert (brc_out == brc).all() and (th_out == thidx).all()
    blk = np.arange(nq) // 128
    val = fdbaq.RECON[brc[blk], thidx[blk]]          # (nq, 16)
    expect = np.where(signs, -1, 1) * np.take_along_axis(val[None], mags[..., None], 2)[..., 0]
    assert np.allclose(out.real[0::2], expect[0]) and np.allclose(out.real[1::2], expect[1])
    assert np.allclose(out.imag[0::2], expect[2]) and np.allclose(out.imag[1::2], expect[3])


def test_level0file_on_synthetic_file(tmp_path):
    rng = np.random.default_rng(0)
    packets, truth = [], []
    for k in range(6):
        sig = 0 if k > 0 else 8                      # first packet is a calibration pulse
        pkt, mags, *_ = random_fdbaq_packet(250, rng, signal_type=sig, swath_number=1,
                                            coarse_time=1000, fine_time=k * 100)
        packets.append(pkt)
        truth.append(mags)
    path = tmp_path / "s1c-s1-raw-s-hh-test.dat"
    path.write_bytes(b"".join(packets))
    l0 = Level0File(path)
    assert len(l0) == 6
    assert list(l0.echo_indices()) == [1, 2, 3, 4, 5]
    echoes, brc, thidx = l0.decode(with_block_info=True)
    assert echoes.shape == (5, 500) and brc.shape == (5, 2)
    assert np.isfinite(echoes).all() and np.abs(echoes).max() > 0
    assert "6 packets" in l0.summary()


def test_end_to_end_fake_product_range_compression(tmp_path):
    """Simulated echoes -> FDBAQ packets -> our decoder -> header chirp -> sharp peaks."""
    from l0_synth import fake_product
    from sarfocus.range_compression import range_compress_with_replica

    path = tmp_path / "s1c-s1-raw-s-hh-fake.dat"
    targets = fake_product(path, n_echoes=8)
    l0 = Level0File(path)
    h = l0.headers
    assert h["chirp_start_freq"][0] == pytest.approx(-h["chirp_rate"][0] * h["pulse_length"][0] / 2, rel=1e-3)
    echoes = l0.decode()
    rc = range_compress_with_replica(echoes, l0.chirp_replica())
    profile = np.abs(rc).mean(axis=0)
    for t in targets:                                # each target: a sharp, strong peak
        window = profile[t - 20: t + 21]
        assert abs(np.argmax(window) - 20) <= 1
        assert window.max() > 10 * np.median(profile)
