"""Raw echoes of a simulated ground, for the tests that go through the whole chain."""

import numpy as np

from sarfocus.demo import LAM, simulate_burst
from sarfocus.level0.constants import C_LIGHT, DELTA_T_SUPPL, F_REF
from sarfocus.level0.encode import build_packet, encode_fdbaq
from sarfocus.level0.packets import parse_headers
from sarfocus.level0.reader import replica_chirp
from sarfocus.modes import MODES
from sarfocus.stripmap.orbit import Orbit, effective_velocity
from sarfocus.stripmap.simulate import _pvt_words
from sarfocus.tops.steering import steering_doppler_rate


def write_raw(folder, pvt, scat, starts, n_az, n_valid, r_near, fdc, seed, swath=None):
    """A Level-0 product: the echoes of `scat` = (distance, packet time, complex amplitude).
    starts: packet time of the first echo of each burst. swath: "IW1"..., None = Stripmap."""
    orb = Orbit.from_pvt(pvt)
    sub = MODES[swath[:2]].swath(swath) if swath else None
    pri = round(F_REF / (sub.prf if sub else 1900)) / F_REF
    rank = int((2 * r_near / C_LIGHT - DELTA_T_SUPPL) // pri)
    kw = dict(pri_s=pri, swst_s=round((2 * r_near / C_LIGHT - DELTA_T_SUPPL - rank * pri) * F_REF) / F_REF, rank=rank,
              txpl_s=round(8e-6 * F_REF) / F_REF, polarisation=1)
    kw |= dict(txprr_hz_per_s=sub.bandwidth_mhz * 1e6 / 8e-6, rgdec=sub.rgdec, ecc=8, swath=9 + int(swath[-1])) if sub else \
        dict(txprr_hz_per_s=59.4e6 / 8e-6, rgdec=4, ecc=1)
    h = parse_headers(np.frombuffer(build_packet(b"\0" * 8, 2, **kw), np.uint8), np.array([0]))
    r_first, fs, rep = float(h["near_range_m"][0]), float(h["fs_hz"][0]), replica_chirp(h, 0)
    n_valid += (n_valid + rep.size) % 2
    r, tz, amp = scat(orb, rank * pri)
    folder.mkdir(parents=True)
    count = 0
    with open(folder / f"s1x-{(swath or 's3')[:2].lower()}-raw-s-hh-test.dat", "wb") as f:
        for ib, t0 in enumerate(starts):
            t = t0 + np.arange(n_az) * pri
            geo = effective_velocity(orb, t[n_az // 2], np.linspace(r_first, r_first + n_valid * C_LIGHT / 2 / fs, 5),
                                     **({"half_aperture_s": 1.6} if sub else {}))
            ks = steering_doppler_rate(sub.steering_deg_s, geo.v_sat, LAM) if sub else 0.0
            # the simulator wants real amplitudes: the real and the imaginary parts, one after the other
            raw = sum(k * simulate_burst((r, tz, part), t, r_first, fs, n_valid, rep, geo.v_eff_at, ks, fdc, seed=seed + i + 10 * ib, noise=0.05)
                      for i, (k, part) in enumerate(((1, amp.real), (1j, amp.imag))))
            raw *= 25 / np.std(raw)
            for i, line in enumerate(raw):
                ud, nq, *_ = encode_fdbaq(line, brc=4)
                pk = bytearray(build_packet(ud, nq, count=count, time_s=t[i], **kw))
                if count % 64 == 0:
                    words = _pvt_words(t[i], orb.position(t[i])[0], orb.velocity(t[i])[0])
                pk[26] = count % 64 + 1
                pk[27:29] = int(words[count % 64]).to_bytes(2, "big")
                f.write(bytes(pk))
                count += 1
    return folder
