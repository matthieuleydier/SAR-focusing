"""Raw-data simulator for point targets.

While we learn, real Level-0 data is replaced by synthetic echoes whose answer
we know exactly. A point target at closest-approach range R0 and azimuth time
eta0 produces, after demodulation to baseband:

    s(tau, eta) = w_r(tau - 2R/c) * w_a(eta) * exp(j*pi*Kr*(tau - 2R/c)^2)
                  * exp(-j*4*pi*fc*R/c),        R = R(eta) = sqrt(R0^2 + Vr^2 (eta-eta0)^2)

- the first exponential is the range chirp, delayed by the two-way travel time
- the second one is the azimuth phase history: it is what azimuth focusing uses
- R(eta) is a hyperbola: this is the range cell migration (RCM)
"""

import numpy as np

from .params import C, RadarParams


def chirp(p: RadarParams, t: np.ndarray) -> np.ndarray:
    """Baseband linear FM pulse exp(j pi Kr t^2) on |t| <= Tp/2."""
    return np.where(np.abs(t) <= p.pulse_length / 2, np.exp(1j * np.pi * p.chirp_rate * t**2), 0)


def replica(p: RadarParams) -> np.ndarray:
    """The transmitted chirp sampled at fs, length n_range, centred on sample 0
    (circularly), ready to be used as a matched filter."""
    t = (np.arange(p.n_range) - p.n_range // 2) / p.fs
    return np.fft.ifftshift(chirp(p, t))


def simulate_point_targets(p: RadarParams, targets, noise_db: float | None = None, seed: int = 0):
    """Simulate raw echoes.

    targets: iterable of (range_offset_m, azimuth_offset_m, amplitude), offsets
             measured from the scene centre.
    Returns a complex array of shape (n_azimuth, n_range): rows = pulses (slow time),
    columns = range samples (fast time).
    """
    tau = 2 * p.range_axis() / C            # fast time of each range sample
    eta = p.azimuth_time_axis()             # slow time of each pulse
    raw = np.zeros((p.n_azimuth, p.n_range), complex)
    half_aperture = p.synthetic_aperture / 2
    for dr, dx, amp in targets:
        r0 = p.r_center + dr
        x = p.v_eff * eta - dx                         # along-track distance to target
        R = np.sqrt(r0**2 + x**2)[:, None]             # (n_az, 1) range history
        lit = (np.abs(x) <= r0 * p.beamwidth / 2)[:, None]  # inside the beam?
        delay = tau[None, :] - 2 * R / C
        raw += amp * lit * chirp(p, delay) * np.exp(-4j * np.pi * p.fc * R / C)
    if noise_db is not None:
        rng = np.random.default_rng(seed)
        sigma = 10 ** (noise_db / 20) / np.sqrt(2)
        raw += sigma * (rng.standard_normal(raw.shape) + 1j * rng.standard_normal(raw.shape))
    return raw
