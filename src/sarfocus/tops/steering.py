"""TOPS step 3: the beam rotates, so the Doppler centroid runs away.

In a burst the antenna turns from backward to forward at k_psi (about 1.6 deg/s in
IW1). Looking forward by an angle psi means a Doppler of 2 Vs sin(psi) / lambda, so
the centre of the azimuth spectrum moves linearly with time:

    f_beam(eta) = f_dc + ks * eta        ks = 2 Vs k_psi / lambda      (eta = 0 at mid-burst)

For IW1 ks is about 7600 Hz/s: in 0.8 s the Doppler sweeps ~6000 Hz while the PRF is
only 1717 Hz. The spectrum is folded several times, that is the whole difficulty.

A target seen by this moving beam has its own Doppler slope ka = -2 Vr^2 / (lambda R),
about -2300 Hz/s. Both together give the slope of the Doppler centroid in the *focused*
image (what ESA calls kt), and by how much the illumination is shortened (alpha):

    alpha = 1 - ks / ka  (> 1)           kt = ks / alpha

alpha is also the loss of azimuth resolution and the gain in coverage of a burst.

The steering rate k_psi is not in the packets. We take the nominal value of the
sub-swath and *measure* it on the data as a check.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..modes import MODES


def steering_doppler_rate(steering_deg_s: float, v_sat: float, wavelength: float) -> float:
    """ks [Hz/s]"""
    return 2 * v_sat / wavelength * np.radians(steering_deg_s)


def fm_rate(slant_range, v_eff, wavelength):
    """ka [Hz/s] < 0: Doppler slope of a target passing under the radar."""
    return -2 * np.asarray(v_eff) ** 2 / (wavelength * np.asarray(slant_range))


def deramp(x: np.ndarray, t: np.ndarray, ks: float, f0: float = 0.0) -> np.ndarray:
    """Turn the rotating beam into a fixed one: remove the phase whose derivative is
    f0 + ks t. After that the azimuth spectrum no longer moves and fits in one PRF."""
    return x * np.exp(-1j * np.pi * (ks * t**2 + 2 * f0 * t)).astype(np.complex64)[:, None]


def balance_columns(x: np.ndarray) -> np.ndarray:
    """Give every range column the same power. Otherwise one very bright point imposes its own
    Doppler history (slope ka), when we want the average Doppler of the beam."""
    rms = np.sqrt(np.mean(np.abs(x) ** 2, axis=0, keepdims=True))
    return x / np.maximum(rms, 1e-12 + 1e-3 * np.median(rms))


def phase_step(x: np.ndarray) -> complex:
    """Average product of each pulse with the previous one. Its phase is 2 pi Doppler / PRF
    (see stripmap/doppler.py), its modulus says how reliable it is (0 for noise)."""
    return complex(np.mean(x[1:] * np.conj(x[:-1])))


@dataclass
class SteeringCheck:
    """Doppler against time inside a burst: what we see, what we expect."""
    t: np.ndarray                  # centre of each time block [s], 0 = mid-burst
    folded: np.ndarray             # Doppler measured directly: modulo PRF (a sawtooth)
    residual: np.ndarray           # Doppler left after removing the nominal ramp
    ks_nominal: float
    ks_measured: float
    fdc: float                     # Doppler centroid at mid-burst
    prf: float
    agreement: float = 1.0         # 1 = all the blocks are on the measured line, 0 = noise

    @property
    def error(self) -> float:
        """Relative difference between measured and nominal steering."""
        return self.ks_measured / self.ks_nominal - 1

    @property
    def unfolded(self) -> np.ndarray:
        return self.residual + self.ks_nominal * self.t


def measure_steering(rc: np.ndarray, t: np.ndarray, prf: float, ks: float, n_blocks: int = 16,
                     search: float = 0.4) -> SteeringCheck:
    """Measure the Doppler ramp of one range-compressed burst.

    In short blocks of pulses, the phase step between two pulses gives the Doppler modulo
    the PRF. We then look for the slope (within +-40 % of the nominal one) for which the
    phase steps of all the blocks agree: no unwrapping, so a noisy block does no harm."""
    edges = np.linspace(0, rc.shape[0], n_blocks + 1).astype(int)
    flat = deramp(rc, t, ks)
    tc = np.array([t[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])
    folded = np.array([phase_step(balance_columns(rc[a:b])) for a, b in zip(edges[:-1], edges[1:])])
    left = np.array([phase_step(balance_columns(flat[a:b])) for a, b in zip(edges[:-1], edges[1:])])
    slopes = np.linspace(-search, search, 2001) * abs(ks)
    total = np.exp(-2j * np.pi * np.outer(slopes, tc) / prf) @ left
    k = int(np.argmax(np.abs(total)))
    f0 = float(np.angle(total[k])) * prf / (2 * np.pi)         # Doppler ambiguity assumed 0 at mid-burst
    line = f0 + slopes[k] * tc
    residual = line + np.angle(left * np.exp(-2j * np.pi * line / prf)) * prf / (2 * np.pi)
    return SteeringCheck(tc, np.angle(folded) * prf / (2 * np.pi), residual, ks, ks + float(slopes[k]), f0, prf,
                         float(np.abs(total[k]) / np.sum(np.abs(left))))


def nominal_steering(swath: str) -> float:
    """Steering rate of a sub-swath [deg/s] ("IW1", "EW3"...)."""
    sub = MODES[swath[:2]].swath(swath)
    if sub is None or not sub.steering_deg_s:
        raise ValueError(f"no steering rate known for {swath}")
    return sub.steering_deg_s


def choose_ks(check: SteeringCheck, tolerance: float = 0.2) -> tuple[float, bool]:
    """Steering used for focusing: the nominal one, unless the data clearly shows another one
    (more than `tolerance` away, with all the blocks in agreement). Returns (ks, nominal used?).
    The measurement is only a check: it is off by several % when the scene is uneven (a coast
    in the beam looks like a change of pointing).
    A small error is harmless: ks only says where the beam points, the focusing phase itself
    comes from the orbit."""
    clear = check.agreement > 0.9
    if abs(check.error) <= tolerance or not clear:
        return check.ks_nominal, True
    return check.ks_measured, False
