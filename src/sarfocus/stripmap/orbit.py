"""Step 1: where was the satellite, and how fast did the target "see" it move?

The headers carry the orbit, a little at a time: each packet has one 16-bit
"sub-commutated" word and its index 1..64. Gluing 64 consecutive words gives a
full record, refreshed about once per second:

    words  1-12   position X, Y, Z   (3 x float64, metres, Earth-fixed WGS84)
    words 13-18   velocity VX, VY, VZ (3 x float32, m/s)
    words 19-22   GPS time of this position
    words 23-41   attitude (quaternions, angular rates)
    words 42-64   housekeeping temperatures

From the orbit we compute what azimuth focusing needs: the *effective velocity*
Vr such that the range to a ground target follows the hyperbola

    R(eta)^2 = R0^2 + Vr^2 (eta - eta0)^2

Vr is not the satellite speed (~7.6 km/s) nor the ground speed (~6.8 km/s) but
roughly their geometric mean, and it changes slightly with range. We get it by
placing real targets on the Earth and fitting their range histories.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WGS84_A = 6378137.0
WGS84_B = 6356752.314245
WGS84_E2 = 1 - WGS84_B**2 / WGS84_A**2
OMEGA_EARTH = 7.2921151467e-5  # rad/s


# ----------------------------------------------------------------------------- decoding
def decode_pvt(headers: dict) -> dict:
    """Position/velocity/time records found in the sub-commutated words.

    Returns arrays t (GPS s), pos (n, 3) [m], vel (n, 3) [m/s], one row per
    complete 64-word cycle (duplicates removed)."""
    idx = np.asarray(headers["subcom_index"]).astype(int)
    word = np.asarray(headers["subcom_word"]).astype(np.uint16)
    starts = np.flatnonzero(idx == 1)
    recs = []
    for s in starts:
        if s + 22 > idx.size or not np.array_equal(idx[s:s + 22], np.arange(1, 23)):
            continue
        w = word[s:s + 22].astype(">u2").tobytes()
        pos = np.frombuffer(w[0:24], ">f8")
        vel = np.frombuffer(w[24:36], ">f4").astype(float)
        d = word[s + 18:s + 22].astype(float)
        t = d[0] * 2**24 + d[1] * 2**8 + d[2] * 2**-8 + d[3] * 2**-24
        recs.append((t, *pos, *vel))
    if not recs:
        raise ValueError("no complete orbit (PVT) record in these packets")
    r = np.unique(np.array(recs), axis=0)
    r = r[np.argsort(r[:, 0])]
    keep = np.concatenate([[True], np.diff(r[:, 0]) > 0])
    r = r[keep]
    return {"t": r[:, 0], "pos": r[:, 1:4], "vel": r[:, 4:7]}


def pvt_to_meta(pvt: dict) -> dict:
    """The records as plain lists: they travel with the SLC, to put it on a map later."""
    return {k: np.asarray(pvt[k]).tolist() for k in ("t", "pos", "vel")}


@dataclass
class Orbit:
    """Smooth orbit: a low-order polynomial in time through the PVT records."""
    t_ref: float
    coef: np.ndarray        # (deg + 1, 3) polynomial coefficients, highest first
    samples: dict

    @classmethod
    def from_pvt(cls, pvt: dict, degree: int = 5) -> "Orbit":
        t_ref = float(np.mean(pvt["t"]))
        dt = pvt["t"] - t_ref
        deg = int(min(degree, max(1, dt.size - 1)))
        # fit positions and velocities together: v is the derivative of p
        A_p = np.vander(dt, deg + 1)
        A_v = np.hstack([np.vander(dt, deg) * np.arange(deg, 0, -1), np.zeros((dt.size, 1))])
        A = np.vstack([A_p, A_v])
        coef = np.column_stack([np.linalg.lstsq(A, np.concatenate([pvt["pos"][:, k], pvt["vel"][:, k]]),
                                                rcond=None)[0] for k in range(3)])
        return cls(t_ref, coef, pvt)

    def position(self, t):
        t = np.atleast_1d(np.asarray(t, float)) - self.t_ref
        return np.column_stack([np.polyval(self.coef[:, k], t) for k in range(3)])

    def velocity(self, t):
        t = np.atleast_1d(np.asarray(t, float)) - self.t_ref
        d = np.polyder
        return np.column_stack([np.polyval(d(self.coef[:, k]), t) for k in range(3)])

    def acceleration(self, t):
        t = np.atleast_1d(np.asarray(t, float)) - self.t_ref
        d = np.polyder
        return np.column_stack([np.polyval(d(self.coef[:, k], 2), t) for k in range(3)])


def ecef_to_geodetic(p: np.ndarray):
    """(n, 3) ECEF -> latitude [deg], longitude [deg], height [m] (Bowring)."""
    x, y, z = np.asarray(p, float).T
    lon = np.arctan2(y, x)
    r = np.hypot(x, y)
    ep2 = (WGS84_A**2 - WGS84_B**2) / WGS84_B**2
    th = np.arctan2(z * WGS84_A, r * WGS84_B)
    lat = np.arctan2(z + ep2 * WGS84_B * np.sin(th) ** 3, r - WGS84_E2 * WGS84_A * np.cos(th) ** 3)
    n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
    h = r / np.cos(lat) - n
    return np.degrees(lat), np.degrees(lon), h


def usable_time(pvt: dict, t: float, log=None) -> float:
    """t if the orbit records cover it, else the middle of the records (with a warning)."""
    if pvt["t"][0] - 5 <= t <= pvt["t"][-1] + 5:
        return t
    if log:
        log.warning(f"  echo time {t:.1f} s is outside the PVT times {pvt['t'][0]:.1f}.."
                    f"{pvt['t'][-1]:.1f} s: using the middle of the orbit records instead")
    return float(np.mean(pvt["t"]))


# ----------------------------------------------------------------------------- geometry
def locate_target(ps, vs, slant_range, right_looking=True, height=0.0, iters=30):
    """Ground point P at distance `slant_range` from the satellite (ps, vs),
    in the zero-Doppler plane ((P - ps) . vs = 0), on the ellipsoid raised by
    `height`. Newton iterations on the 3 equations."""
    ps, vs = np.asarray(ps, float), np.asarray(vs, float)
    up = ps / np.linalg.norm(ps)
    side = np.cross(vs / np.linalg.norm(vs), up) * (1 if right_looking else -1)
    h_sat = np.linalg.norm(ps) - WGS84_A
    p = ps - h_sat * up + np.sqrt(max(slant_range**2 - h_sat**2, 1.0)) * side
    a2, b2 = (WGS84_A + height) ** 2, (WGS84_B + height) ** 2
    for _ in range(iters):
        d = p - ps
        f = np.array([d @ d - slant_range**2, d @ vs,
                      (p[0] ** 2 + p[1] ** 2) / a2 + p[2] ** 2 / b2 - 1])
        J = np.array([2 * d, vs, [2 * p[0] / a2, 2 * p[1] / a2, 2 * p[2] / b2]])
        step = np.linalg.solve(J, f)
        p = p - step
        if np.abs(step).max() < 1e-6:
            break
    return p


@dataclass
class Geometry:
    """Everything the focusing needs from the orbit, sampled across the swath."""
    slant_range: np.ndarray       # [m] sample points across the swath
    v_eff: np.ndarray             # [m/s] effective velocity at each range
    v_sat: float                  # [m/s] satellite speed
    v_ground: np.ndarray          # [m/s] speed of the beam footprint on the ground
    incidence_deg: np.ndarray     # local incidence angle
    look_deg: np.ndarray          # look angle from nadir
    targets: np.ndarray           # (n, 3) ECEF of the ground points
    lat: np.ndarray
    lon: np.ndarray
    history: dict                 # one range history and its hyperbola, for plotting

    def v_eff_at(self, r):
        return np.interp(r, self.slant_range, self.v_eff)


def effective_velocity(orbit: Orbit, t_mid: float, ranges, half_aperture_s: float = 0.4,
                       right_looking: bool = True) -> Geometry:
    """For each slant range: put a target on the ground at zero Doppler at t_mid,
    compute its true range history from the orbit, and fit the hyperbola."""
    ps, vs = orbit.position(t_mid)[0], orbit.velocity(t_mid)[0]
    eta = np.linspace(-half_aperture_s, half_aperture_s, 41)
    sat = orbit.position(t_mid + eta)
    v_eff, v_g, inc, look, tg = [], [], [], [], []
    hist = None
    for k, r0 in enumerate(np.asarray(ranges, float)):
        p = locate_target(ps, vs, r0, right_looking)
        R = np.linalg.norm(sat - p, axis=1)
        R0 = R.min()
        A = np.column_stack([np.ones_like(eta), eta**2])      # R^2 = R0^2 + Vr^2 eta^2
        c = np.linalg.lstsq(A, R**2, rcond=None)[0]
        v_eff.append(np.sqrt(c[1]))
        up_t = p / np.linalg.norm(p)
        los = (ps - p) / np.linalg.norm(ps - p)
        inc.append(np.degrees(np.arccos(los @ up_t)))
        look.append(np.degrees(np.arccos(los @ (ps / np.linalg.norm(ps)))))
        v_g.append(np.linalg.norm(vs) * np.linalg.norm(p) / np.linalg.norm(ps))
        tg.append(p)
        if k == len(ranges) // 2:
            hist = {"eta": eta, "R": R, "R_fit": np.sqrt(c[0] + c[1] * eta**2), "R0": r0,
                    "R_parabola": R0 + c[1] * eta**2 / (2 * R0)}
    tg = np.array(tg)
    lat, lon, _ = ecef_to_geodetic(tg)
    return Geometry(np.asarray(ranges, float), np.array(v_eff), float(np.linalg.norm(vs)),
                    np.array(v_g), np.array(inc), np.array(look), tg, lat, lon, hist)
