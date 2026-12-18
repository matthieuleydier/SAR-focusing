"""Radar and geometry parameters.

Defaults are Sentinel-1-like (C-band, ~7 km/s platform, ~850 km slant range),
but scaled down in bandwidth/sampling so simulations stay small and fast.
When we read a real Level-0 product these values will be filled from the packet
headers and the orbit annotation instead.
"""

from dataclasses import dataclass

C = 299_792_458.0  # speed of light [m/s]


@dataclass
class RadarParams:
    fc: float = 5.405e9          # carrier frequency [Hz] (Sentinel-1 C-band)
    bandwidth: float = 30e6      # chirp bandwidth B [Hz]
    pulse_length: float = 10e-6  # chirp duration Tp [s]
    fs: float = 40e6             # range sampling frequency [Hz]
    prf: float = 1700.0          # pulse repetition frequency [Hz]
    v_eff: float = 7000.0        # effective radar velocity Vr [m/s]
    antenna_length: float = 12.3 # azimuth antenna length La [m]
    r_center: float = 850e3      # slant range of the scene centre [m]
    n_range: int = 1024          # range samples per echo
    n_azimuth: int = 2048        # number of echoes (pulses)

    # ---- derived quantities (read-only properties, handy for explanations) ----
    @property
    def wavelength(self) -> float:
        return C / self.fc

    @property
    def chirp_rate(self) -> float:
        """Kr = B / Tp [Hz/s]."""
        return self.bandwidth / self.pulse_length

    @property
    def range_pixel(self) -> float:
        """Slant-range sample spacing c / (2 fs) [m]."""
        return C / (2 * self.fs)

    @property
    def range_resolution(self) -> float:
        """Theoretical slant-range resolution c / (2 B) [m]."""
        return C / (2 * self.bandwidth)

    @property
    def azimuth_resolution(self) -> float:
        """Theoretical stripmap azimuth resolution La / 2 [m]."""
        return self.antenna_length / 2

    @property
    def beamwidth(self) -> float:
        """Azimuth 3 dB beamwidth ~ lambda / La [rad]."""
        return self.wavelength / self.antenna_length

    @property
    def synthetic_aperture(self) -> float:
        """Length of the synthetic aperture at r_center [m]."""
        return self.r_center * self.beamwidth

    @property
    def r_near(self) -> float:
        """Slant range of the first range sample [m]."""
        return self.r_center - self.n_range / 2 * self.range_pixel

    def range_axis(self):
        import numpy as np
        return self.r_near + np.arange(self.n_range) * self.range_pixel

    def azimuth_time_axis(self):
        import numpy as np
        return (np.arange(self.n_azimuth) - self.n_azimuth / 2) / self.prf

    def summary(self) -> str:
        return (
            f"lambda = {self.wavelength*100:.2f} cm | Kr = {self.chirp_rate:.3e} Hz/s\n"
            f"range: pixel {self.range_pixel:.2f} m, resolution {self.range_resolution:.2f} m\n"
            f"azimuth: pixel {self.v_eff/self.prf:.2f} m, resolution {self.azimuth_resolution:.2f} m\n"
            f"synthetic aperture {self.synthetic_aperture/1e3:.2f} km "
            f"= {self.synthetic_aperture/self.v_eff*self.prf:.0f} pulses"
        )
