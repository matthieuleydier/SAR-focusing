"""Height above the sea, height above the ellipsoid: not the same zero.

    the orbit      is relative to the WGS84 ellipsoid, a smooth mathematical surface
    terrain tiles  are relative to the mean sea level, the "geoid", which follows gravity

    height above the ellipsoid = height above the sea + geoid_height(lon, lat)

The geoid is between -106 m (south of India) and +85 m (New Guinea) away from the
ellipsoid, about +45..50 m in France. Forgetting 50 m puts a Stripmap S1 image
~115 m away from its place: height / tan(incidence).

`egm96.png` is the EGM96 model (NGA / NASA, public domain) every 0.5 degree, as 16-bit
integers: height = value / 10 - 200 m. Between its points we interpolate: 0.1 m rms,
at worst ~2 m near deep trenches, compared with the original 0.25 degree grid.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

STEP_DEG = 0.5


@lru_cache(maxsize=1)
def _grid() -> np.ndarray:
    """Rows from 90 N to 90 S, columns from 0 to 360 E (first column repeated at the end)."""
    from PIL import Image
    g = np.asarray(Image.open(Path(__file__).with_name("egm96.png"))).astype(float) / 10 - 200
    return np.hstack([g, g[:, :1]])


def geoid_height(lon, lat) -> np.ndarray:
    """Height of the mean sea level above the WGS84 ellipsoid [m]."""
    from scipy.ndimage import map_coordinates
    lon, lat = np.broadcast_arrays(np.asarray(lon, float), np.asarray(lat, float))
    at = np.stack([(90 - lat) / STEP_DEG, (lon % 360) / STEP_DEG]).reshape(2, -1)
    return map_coordinates(_grid(), at, order=1, mode="nearest").reshape(lon.shape)
