"""How high is the ground in the AOI?

A radar measures distances, so the height of a point changes where it lands in the
image: a summit is closer to the satellite than the sea below it, and moves towards
near range by about  h * cos(incidence)  (~800 m of slant range for 1000 m of height:
~350 pixels!). To find an area in the image, we need its terrain.

    terrain = terrain_for(aoi)              # downloads 1 to 4 small public tiles
    terrain = terrain_for(aoi, height=150)  # same height everywhere, no download
    terrain.at(lon, lat)                    # metres

Tiles: "Terrain Tiles" on AWS open data (SRTM and other DEMs, PNG "terrarium" format:
height = R * 256 + G + B / 256 - 32768). Only the numbers of the tiles are sent, no
account needed. Heights are above the sea level (geoid), the orbit is relative to the
ellipsoid: the difference (0 to 100 m) is ignored, it is well inside the 5 % buffer.
"""

from __future__ import annotations

import io
import logging
import math
import urllib.request
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("sarfocus")
URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
TILE = 256


@dataclass
class Terrain:
    """Heights on a Web Mercator grid (or one constant height)."""
    height: np.ndarray            # (ny, nx) [m]; 1 x 1 for a constant
    zoom: int = 0
    x0: int = 0                   # first pixel, in global pixels at this zoom
    y0: int = 0
    source: str = "constant"

    @classmethod
    def constant(cls, h: float) -> "Terrain":
        return cls(np.array([[float(h)]]), source=f"{h:g} m everywhere")

    def at(self, lon, lat) -> np.ndarray:
        lon, lat = np.broadcast_arrays(np.asarray(lon, float), np.asarray(lat, float))
        if self.height.size == 1:
            return np.full(lon.shape, float(self.height[0, 0]))
        x, y = _mercator(lon, lat, self.zoom)
        ny, nx = self.height.shape
        return self.height[np.clip((y - self.y0).astype(int), 0, ny - 1), np.clip((x - self.x0).astype(int), 0, nx - 1)]


def _mercator(lon, lat, zoom):
    n = TILE * 2**zoom
    s = np.sin(np.radians(np.clip(lat, -85, 85)))
    return (np.asarray(lon) + 180) / 360 * n, (0.5 - np.log((1 + s) / (1 - s)) / (4 * math.pi)) * n


def _tile(z: int, x: int, y: int, timeout: float) -> np.ndarray:
    import matplotlib.image as mpimg
    req = urllib.request.Request(URL.format(z=z, x=x % 2**z, y=y), headers={"User-Agent": "sarfocus"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        rgb = np.round(mpimg.imread(io.BytesIO(r.read()), format="png")[..., :3] * 255.0)
    return rgb @ np.array([256.0, 1.0, 1 / 256]) - 32768.0


def download_terrain(bounds, timeout: float = 15, max_tiles: int = 4) -> Terrain:
    """Heights around (west, south, east, north), at the finest zoom that needs few tiles."""
    west, south, east, north = bounds
    for z in range(12, -1, -1):
        x0, y0 = (int(v // TILE) for v in _mercator(west, north, z))
        x1, y1 = (int(v // TILE) for v in _mercator(east, south, z))
        if (x1 - x0 + 1) * (y1 - y0 + 1) <= max_tiles:
            break
    h = np.vstack([np.hstack([_tile(z, x, y, timeout) for x in range(x0, x1 + 1)]) for y in range(y0, y1 + 1)])
    return Terrain(np.maximum(h, 0), z, x0 * TILE, y0 * TILE, "AWS Terrain Tiles")    # sea bed -> sea surface


def terrain_for(aoi, height: float | None = None) -> Terrain:
    """The terrain of an AOI; if it can't be downloaded: height 0, with a warning."""
    if height is not None:
        return Terrain.constant(height)
    try:
        return download_terrain(aoi.bounds)
    except (OSError, ValueError, SyntaxError) as e:
        log.warning(f"  terrain heights not available ({e}): using 0 m. In the mountains the image would be "
                    "shifted: give the mean height yourself (--height, or the box in the app)")
        return Terrain.constant(0)
