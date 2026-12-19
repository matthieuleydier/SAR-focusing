"""sarfocus: a pedagogic SAR focusing chain (Sentinel-1 Level-0 -> SLC).

Pipeline stages (each one has its own module and its own plot):

    1. level0      read and decode the raw ISP packets of a Sentinel-1 L0 product
    2. simulate    (stand-in for 1 while learning) synthesise raw echoes of point targets
    3. range_compression   matched filter with the transmitted chirp
    4. azimuth FFT -> range-Doppler domain
    5. rcmc        range cell migration correction
    6. azimuth_compression matched filter with the azimuth chirp (Doppler history)
    7. slc         the SLC object: amplitude / phase / multilook, saved with its metadata

Around the chain:
    catalog     find acquisitions by place and date window, download them (Copernicus Data Space)
    pipeline    the whole chain as two functions: decode_product, focus_product
    cli         the `sarfocus` command
    features    (next) what to do with SLCs: interferograms, coherence, segmentation
"""

from .params import RadarParams
from .focus import range_doppler_algorithm

__all__ = ["RadarParams", "range_doppler_algorithm"]
__version__ = "0.2.0"
