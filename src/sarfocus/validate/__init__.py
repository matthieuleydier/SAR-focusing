"""Is our image right? Compare it with ESA's SLC of the same acquisition.

    esa.py       read ESA's product: annotations (XML) and image (TIFF)
    match.py     the measurements: position, coherence, phase, sharpness
    viz.py       one figure per question
    compare.py   everything in order, and the verdict (`sarfocus compare`)
    simulate.py  a synthetic pair raw + "ESA" SLC, where the right answer is known
"""

from .compare import compare_product
from .esa import EsaSLC

__all__ = ["EsaSLC", "compare_product"]
