"""Find Sentinel-1 acquisitions: where (AOI), when (date window), what (mode, level).

    aoi.py   parse "Toulouse", "43.6,1.44,20km", "w,s,e,n", WKT or GeoJSON into a polygon
    cdse.py  query the Copernicus Data Space catalogue, download products
    viz.py   timeline, footprint map, interactive HTML map of the results
"""

from .aoi import AOI, coverage, parse_aoi
from .cdse import Product, download, fill_opacities, get_product, load_results, save_results, search

__all__ = ["AOI", "Product", "coverage", "download", "fill_opacities", "get_product", "load_results", "parse_aoi",
           "save_results", "search"]
