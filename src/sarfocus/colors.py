"""The colours of a phase: red and blue, and still cyclic.

A phase is an angle: -pi and +pi are the same value. An ordinary red-blue scale has red at one end and blue at the other, so it
would draw a sharp border, a false cliff, in the middle of a perfectly smooth slope. Here both ends meet in the same dark colour:

    -pi dark  ->  -pi/2 blue  ->  0 white  ->  +pi/2 red  ->  +pi dark (the same)

In an interferogram: red = the path became longer, blue = shorter (up to half a turn).
"""

import matplotlib
from matplotlib.colors import LinearSegmentedColormap

PHASE_CMAP = "phase_redblue"
_DARK = "#24121f"
_map = LinearSegmentedColormap.from_list(PHASE_CMAP, [(0, _DARK), (0.13, "#123a78"), (0.27, "#2f7fc4"), (0.40, "#a9cfe6"), (0.5, "#f8f6f4"),
                                                      (0.60, "#f4b79c"), (0.73, "#d0433c"), (0.87, "#7d1022"), (1, _DARK)], N=512)
matplotlib.colormaps.register(_map, force=True)
