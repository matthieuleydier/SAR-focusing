"""What to do with focused SLCs.

Every feature takes `sarfocus.slc.SLC` objects, which carry the complex image
*and* its metadata (wavelength, pixel spacing, incidence, orbit, footprint).

    baseline.py               Bn, Bt, height of ambiguity of two images, from their orbits
    pairs.py                  which focused images can interfere?
    interferogram.py          coregistration, s1 * conj(s2), flat earth, relief, coherence, filter
    strips.py                 bursts of IW and EW: one strip each, with its running Doppler
    interferogram_viz.py      one figure per step
    interferogram_export.py   the files and the viewer
    pair_demo.py              two simulated passes, with a known answer
    ships.py                  what is too bright to be the sea around it (CFAR); ships_viz.py, ships_demo.py
    coast.py                  the land in the radar image, the ships on the map; ships_export.py: files and page

Planned: amplitude.py (calibrated backscatter, speckle filters, dual-pol composites), segmentation.py (classes from
amplitude, coherence, polarisation).
"""
