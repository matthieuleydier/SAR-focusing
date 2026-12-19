"""What to do with focused SLCs (next steps of the project, not written yet).

Every feature takes `sarfocus.slc.SLC` objects, which carry the complex image
*and* its metadata (wavelength, pixel spacing, incidence, orbit, footprint), and
returns arrays or new SLC objects. Planned modules:

    amplitude.py      calibrated backscatter (sigma0), speckle filters (Lee, boxcar), dual-pol composites
    interferogram.py  co-registration of two SLCs of the same relative orbit, s1 * conj(s2),
                      flat-earth removal, coherence |<s1 s2*>| / sqrt(<|s1|^2><|s2|^2>)
    segmentation.py   classes from amplitude / coherence / polarimetric features

Pair finding for interferograms comes for free from the catalogue search:
same relative orbit and orbit direction, 12 or 6 days apart (`sarfocus search ... --relorbit N`).
"""
