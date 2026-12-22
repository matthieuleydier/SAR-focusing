"""Reading real Sentinel-1 Level-0 products.

A Level-0 .SAFE folder contains, per polarisation, a binary measurement file
`*.dat`: a stream of ISP (Instrument Source Packets). Each packet is one echo:

    6-byte primary header   -> packet length
    62-byte secondary header -> timing, PRI, sampling window, chirp rate (TXPRR),
                                pulse length (TXPL), BAQ mode, swath number ...
    user data               -> I/Q samples compressed with FDBAQ (Huffman codes)

Modules, in reading order:
    constants.py  every number from the spec (clock, Huffman codes, quantiser levels)
    packets.py    find the packets, parse their headers into numpy arrays
    fdbaq.py      decode the compressed samples (numba optional: `uv sync --extra fast`)
    reader.py     .SAFE -> aligned raw echo matrix + RadarParams + replica chirp
    bursts.py     IW / EW / WV: cut the acquisition into bursts
    viz.py        plots of every one of these steps
    encode.py     the reverse (FDBAQ encoder), to test and to understand

Reference: ESA "Sentinel-1 SAR Space Packet Protocol Data Unit" (S1-IF-ASD-PL-0007).
"""

from .reader import Level0File, Level0Product, RawEchoes, replica_chirp, range_compress_with_replica

__all__ = ["Level0File", "Level0Product", "RawEchoes", "replica_chirp", "range_compress_with_replica"]
