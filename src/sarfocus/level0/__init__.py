"""Reading real Sentinel-1 Level-0 products (to be written, step by step).

A Level-0 .SAFE folder contains, per polarisation, a binary measurement file
`*.dat`: a stream of ISP (Instrument Source Packets). Each packet is one echo:

    6-byte primary header   -> packet length
    62-byte secondary header -> timing, PRI, sampling window, chirp rate (TXPRR),
                                pulse length (TXPL), BAQ mode, swath number ...
    user data               -> I/Q samples compressed with FDBAQ (Huffman codes)

Planned modules:
    packets.py  parse headers into a table (numpy structured array) + plots of
                PRI / SWST / signal type along the acquisition
    fdbaq.py    decode FDBAQ user data to complex samples (numba optional)
    reader.py   assemble echoes into a (n_azimuth, n_range) raw matrix and
                fill RadarParams from the headers
Reference: ESA "Sentinel-1 SAR Space Packet Protocol Data Unit" (S1-IF-ASD-PL-0007).
"""
