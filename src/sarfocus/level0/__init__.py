"""Reading real Sentinel-1 Level-0 products.

A Level-0 .SAFE folder holds, per polarisation, a binary measurement file
`*.dat`: a stream of ISP (Instrument Source Packets), one per radar pulse:

    6-byte primary header    -> packet length
    62-byte secondary header -> timing, PRI, sampling window, chirp (TXPRR, TXPSF,
                                TXPL), BAQ mode, swath, signal type ...
    user data                -> I/Q samples compressed with FDBAQ (Huffman codes)

Modules, in reading order:
    tables.py   constants and look-up tables of the format
    headers.py  parse every packet header into numpy columns          (step 0a)
    fdbaq.py    decode the compressed samples                         (step 0b)
    reader.py   Level0File: headers + decode echoes into a matrix     (step 0c)

Reference: ESA "Sentinel-1 SAR Space Packet Protocol Data Unit" (S1-IF-ASD-PL-0007).
"""

from .reader import Level0File, find_measurement_files, open_safe
from .headers import read_headers

__all__ = ["Level0File", "find_measurement_files", "open_safe", "read_headers"]
