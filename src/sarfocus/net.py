"""When the network drops: try again, then say clearly what happened.

    with_retries(lambda: urlopen(...).read(), host="catalogue.dataspace.copernicus.eu")

Only failures that can go away by themselves are tried again (no connection, DNS, time-out,
server briefly unavailable). A wrong password or a missing product fails at once.
"""

from __future__ import annotations

import errno
import http.client
import logging
import socket
import ssl
import time
import urllib.error

log = logging.getLogger("sarfocus")

QUICK = (1, 3)                      # waits [s] when someone is looking at the page: search, place name
PATIENT = (2, 5, 10, 20, 40)        # in a download: about 80 s, enough for a Wi-Fi to come back
SERVER_BUSY = (502, 503, 504)
_UNREACHABLE = {errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN, errno.EHOSTDOWN}


class NetworkError(OSError):
    """The network failed, even after several attempts. The message is made to be shown."""


def _cause(e: BaseException) -> BaseException:
    """urllib wraps the real error in URLError(reason)."""
    return e.reason if isinstance(e, urllib.error.URLError) and isinstance(e.reason, BaseException) else e


def is_temporary(e: BaseException) -> bool:
    """Can this failure go away by itself?"""
    if isinstance(e, urllib.error.HTTPError):
        return e.code in SERVER_BUSY
    c = _cause(e)
    if isinstance(c, ssl.SSLCertVerificationError):
        return False
    return (isinstance(c, (socket.gaierror, TimeoutError, ConnectionError, ssl.SSLError, http.client.IncompleteRead))
            or (isinstance(c, OSError) and c.errno in _UNREACHABLE))


def explain(e: BaseException, host: str) -> str:
    """One sentence on what happened, one on what to do."""
    c = _cause(e)
    if isinstance(e, urllib.error.HTTPError):
        return f"{host} is temporarily unavailable (HTTP {e.code}). Nothing is wrong on your side: try again later."
    if isinstance(c, socket.gaierror):
        return (f"Your computer could not find {host} (DNS lookup failed). The internet connection is probably down: "
                "check the Wi-Fi, or the VPN if you use one, then try again.")
    if isinstance(c, ssl.SSLCertVerificationError):
        return (f"The secure connection to {host} was refused: its certificate could not be verified. "
                "A proxy, an antivirus or a wrong clock on this computer can cause this.")
    if isinstance(c, TimeoutError):
        return f"{host} did not answer in time. The connection is very slow or the server is busy: try again."
    if isinstance(c, ConnectionRefusedError):
        return f"{host} refused the connection. The server may be down, or a firewall blocks it: try again later."
    if isinstance(c, OSError) and c.errno in _UNREACHABLE:
        return f"No route to {host}: this computer is not connected to the internet. Check the Wi-Fi, then try again."
    return f"The connection to {host} was cut ({c}). Try again."


def with_retries(fn, host: str, waits=QUICK, on_wait=None):
    """fn(), tried again after each of the `waits` while the failure is temporary.
    on_wait(message) is told before each wait."""
    for k in range(len(waits) + 1):
        try:
            return fn()
        except (OSError, http.client.HTTPException) as e:
            certificate = isinstance(_cause(e), ssl.SSLCertVerificationError)
            if not is_temporary(e) and not certificate:
                raise
            if certificate or k == len(waits):
                raise NetworkError(explain(e, host)) from e
            pause(e, host, k, waits, on_wait)


def pause(e: BaseException, host: str, k: int, waits, on_wait=None):
    """Wait before attempt k + 2, and say so."""
    message = f"connection problem with {host}: retry {k + 1}/{len(waits)} in {waits[k]} s"
    if on_wait:
        on_wait(message)
    log.info(f"  {message}")
    log.debug(f"  ({_cause(e)})")
    time.sleep(waits[k])
