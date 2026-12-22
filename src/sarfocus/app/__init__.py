"""`sarfocus app`: choose the area on a map, the time window, run the search, download and
focus from a page in your browser. See server.py."""

from .server import App, serve

__all__ = ["App", "serve"]
