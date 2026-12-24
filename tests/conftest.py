import pytest

from sarfocus.catalog import terrain


@pytest.fixture(autouse=True, scope="session")
def no_terrain_download():
    """The tests never need the internet: without tiles, the terrain is at sea level."""
    real = terrain._tile

    def offline(*_):
        raise OSError("no download in the tests")
    terrain._tile = offline
    yield
    terrain._tile = real
