import pytest

import aiod_utils.io as io_mod


@pytest.fixture(autouse=True)
def fresh_reader_table():
    """The reader table caches get_plugins(), which tests monkeypatch."""
    io_mod._reader_table.cache_clear()
    yield
    io_mod._reader_table.cache_clear()
