import pytest

import aiod_utils.io as io_mod

# The reader table caches get_plugins(), which tests monkeypatch. The file
# caches are keyed on mtime and size, which a test rewriting a file within the
# filesystem's timestamp resolution, at the same size, would not change
_CACHES = (io_mod._reader_table, io_mod._inspect_tiff_at, io_mod._read_companion_at)


@pytest.fixture(autouse=True)
def fresh_caches():
    for cache in _CACHES:
        cache.cache_clear()
    yield
    for cache in _CACHES:
        cache.cache_clear()
