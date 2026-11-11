import builtins
import importlib
import os
import sys
import types
import uuid

import numpy as np
import pytest
import tifffile

import aiod_utils.io as io_mod
from aiod_utils.io import (
    BIOFORMATS_VERSION,
    _configure_bioformats_jvm,
    _guess_reader,
    get_image_id,
    load_image,
    prefetch_bioformats,
)

# ── helpers ───────────────────────────────────────────────────────────────────


@pytest.fixture
def fake_scyjava_config(monkeypatch):
    """Stand-in for scyjava.config that records calls, so JVM configuration can
    be checked without Java or the bioformats extra installed."""
    calls = {}
    config = types.ModuleType("scyjava.config")
    config.set_cache_dir = lambda cache_dir: calls.__setitem__("cache_dir", cache_dir)
    config.set_java_constraints = lambda **kwargs: calls.__setitem__(
        "constraints", kwargs
    )
    scyjava = types.ModuleType("scyjava")
    scyjava.config = config
    monkeypatch.setitem(sys.modules, "scyjava", scyjava)
    monkeypatch.setitem(sys.modules, "scyjava.config", config)
    return calls


@pytest.fixture
def block_module(monkeypatch):
    """Make `import <name>` (and submodules) raise ModuleNotFoundError,
    regardless of whether the package is actually installed in this env."""

    def _block(name):
        real_import = builtins.__import__

        def fake_import(module_name, *args, **kwargs):
            if module_name == name or module_name.startswith(f"{name}."):
                raise ModuleNotFoundError(
                    f"No module named {module_name!r}", name=module_name
                )
            return real_import(module_name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        monkeypatch.delitem(sys.modules, name, raising=False)

    return _block


@pytest.fixture
def fake_module(monkeypatch):
    """Register a fake module in sys.modules so `from <name> import Reader`
    succeeds without the real (heavy) package being installed."""

    def _fake(name, reader):
        module = types.ModuleType(name)
        module.Reader = reader
        monkeypatch.setitem(sys.modules, name, module)
        return module

    return _fake


# ── known extensions → dedicated lightweight readers ─────────────────────────


@pytest.mark.parametrize(
    "fname, module_name",
    [
        ("img.ome.tiff", "bioio_ome_tiff"),
        ("img.ome.tif", "bioio_ome_tiff"),
        ("img.tif", "bioio_tifffile"),
        ("img.tiff", "bioio_tifffile"),
        ("img.zarr", "bioio_ome_zarr"),
        ("img.ome.zarr", "bioio_ome_zarr"),
        ("img.jpg", "bioio_imageio"),
        ("img.jpeg", "bioio_imageio"),
        ("img.png", "bioio_imageio"),
        ("img.nd2", "bioio_nd2"),
        ("img.czi", "bioio_czi"),
        ("img.lif", "bioio_lif"),
    ],
)
def test_guess_reader_known_extensions(fname, module_name):
    expected = importlib.import_module(module_name).Reader
    assert _guess_reader(fname) is expected


# ── long tail: no dedicated reader, falls back to bioio-bioformats ──────────


@pytest.fixture
def plugin_claims(monkeypatch):
    """Stand in for bioio's plugin discovery, which needs the real plugins
    installed, with a fixed {extension: [plugin names]} mapping."""

    def _claims(mapping):
        fake = {
            ext: [
                types.SimpleNamespace(entrypoint=types.SimpleNamespace(name=n))
                for n in names
            ]
            for ext, names in mapping.items()
        }
        monkeypatch.setattr(io_mod, "get_plugins", lambda use_cache=True: fake)

    return _claims


def test_guess_reader_long_tail_uses_bioformats_when_it_claims_extension(
    fake_module, fake_scyjava_config, plugin_claims, monkeypatch
):
    monkeypatch.delenv("BFF_JAVA_FETCH", raising=False)
    module = fake_module("bioio_bioformats", reader=object())
    plugin_claims({".vsi": ["bioio-bioformats"]})
    assert _guess_reader("img.vsi") is module.Reader
    # The JVM starts lazily on first read, so configuring here is in time
    assert fake_scyjava_config["constraints"] == {"fetch": "auto"}


@pytest.mark.parametrize(
    "fname",
    [
        "notes.json",  # claimed by nothing
        "table.csv",  # claimed by Bio-Formats, but excluded as rarely an image
        "dataset.xml",
        "page.html",
        "readme.txt",
    ],
)
def test_guess_reader_declines_what_bioformats_should_not_read(
    fname, fake_module, fake_scyjava_config, plugin_claims, recwarn
):
    # With a catch-all plugin pattern (as aiod_napari has), claiming these
    # would hijack every file and fail only at read time
    fake_module("bioio_bioformats", reader=object())
    plugin_claims({ext: ["bioio-bioformats"] for ext in io_mod.EXCLUDED_EXTENSIONS})
    assert _guess_reader(fname) is None
    # Installing anything would not help, so no install hint
    assert not recwarn.list


def test_guess_reader_leaves_other_plugins_extensions_to_bioio(
    fake_module, fake_scyjava_config, plugin_claims
):
    # Returning None lets BioImage pick the plugin that does claim it
    fake_module("bioio_bioformats", reader=object())
    plugin_claims({".dv": ["bioio-dv"]})
    assert _guess_reader("img.dv") is None


def test_guess_reader_long_tail_warns_without_bioformats(block_module):
    block_module("bioio_bioformats")
    with pytest.warns(UserWarning, match="bioformats2raw") as record:
        result = _guess_reader("img.vsi")
    assert result is None
    assert "aiod_utils[bioformats]" in str(record[0].message)


# ── TIFFs: routed by content, not just extension ────────────────────────────


OME_NS = "http://www.openmicroscopy.org/Schemas/OME/2016-06"
PLANE_SHAPE = (3, 16, 16)  # ZYX per channel file


def write_binary_only_fileset(
    directory, n_channels=2, companion_name="data.companion.ome"
):
    """
    Multi-file OME-TIFF laid out like the Leica/Viventis exports of AIOD-371:
    one file per channel embedding only a pointer to a companion holding the
    real metadata. Channel c is filled with c + 1 so reads can be checked.
    """
    companion_uuid = f"urn:uuid:{uuid.uuid4()}"
    members, tiff_data, channels = [], [], []
    for c in range(n_channels):
        member = directory / f"t0001_Ch{c + 1}.tif"
        member_uuid = f"urn:uuid:{uuid.uuid4()}"
        pointer = (
            f'<OME xmlns="{OME_NS}" UUID="{member_uuid}">'
            f'<BinaryOnly MetadataFile="{companion_name}" UUID="{companion_uuid}" />'
            "</OME>"
        )
        tifffile.imwrite(
            member,
            np.full(PLANE_SHAPE, c + 1, dtype=np.uint16),
            description=pointer,
            metadata=None,
        )
        members.append(member)
        channels.append(f'<Channel ID="Channel:0:{c}" SamplesPerPixel="1" />')
        tiff_data.append(
            f'<TiffData FirstC="{c}" FirstZ="0" FirstT="0" IFD="0" '
            f'PlaneCount="{PLANE_SHAPE[0]}">'
            f'<UUID FileName="{member.name}">{member_uuid}</UUID></TiffData>'
        )
    companion = directory / companion_name
    companion.write_text(
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<OME xmlns="{OME_NS}" UUID="{companion_uuid}">'
        '<Image ID="Image:0" Name="Position 1">'
        f'<Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" '
        f'SizeX="{PLANE_SHAPE[2]}" SizeY="{PLANE_SHAPE[1]}" SizeZ="{PLANE_SHAPE[0]}" '
        f'SizeC="{n_channels}" SizeT="1" '
        'PhysicalSizeX="0.5" PhysicalSizeY="0.5" PhysicalSizeZ="2">'
        + "".join(channels)
        + "".join(tiff_data)
        + "</Pixels></Image></OME>"
    )
    return members, companion


def test_guess_reader_plain_tiff_uses_tifffile(tmp_path):
    from bioio_tifffile import Reader as TiffReader

    fpath = tmp_path / "plain.tif"
    tifffile.imwrite(fpath, np.zeros(PLANE_SHAPE, dtype=np.uint8))
    assert _guess_reader(fpath) is TiffReader


def test_guess_reader_ome_tiff_without_ome_in_name_keeps_its_metadata(tmp_path):
    from bioio_ome_tiff import Reader as OMETiffReader

    fpath = tmp_path / "embedded.tif"
    tifffile.imwrite(
        fpath,
        np.zeros(PLANE_SHAPE, dtype=np.uint8),
        ome=True,
        metadata={"axes": "ZYX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5},
    )
    assert _guess_reader(fpath) is OMETiffReader


def test_guess_reader_binary_only_member_reads_the_fileset_via_bioformats(
    tmp_path, fake_module, fake_scyjava_config
):
    module = fake_module("bioio_bioformats", reader=object())
    members, _ = write_binary_only_fileset(tmp_path)
    assert _guess_reader(members[0]) is module.Reader


def test_guess_reader_binary_only_member_without_bioformats_warns(
    tmp_path, block_module
):
    from bioio_tifffile import Reader as TiffReader

    block_module("bioio_bioformats")
    members, companion = write_binary_only_fileset(tmp_path)
    with pytest.warns(UserWarning, match=companion.name) as record:
        assert _guess_reader(members[0]) is TiffReader
    assert "aiod_utils[bioformats]" in str(record[0].message)


def test_guess_reader_binary_only_member_with_missing_companion_warns(
    tmp_path, fake_module, fake_scyjava_config
):
    from bioio_tifffile import Reader as TiffReader

    # Bio-Formats can't do better than tifffile without the companion
    fake_module("bioio_bioformats", reader=object())
    members, companion = write_binary_only_fileset(tmp_path)
    companion.unlink()
    with pytest.warns(UserWarning, match="not found"):
        assert _guess_reader(members[0]) is TiffReader


def test_get_image_id_rejects_extensions_reading_declines(plugin_claims):
    plugin_claims({".csv": ["bioio-bioformats"], ".vsi": ["bioio-bioformats"]})
    assert get_image_id("slide.vsi").value == "slide_vsi"
    with pytest.raises(ValueError, match="unrecognized extension"):
        get_image_id("table.csv")


# ── Bio-Formats version pin and JVM configuration ───────────────────────────


def test_import_pins_bioformats_version(monkeypatch):
    monkeypatch.delenv("BIOFORMATS_VERSION", raising=False)
    importlib.reload(sys.modules["aiod_utils.io"])
    assert os.environ["BIOFORMATS_VERSION"] == BIOFORMATS_VERSION


def test_import_respects_existing_bioformats_version(monkeypatch):
    monkeypatch.setenv("BIOFORMATS_VERSION", "7.3.1")
    importlib.reload(sys.modules["aiod_utils.io"])
    assert os.environ["BIOFORMATS_VERSION"] == "7.3.1"


def test_configure_relocates_jgo_cache(fake_scyjava_config, monkeypatch, tmp_path):
    monkeypatch.setenv("JGO_CACHE_DIR", str(tmp_path))
    _configure_bioformats_jvm()
    assert fake_scyjava_config["cache_dir"] == str(tmp_path)


def test_configure_keeps_scyjava_default_cache_when_unset(
    fake_scyjava_config, monkeypatch
):
    monkeypatch.delenv("JGO_CACHE_DIR", raising=False)
    _configure_bioformats_jvm()
    assert "cache_dir" not in fake_scyjava_config


def test_configure_honours_java_fetch_override_without_vendor(
    fake_scyjava_config, monkeypatch
):
    # bffile ignores BFF_JAVA_FETCH unless a vendor/version is also set
    monkeypatch.delenv("BFF_JAVA_VENDOR", raising=False)
    monkeypatch.delenv("BFF_JAVA_VERSION", raising=False)
    monkeypatch.setenv("BFF_JAVA_FETCH", "never")
    _configure_bioformats_jvm()
    assert fake_scyjava_config["constraints"] == {"fetch": "never"}


@pytest.mark.skipif(
    not os.environ.get("AIOD_TEST_BIOFORMATS_FETCH"),
    reason="Downloads ~55MB of jars (and needs Java); set AIOD_TEST_BIOFORMATS_FETCH=1",
)
def test_prefetch_fills_relocated_caches_with_pinned_version(monkeypatch, tmp_path):
    pytest.importorskip("bioio_bioformats")
    jgo_cache, m2_repo = tmp_path / "jgo", tmp_path / "m2"
    monkeypatch.setenv("JGO_CACHE_DIR", str(jgo_cache))
    monkeypatch.setenv("M2_REPO", str(m2_repo))
    assert prefetch_bioformats() == os.environ["BIOFORMATS_VERSION"]
    assert any(jgo_cache.rglob("*.jar"))
    assert (m2_repo / "ome" / "formats-gpl" / os.environ["BIOFORMATS_VERSION"]).is_dir()


@pytest.mark.skipif(
    not os.environ.get("AIOD_TEST_BIOFORMATS_FETCH"),
    reason="Needs Java and the Bio-Formats jars; set AIOD_TEST_BIOFORMATS_FETCH=1",
)
def test_binary_only_fileset_reads_the_same_from_any_entry_point(tmp_path):
    # AIOD-371: a member file must not read differently from its companion
    pytest.importorskip("bioio_bioformats")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    members, companion = write_binary_only_fileset(data_dir)
    for entry_point in [*members, companion]:
        img = load_image(entry_point)
        assert len(members) == img.dims.C, entry_point.name
        assert tuple(img.physical_pixel_sizes) == (2.0, 0.5, 0.5), entry_point.name
        channel_values = [
            int(img.get_image_data("ZYX", C=c).max()) for c in range(img.dims.C)
        ]
        assert channel_values == [1, 2], entry_point.name
