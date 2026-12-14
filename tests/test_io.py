import builtins
import importlib
import os
import sys
import types
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import tifffile
from bioio_base.exceptions import UnsupportedFileFormatError

import aiod_utils.io as io_mod
from aiod_utils.io import (
    BIOFORMATS_VERSION,
    _configure_bioformats_jvm,
    fileset_entry_point,
    get_image_id,
    group_images,
    images_in_folder,
    load_image,
    prefetch_bioformats,
    resolve_reader,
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
def without_bioformats(block_module, monkeypatch):
    """As if the bioformats extra were not installed: importing it fails, and
    bioio's plugin discovery doesn't list it (its reader is loaded through
    importlib, which blocking `import` alone doesn't stop)."""
    real_get_plugins = io_mod.get_plugins

    def get_plugins(use_cache=True):
        return {
            ext: kept
            for ext, plugins in real_get_plugins(use_cache=use_cache).items()
            if (
                kept := [
                    p for p in plugins if p.entrypoint.name != io_mod.BIOFORMATS_PLUGIN
                ]
            )
        }

    monkeypatch.setattr(io_mod, "get_plugins", get_plugins)
    block_module("bioio_bioformats")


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
        # Dots in the stem must not hide the format's own extension
        ("data_v1.2.czi", "bioio_czi"),
        ("data_v1.2.lif", "bioio_lif"),
    ],
)
def test_resolve_reader_known_extensions(fname, module_name):
    expected = importlib.import_module(module_name).Reader
    assert resolve_reader(fname) is expected


# ── long tail: probe installed plugins over the filtered extension table ────


def fake_reader(name, accepts=True, probes=None):
    """Reader class whose is_supported_image answers ``accepts`` (or raises
    it, if an exception), recording the probe in ``probes``."""

    def is_supported_image(path, **kwargs):
        if probes is not None:
            probes.append(name)
        if isinstance(accepts, BaseException):
            raise accepts
        return accepts

    return type(
        name,
        (),
        {"is_supported_image": staticmethod(is_supported_image)},
    )


@pytest.fixture
def plugin_claims(monkeypatch):
    """Stand in for bioio's plugin discovery, which needs the real plugins
    installed, with a fixed {extension: [plugin names]} mapping. Plugins not
    given a reader accept every file."""

    def _claims(mapping, readers=None):
        readers = readers or {}
        fake = {
            ext: [
                types.SimpleNamespace(
                    entrypoint=types.SimpleNamespace(name=n),
                    metadata=types.SimpleNamespace(
                        get_reader=lambda n=n: readers.setdefault(n, fake_reader(n))
                    ),
                )
                for n in names
            ]
            for ext, names in mapping.items()
        }
        monkeypatch.setattr(io_mod, "get_plugins", lambda use_cache=True: fake)
        return readers

    return _claims


def test_resolve_reader_configures_jvm_before_bioformats_probe(
    tmp_path, fake_scyjava_config, plugin_claims, monkeypatch
):
    monkeypatch.delenv("BFF_JAVA_FETCH", raising=False)
    config_at_probe = []

    class Bioformats:
        @staticmethod
        def is_supported_image(path, **kwargs):
            # Probing can start the JVM, after which scyjava ignores config
            config_at_probe.append(dict(fake_scyjava_config))
            return True

    plugin_claims({".vsi": ["bioio-bioformats"]}, {"bioio-bioformats": Bioformats})
    assert resolve_reader(tmp_path / "img.vsi") is Bioformats
    assert [c.get("constraints") for c in config_at_probe] == [{"fetch": "auto"}]


@pytest.mark.parametrize("fname", ["table.csv", "page.html", "readme.txt"])
def test_resolve_reader_never_probes_bioformats_for_excluded_extensions(
    fname, tmp_path, fake_scyjava_config, plugin_claims, recwarn
):
    # With a catch-all plugin pattern (as aiod_napari has), probing these
    # would start the JVM for every such file dropped
    probes = []
    readers = {"bioio-bioformats": fake_reader("bf", probes=probes)}
    plugin_claims(
        {ext: ["bioio-bioformats"] for ext in io_mod.EXCLUDED_EXTENSIONS}, readers
    )
    assert resolve_reader(tmp_path / fname) is None
    assert probes == []
    assert not recwarn.list


def test_resolve_reader_keeps_other_plugins_for_excluded_extensions(
    tmp_path, fake_scyjava_config, plugin_claims
):
    # The exclusion is about Bio-Formats, not about the extension itself
    probes = []
    readers = {
        "bioio-table": fake_reader("table", probes=probes),
        "bioio-bioformats": fake_reader("bf", probes=probes),
    }
    plugin_claims({".csv": ["bioio-bioformats", "bioio-table"]}, readers)
    assert resolve_reader(tmp_path / "x.csv") is readers["bioio-table"]
    assert probes == ["table"]


@pytest.mark.parametrize("accepts", [True, False])
def test_resolve_reader_probes_xml_content(
    accepts, tmp_path, fake_scyjava_config, plugin_claims
):
    # .xml is the entry point of e.g. Operetta plates, but also any XML file
    readers = {"bioio-bioformats": fake_reader("bf", accepts=accepts)}
    plugin_claims({".xml": ["bioio-bioformats"]}, readers)
    expected = readers["bioio-bioformats"] if accepts else None
    assert resolve_reader(tmp_path / "Index.idx.xml") is expected


def test_extension_without_leading_dot_still_matches(plugin_claims):
    plugin_claims({"vsi": ["bioio-a"], ".vsi": ["bioio-b"]})
    assert get_image_id("/nowhere/slide.vsi").value == "slide_vsi"
    assert io_mod._reader_table().by_ext[".vsi"] == ("bioio-a", "bioio-b")


def test_resolve_reader_respects_bioio_plugin_order(
    tmp_path, fake_scyjava_config, plugin_claims
):
    # Bio-Formats claims most extensions, but last, after lightweight readers
    probes = []
    readers = {
        "bioio-dv": fake_reader("dv", probes=probes),
        "bioio-bioformats": fake_reader("bf", probes=probes),
    }
    plugin_claims({".dv": ["bioio-dv", "bioio-bioformats"]}, readers)
    assert resolve_reader(tmp_path / "img.dv") is readers["bioio-dv"]
    assert probes == ["dv"]


def test_resolve_reader_falls_through_plugins_that_fail_to_probe(
    tmp_path, plugin_claims, caplog
):
    readers = {
        "bioio-broken": fake_reader("broken", accepts=RuntimeError("boom")),
        "bioio-rejects": fake_reader(
            "rejects", accepts=UnsupportedFileFormatError("r", "p")
        ),
        "bioio-good": fake_reader("good"),
    }
    plugin_claims({".dv": list(readers)}, readers)
    assert resolve_reader(tmp_path / "img.dv") is readers["bioio-good"]
    assert "boom" in caplog.text


def test_resolve_reader_unknown_extension_is_silent_without_bioformats(
    without_bioformats, recwarn
):
    # The install hint belongs where a load fails, not in detection, which
    # napari runs for every file dropped
    assert resolve_reader("notes.json") is None
    assert not recwarn.list


# ── load_image: never falls back to bioio's unfiltered detection ─────────────


@pytest.fixture
def no_bioio_detection(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("bioio's own plugin detection was used")

    monkeypatch.setattr(io_mod.BioImage, "determine_plugin", staticmethod(fail))


def test_load_image_unsupported_hints_at_bioformats_when_missing(
    tmp_path, without_bioformats, no_bioio_detection
):
    fpath = tmp_path / "slide.vsi"
    fpath.write_bytes(b"")
    with pytest.raises(UnsupportedFileFormatError, match="bioformats2raw"):
        load_image(fpath)


def test_load_image_unsupported_without_hint_when_bioformats_installed(
    tmp_path, fake_module, plugin_claims, no_bioio_detection
):
    fake_module("bioio_bioformats", reader=object())
    plugin_claims({".csv": ["bioio-bioformats"]})
    fpath = tmp_path / "table.csv"
    fpath.write_text("a,b\n")
    with pytest.raises(UnsupportedFileFormatError) as exc_info:
        load_image(fpath)
    assert "bioformats" not in str(exc_info.value)


@pytest.fixture
def staged_symlink(tmp_path):
    """A file staged alone as a symlink in a work dir, as Segment-Flow does."""
    real = tmp_path / "data" / "slide.vsi"
    real.parent.mkdir()
    real.write_bytes(b"")
    staged = tmp_path / "work" / "slide.vsi"
    staged.parent.mkdir()
    staged.symlink_to(real)
    return staged, real


def test_load_image_gives_bioformats_the_symlink_target(
    staged_symlink, fake_module, fake_scyjava_config, plugin_claims, monkeypatch
):
    # Bio-Formats finds a fileset's other files next to the path it is given,
    # so its probe rejects a companion staged alone unless given the target
    probed, opened = [], []

    class Bioformats:
        @staticmethod
        def is_supported_image(path, **kwargs):
            probed.append(Path(path))
            return True

    # A subclass, as any wrapper of the real reader would be
    class WrappedBioformats(Bioformats):
        pass

    fake_module("bioio_bioformats", reader=Bioformats)
    plugin_claims(
        {".vsi": ["bioio-bioformats"]}, {"bioio-bioformats": WrappedBioformats}
    )
    monkeypatch.setattr(
        io_mod,
        "BioImage",
        lambda path, reader: opened.append(path) or types.SimpleNamespace(scenes=()),
    )
    staged, real = staged_symlink
    load_image(staged)
    assert probed == opened == [real.resolve()]


def test_load_image_gives_other_readers_the_symlink_target(
    staged_symlink, plugin_claims, monkeypatch
):
    plugin_claims({".vsi": ["bioio-other"]})
    opened = []
    monkeypatch.setattr(
        io_mod,
        "BioImage",
        lambda path, reader: opened.append(path) or types.SimpleNamespace(scenes=()),
    )
    staged, real = staged_symlink
    load_image(staged)
    assert opened == [real.resolve()]


# ── dedicated readers first, Bio-Formats as the fallback ────────────────────


def test_resolve_reader_falls_back_when_dedicated_plugin_missing(
    tmp_path, fake_scyjava_config, plugin_claims, monkeypatch
):
    # None in sys.modules makes importlib.import_module raise ModuleNotFoundError
    monkeypatch.setitem(sys.modules, "bioio_nd2", None)
    bioformats = fake_reader("bf")
    plugin_claims({".nd2": ["bioio-bioformats"]}, {"bioio-bioformats": bioformats})
    with pytest.warns(UserWarning, match="bioio_nd2 for img.nd2 not installed"):
        assert resolve_reader(tmp_path / "img.nd2") is bioformats


@pytest.fixture
def broken_nd2(tmp_path, fake_module, fake_scyjava_config, plugin_claims, monkeypatch):
    """An .nd2 its dedicated reader fails to open; returns (path, BF reader)."""

    class Broken:
        pass

    class Bioformats:
        pass

    fake_module("bioio_nd2", reader=Broken)
    fake_module("bioio_bioformats", reader=Bioformats)
    plugin_claims({".nd2": ["bioio-nd2", "bioio-bioformats"]})
    fpath = tmp_path / "img.nd2"
    fpath.touch()

    class Image:
        def __init__(self, path, reader):
            self.reader = reader

        @property
        def scenes(self):
            # As bioio-nd2: opening succeeds, the first metadata read fails
            if self.reader is Broken:
                raise ValueError("corrupt chunk map")
            return ()

    monkeypatch.setattr(io_mod, "BioImage", Image)
    return fpath, Bioformats


def test_load_image_falls_back_to_bioformats(broken_nd2):
    fpath, bioformats = broken_nd2
    with pytest.warns(UserWarning, match="could not read img.nd2.*Bio-Formats"):
        assert load_image(fpath).reader is bioformats


def test_load_image_raises_dedicated_error_when_bioformats_fails_too(
    broken_nd2, monkeypatch
):
    fpath, _ = broken_nd2

    def fail(path, reader):
        raise ValueError(f"{reader.__name__} failed")

    monkeypatch.setattr(io_mod, "BioImage", fail)
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="Broken") as exc:
        load_image(fpath)
    assert exc.value.__notes__ == [
        "Bio-Formats could not read it either: Bioformats failed"
    ]


def test_load_image_keeps_an_explicit_reader(broken_nd2):
    # A caller naming the reader gets that reader's error, not a fallback
    fpath, _ = broken_nd2
    with pytest.raises(ValueError, match="corrupt"):
        load_image(fpath, reader=sys.modules["bioio_nd2"].Reader)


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
        # One IFD per Z plane, as the companion's TiffData declares
        tifffile.imwrite(
            member,
            np.full(PLANE_SHAPE, c + 1, dtype=np.uint16),
            description=pointer,
            metadata=None,
            photometric="minisblack",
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


def test_binary_only_fileset_members_have_one_ifd_per_plane(tmp_path):
    members, _ = write_binary_only_fileset(tmp_path)
    with tifffile.TiffFile(members[0]) as tif:
        assert len(tif.pages) == PLANE_SHAPE[0]


def test_resolve_reader_plain_tiff_uses_tifffile_without_ome_parse(
    tmp_path, monkeypatch
):
    from bioio_ome_tiff import Reader as OMETiffReader
    from bioio_tifffile import Reader as TiffReader

    def fail(*args, **kwargs):
        raise AssertionError("plain TIFF was parsed as OME")

    monkeypatch.setattr(OMETiffReader, "is_supported_image", staticmethod(fail))
    fpath = tmp_path / "plain.tif"
    tifffile.imwrite(
        fpath, np.zeros(PLANE_SHAPE, dtype=np.uint8), photometric="minisblack"
    )
    assert resolve_reader(fpath) is TiffReader


def test_resolve_reader_ome_tiff_without_ome_in_name_keeps_its_metadata(tmp_path):
    from bioio_ome_tiff import Reader as OMETiffReader

    fpath = tmp_path / "embedded.tif"
    tifffile.imwrite(
        fpath,
        np.zeros(PLANE_SHAPE, dtype=np.uint8),
        ome=True,
        metadata={"axes": "ZYX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5},
    )
    assert resolve_reader(fpath) is OMETiffReader


def test_resolve_reader_invalid_ome_metadata_warns(tmp_path):
    from bioio_tifffile import Reader as TiffReader

    fpath = tmp_path / "invalid.ome.tif"
    tifffile.imwrite(
        fpath,
        np.zeros(PLANE_SHAPE, dtype=np.uint8),
        photometric="minisblack",
        description=f'<OME xmlns="{OME_NS}"><Image ID="bad"><Pixels/></Image></OME>',
        metadata=None,
    )
    with pytest.warns(UserWarning, match="could not validate"):
        assert resolve_reader(fpath) is TiffReader


def test_resolve_reader_malformed_tiff_defers_error_to_load(tmp_path):
    from bioio_tifffile import Reader as TiffReader

    # Truncated BigTIFF header: tifffile raises struct.error, not TiffFileError
    fpath = tmp_path / "x.tif"
    fpath.write_bytes(b"II+\x00\x08\x00\x00\x00" + b"\x00" * 4)
    assert resolve_reader(fpath) is TiffReader


def test_resolve_reader_binary_only_member_reads_the_fileset_via_bioformats(
    tmp_path, fake_module, fake_scyjava_config
):
    module = fake_module("bioio_bioformats", reader=object())
    members, _ = write_binary_only_fileset(tmp_path)
    assert resolve_reader(members[0]) is module.Reader


def test_resolve_reader_binary_only_member_staged_as_symlink_finds_companion(
    tmp_path, fake_module, fake_scyjava_config
):
    # Segment-Flow stages each image alone as a symlink in a work dir
    module = fake_module("bioio_bioformats", reader=object())
    data, work = tmp_path / "data", tmp_path / "work"
    data.mkdir()
    work.mkdir()
    members, _ = write_binary_only_fileset(data)
    staged = work / members[0].name
    staged.symlink_to(members[0])
    assert resolve_reader(staged) is module.Reader


def test_resolve_reader_binary_only_member_without_bioformats_warns(
    tmp_path, without_bioformats
):
    from bioio_tifffile import Reader as TiffReader

    members, companion = write_binary_only_fileset(tmp_path)
    with pytest.warns(UserWarning, match=companion.name) as record:
        assert resolve_reader(members[0]) is TiffReader
    assert "aiod_utils[bioformats]" in str(record[0].message)


def test_resolve_reader_binary_only_member_with_missing_companion_warns(
    tmp_path, fake_module, fake_scyjava_config
):
    from bioio_tifffile import Reader as TiffReader

    # Bio-Formats can't do better than tifffile without the companion
    fake_module("bioio_bioformats", reader=object())
    members, companion = write_binary_only_fileset(tmp_path)
    companion.unlink()
    with pytest.warns(UserWarning, match="not found"):
        assert resolve_reader(members[0]) is TiffReader


def test_resolve_reader_binary_only_pointer_without_companion_name_warns(
    tmp_path, fake_module, fake_scyjava_config
):
    from bioio_tifffile import Reader as TiffReader

    fake_module("bioio_bioformats", reader=object())
    fpath = tmp_path / "member.tif"
    tifffile.imwrite(
        fpath,
        np.zeros(PLANE_SHAPE, dtype=np.uint8),
        photometric="minisblack",
        description=f'<OME xmlns="{OME_NS}"><BinaryOnly UUID="urn:uuid:1"/></OME>',
        metadata=None,
    )
    with pytest.warns(UserWarning, match="does not name the companion"):
        assert resolve_reader(fpath) is TiffReader


# ── filesets: one entry point per image ─────────────────────────────────────


def test_fileset_entry_point_of_member_is_its_companion(tmp_path):
    members, companion = write_binary_only_fileset(tmp_path)
    assert fileset_entry_point(members[1]) == companion
    assert fileset_entry_point(companion) == companion


def test_fileset_entry_point_keeps_member_without_companion(tmp_path):
    # Nothing else could read the fileset, so the member is all there is
    members, companion = write_binary_only_fileset(tmp_path)
    companion.unlink()
    assert fileset_entry_point(members[0]) == members[0]


def write_multi_file_ome_tiff(directory, n_channels=2, image_name="multi"):
    """
    Multi-file OME-TIFF without a companion: one file per channel, each
    embedding the full OME-XML, whose TiffData names every file of the set.
    """
    uuids = [f"urn:uuid:{uuid.uuid4()}" for _ in range(n_channels)]
    files = [directory / f"set_C{c}.ome.tif" for c in range(n_channels)]
    tiff_data = "".join(
        f'<TiffData FirstC="{c}" FirstZ="0" FirstT="0" IFD="0" '
        f'PlaneCount="{PLANE_SHAPE[0]}">'
        f'<UUID FileName="{f.name}">{uuids[c]}</UUID></TiffData>'
        for c, f in enumerate(files)
    )
    channels = "".join(
        f'<Channel ID="Channel:0:{c}" SamplesPerPixel="1"/>' for c in range(n_channels)
    )
    for c, f in enumerate(files):
        omexml = (
            f'<?xml version="1.0" encoding="UTF-8"?>'
            f'<OME xmlns="{OME_NS}" UUID="{uuids[c]}">'
            f'<Image ID="Image:0" Name="{image_name}">'
            '<Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" '
            f'SizeX="{PLANE_SHAPE[2]}" SizeY="{PLANE_SHAPE[1]}" '
            f'SizeZ="{PLANE_SHAPE[0]}" SizeC="{n_channels}" SizeT="1">'
            f"{channels}{tiff_data}</Pixels></Image></OME>"
        )
        tifffile.imwrite(
            f,
            np.full(PLANE_SHAPE, c + 1, dtype=np.uint16),
            description=omexml,
            metadata=None,
            photometric="minisblack",
        )
    return files


def write_tiff(path):
    tifffile.imwrite(
        path, np.zeros(PLANE_SHAPE, dtype=np.uint8), photometric="minisblack"
    )
    return path


def test_fileset_entry_point_of_multi_file_ome_tiff_is_its_first_file(tmp_path):
    files = write_multi_file_ome_tiff(tmp_path, n_channels=3)
    assert {fileset_entry_point(f) for f in files} == {files[0]}


def test_fileset_entry_point_of_master_file_set_is_its_master(tmp_path):
    # The master holds the full metadata, which need not list it first; the
    # other files embed only a pointer to it
    files = write_multi_file_ome_tiff(tmp_path, n_channels=3)
    master = files[1]
    for f in (files[0], files[2]):
        with tifffile.TiffFile(f) as tif:
            root = ET.fromstring(tif.pages.first.description)
        tifffile.tiffcomment(
            f,
            f'<OME xmlns="{OME_NS}" UUID="{root.get("UUID")}">'
            f'<BinaryOnly MetadataFile="{master.name}" UUID="urn:uuid:{uuid.uuid4()}"/>'
            "</OME>",
        )
    assert {fileset_entry_point(f) for f in files} == {master}
    assert group_images(files).images == [master]
    img = load_image(master)
    assert [int(img.get_image_data("ZYX", C=c).max()) for c in range(3)] == [1, 2, 3]


def test_multi_file_ome_tiff_reads_whole_set_from_any_file(tmp_path):
    # So its files need not go to Bio-Formats, unlike binary-only members
    files = write_multi_file_ome_tiff(tmp_path)
    for f in files:
        img = load_image(f)
        assert [int(img.get_image_data("ZYX", C=c).max()) for c in range(2)] == [1, 2]


def test_multi_file_ome_tiff_staged_as_symlink_reads_whole_set(tmp_path):
    # tifffile looks for the set's other files next to the path it opens, and
    # zeroes the planes it can't find rather than failing
    data, work = tmp_path / "data", tmp_path / "work"
    data.mkdir()
    work.mkdir()
    files = write_multi_file_ome_tiff(data)
    (staged := work / files[0].name).symlink_to(files[0])
    img = load_image(staged)
    assert [int(img.get_image_data("ZYX", C=c).max()) for c in range(2)] == [1, 2]


def test_group_images_collapses_filesets_and_keeps_loose_images(tmp_path):
    members, companion = write_binary_only_fileset(tmp_path, n_channels=3)
    multi = write_multi_file_ome_tiff(tmp_path)
    plain = write_tiff(tmp_path / "plain.tif")
    groups = group_images([*members, plain, *multi, companion])
    assert groups.images == [companion, plain, multi[0]]
    assert groups.skipped == {}


def test_group_images_member_only_selection_resolves_to_companion(tmp_path):
    members, companion = write_binary_only_fileset(tmp_path)
    assert group_images(members[1:]).images == [companion]


def test_group_images_matches_staged_member_to_listed_companion(tmp_path):
    data, work = tmp_path / "data", tmp_path / "work"
    data.mkdir()
    work.mkdir()
    members, companion = write_binary_only_fileset(data)
    staged = work / members[0].name
    staged.symlink_to(members[0])
    assert group_images([companion, staged]).images == [companion]


def test_group_images_skips_what_is_not_an_image(tmp_path):
    # e.g. a folder dialog over an export, which always has some of these
    plain = write_tiff(tmp_path / "plain.tif")
    for name in [".DS_Store", "notes.json"]:
        (tmp_path / name).write_text("{}")
    (tmp_path / "subdir").mkdir()
    groups = group_images(sorted(tmp_path.iterdir()))
    assert groups.images == [plain]
    assert groups.skipped == {
        tmp_path / ".DS_Store": "hidden file",
        tmp_path / "notes.json": "no reader for this file type",
        tmp_path / "subdir": "folder",
    }


PIXEL_FILES = (".tif", ".ids", ".dv")


@pytest.fixture
def fake_biofile(monkeypatch, fake_scyjava_config):
    """
    Stand-in for bffile.BioFile reporting fixed used files, recording which
    paths were opened (each open costs a JVM setId). Files with an extension
    in PIXEL_FILES hold pixels; the rest are metadata.
    """
    used, opened = {}, []

    class BioFile:
        def __init__(self, path, **kwargs):
            self.path = Path(path)

        def __enter__(self):
            opened.append(self.path.name)
            if self.path.name not in used:
                raise RuntimeError("loci.formats.FormatException")
            return self

        def __exit__(self, *args):
            pass

        def used_files(self, *, metadata_only=False):
            return [
                str(self.path.parent / f)
                for f in used[self.path.name]
                if not (metadata_only and f.endswith(PIXEL_FILES))
            ]

    module = types.ModuleType("bffile")
    module.BioFile = BioFile
    monkeypatch.setitem(sys.modules, "bffile", module)
    return used, opened


def test_group_images_claims_what_bioformats_entry_points_use(
    tmp_path, plugin_claims, fake_biofile
):
    used, opened = fake_biofile
    plugin_claims(
        {
            ".tif": ["bioio-tifffile"],
            ".xml": ["bioio-bioformats"],
            ".htd": ["bioio-bioformats"],
        }
    )
    plate = tmp_path / "Index.idx.xml"
    wells = [write_tiff(tmp_path / f"r01c0{i}f01p01-ch1sk1fk1fl1.tif") for i in (1, 2)]
    plate.write_text("<EvaluationInputData/>")
    loose = write_tiff(tmp_path / "loose.tif")
    stray = tmp_path / "settings.xml"
    stray.write_text("<settings/>")
    used[plate.name] = [plate.name, *(w.name for w in wells)]
    # No entry for settings.xml: Bio-Formats can't open it
    groups = group_images(sorted(tmp_path.iterdir()))
    assert groups.images == [plate, loose]
    assert groups.skipped == {stray: "Bio-Formats could not open it"}
    assert sorted(opened) == ["Index.idx.xml", "settings.xml"]


@pytest.mark.parametrize(
    "given", [["stack.ics", "stack.ids"], ["stack.ids", "stack.ics"], ["stack.ids"]]
)
@pytest.mark.parametrize(
    "listed", [["stack.ics", "stack.ids"], ["stack.ids", "stack.ics"]]
)
def test_group_images_bioformats_entry_point_ignores_input(
    tmp_path, plugin_claims, fake_biofile, given, listed
):
    used, opened = fake_biofile
    plugin_claims({".ics": ["bioio-bioformats"], ".ids": ["bioio-bioformats"]})
    for name in ("stack.ics", "stack.ids"):
        (tmp_path / name).touch()
        used[name] = listed
    groups = group_images([tmp_path / n for n in given])
    # The header, whichever order Bio-Formats lists the files in
    assert groups.images == [tmp_path / "stack.ics"]
    # The first file opened claims the other, which is not opened again
    assert opened == given[:1]


def test_group_images_bioformats_entry_point_is_never_a_side_file(
    tmp_path, plugin_claims, fake_biofile
):
    # e.g. DeltaVision's .log: metadata, but not something to open as an image
    used, _ = fake_biofile
    plugin_claims({".dv": ["bioio-bioformats"]})
    (img := tmp_path / "img.dv").touch()
    (tmp_path / "img.dv.log").touch()
    used[img.name] = ["img.dv.log", "img.dv"]
    assert group_images(sorted(tmp_path.iterdir())).images == [img]


def test_group_images_needs_no_bioformats_without_candidates(
    tmp_path, plugin_claims, fake_biofile
):
    # OME filesets and plain images are grouped without the JVM
    _, opened = fake_biofile
    plugin_claims({".tif": ["bioio-tifffile"], ".xml": ["bioio-bioformats"]})
    write_binary_only_fileset(tmp_path)
    write_tiff(tmp_path / "plain.tif")
    assert len(group_images(sorted(tmp_path.iterdir())).images) == 2
    assert opened == []


@pytest.mark.parametrize("ext", [".nd2", ".czi", ".lif"])
def test_group_images_never_opens_dedicated_formats(
    tmp_path, plugin_claims, fake_biofile, ext
):
    _, opened = fake_biofile
    plugin_claims({ext: ["bioio-bioformats"]})
    p = tmp_path / f"img{ext}"
    p.touch()
    assert group_images([p]).images == [p]
    assert opened == []


def test_group_images_keeps_files_another_reader_reads_first(
    tmp_path, plugin_claims, fake_biofile
):
    # Bio-Formats can't open it (no entry in the fake), but tifffile reads it
    _, opened = fake_biofile
    plugin_claims({".lsm": ["bioio-tifffile", "bioio-bioformats"]})
    (p := tmp_path / "img.lsm").touch()
    groups = group_images([p])
    assert groups.images == [p]
    assert groups.skipped == {}
    assert opened == []


# ── OME-Zarr: a folder that is one image ────────────────────────────────────


def write_ome_zarr(path, n_channels=2, zarr_format=3):
    from bioio.writers import OMEZarrWriter

    data = np.stack([np.full(PLANE_SHAPE, c + 1, np.uint16) for c in range(n_channels)])
    OMEZarrWriter(
        store=str(path),
        level_shapes=data.shape,
        dtype=data.dtype,
        axes_names=["c", "z", "y", "x"],
        zarr_format=zarr_format,
    ).write_full_volume(data)
    return path


def write_bioformats2raw(root, n_series=1):
    """bioformats2raw's layout: a root group marking it, one image per series."""
    root.mkdir()
    (root / "zarr.json").write_text(
        '{"zarr_format": 3, "node_type": "group", "attributes": '
        '{"ome": {"version": "0.5", "bioformats2raw.layout": 3}}}'
    )
    for i in range(n_series):
        write_ome_zarr(root / str(i), n_channels=i + 1)
    return root


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_images_in_folder_picked_ome_zarr_is_one_image(tmp_path, zarr_format):
    store = write_ome_zarr(tmp_path / "cells.ome.zarr", zarr_format=zarr_format)
    assert images_in_folder(store).images == [store]


def test_images_in_folder_keeps_zarr_children_whole(tmp_path):
    store = write_ome_zarr(tmp_path / "cells.zarr")
    plain = write_tiff(tmp_path / "plain.tif")
    unnamed = write_ome_zarr(tmp_path / "no_suffix")
    groups = images_in_folder(tmp_path)
    assert groups.images == [store, plain]
    assert groups.skipped == {
        unnamed: "Zarr store without a .zarr suffix, which an image ID needs"
    }


def test_plain_ome_zarr_id_is_unchanged(tmp_path):
    store = write_ome_zarr(tmp_path / "cells.ome.zarr")
    assert get_image_id(store).value == "cells_ome_zarr"


def test_bioformats2raw_root_reads_its_first_series(tmp_path):
    root = write_bioformats2raw(tmp_path / "slide.zarr")
    img = load_image(root)
    assert img.dims.C == 1
    assert get_image_id(root).value == "slide_zarr"
    assert images_in_folder(tmp_path).images == [root]


def test_bioformats2raw_root_with_several_series_warns(tmp_path):
    root = write_bioformats2raw(tmp_path / "plate.zarr", n_series=2)
    with pytest.warns(UserWarning, match="holds 2 images"):
        load_image(root)


def test_load_image_warns_when_only_the_first_scene_is_used(tmp_path, monkeypatch):
    fpath = write_tiff(tmp_path / "multi.tif")
    monkeypatch.setattr(
        io_mod,
        "BioImage",
        lambda path, reader: types.SimpleNamespace(scenes=("a", "b")),
    )
    with pytest.warns(UserWarning, match="only the first is used"):
        load_image(fpath)


def test_load_image_names_the_companion_when_a_member_fails(
    tmp_path, fake_module, fake_scyjava_config, monkeypatch
):
    class Bioformats:
        pass

    fake_module("bioio_bioformats", reader=Bioformats)
    members, companion = write_binary_only_fileset(tmp_path)

    def fail(path, reader):
        raise UnsupportedFileFormatError("bf", str(path))

    monkeypatch.setattr(io_mod, "BioImage", fail)
    with pytest.raises(UnsupportedFileFormatError) as exc_info:
        load_image(members[0])
    assert companion.name in "".join(exc_info.value.__notes__)


# ── get_image_id: one ID per dataset, whichever file is given ───────────────


def test_get_image_id_follows_excluded_extensions(plugin_claims):
    plugin_claims(
        {
            ".csv": ["bioio-bioformats"],
            ".xml": ["bioio-bioformats"],
            ".vsi": ["bioio-bioformats"],
        }
    )
    assert get_image_id("slide.vsi").value == "slide_vsi"
    # Probed by content, so it may be an image
    assert get_image_id("Prairie_001.xml").value == "Prairie_001_xml"
    with pytest.raises(ValueError, match="unrecognized extension"):
        get_image_id("table.csv")


def test_get_image_id_keeps_excluded_extension_other_plugins_claim(plugin_claims):
    plugin_claims({".csv": ["bioio-bioformats", "bioio-table"]})
    assert get_image_id("table.csv").value == "table_csv"


def test_get_image_id_of_fileset_is_the_same_from_every_file(tmp_path):
    members, companion = write_binary_only_fileset(tmp_path)
    ids = {get_image_id(p).value for p in [*members, companion]}
    assert ids == {"Position 1_companion_ome"}


def test_get_image_id_tells_apart_filesets_sharing_a_companion_name(tmp_path):
    # Leica/Viventis name every position's companion ome-tiff.companion.ome
    ids = []
    for position in ["Position 1", "Position 2"]:
        folder = tmp_path / position
        folder.mkdir()
        _, companion = write_binary_only_fileset(
            folder, companion_name="ome-tiff.companion.ome"
        )
        companion.write_text(companion.read_text().replace("Position 1", position))
        ids.append(get_image_id(companion).value)
    assert ids == ["Position 1_companion_ome", "Position 2_companion_ome"]


def test_get_image_id_of_unnamed_fileset_falls_back_to_its_folder(tmp_path):
    folder = tmp_path / "Run 3"
    folder.mkdir()
    members, companion = write_binary_only_fileset(folder)
    companion.write_text(companion.read_text().replace(' Name="Position 1"', ""))
    assert get_image_id(members[0]).value == "Run 3_companion_ome"


def test_get_image_id_of_plate_is_the_plate_name(tmp_path):
    # A plate's Images name single fields (e.g. "Well A01, Field #00")
    members, companion = write_binary_only_fileset(tmp_path)
    companion.write_text(
        companion.read_text().replace(
            "<Image ", '<Plate ID="Plate:0" Name="Plate 7" /><Image '
        )
    )
    assert {get_image_id(p).value for p in [*members, companion]} == {
        "Plate 7_companion_ome"
    }


def test_get_image_id_of_unnamed_plate_falls_back_to_its_image_name(tmp_path):
    members, companion = write_binary_only_fileset(tmp_path)
    companion.write_text(
        companion.read_text().replace("<Image ", '<Plate ID="Plate:0" /><Image ')
    )
    assert get_image_id(companion).value == "Position 1_companion_ome"


def test_get_image_id_parses_companion_with_bom(tmp_path):
    # As the real Leica/Viventis exports are written
    members, companion = write_binary_only_fileset(tmp_path)
    companion.write_bytes(b"\xef\xbb\xbf" + companion.read_bytes())
    assert get_image_id(members[0]).stem == "Position 1"


def test_get_image_id_makes_metadata_names_safe_for_file_names(tmp_path):
    members, companion = write_binary_only_fileset(tmp_path)
    companion.write_text(companion.read_text().replace("Position 1", "Well A1: 1/2"))
    assert get_image_id(companion).stem == "Well A1_ 1_2"


def test_get_image_id_of_fixed_name_entry_point_is_its_folder(plugin_claims):
    plugin_claims({".xml": ["bioio-bioformats"]})
    assert get_image_id("/plates/Plate 7/Index.idx.xml").value == "Plate 7_xml"
    assert get_image_id("/run/MeasurementResult.xml").value == "run_xml"


def test_get_image_id_of_single_files_is_unchanged(tmp_path):
    ome = tmp_path / "cells.ome.tif"
    tifffile.imwrite(ome, np.zeros((4, 4), np.uint8), ome=True)
    assert get_image_id(ome).value == "cells_ome_tif"
    assert get_image_id(write_tiff(tmp_path / "plain.tif")).value == "plain_tif"
    # Mask names are predicted for paths that need not exist
    assert get_image_id("/nowhere/cells.tif").value == "cells_tif"


def test_jpeg_gets_an_id_and_groups_like_jpg(tmp_path):
    import imageio.v3 as iio

    paths = [tmp_path / "a.jpeg", tmp_path / "b.jpg"]
    for p in paths:
        iio.imwrite(p, np.zeros((4, 4), np.uint8))
    assert [get_image_id(p).value for p in paths] == ["a_jpeg", "b_jpg"]
    groups = group_images(paths)
    assert groups.images == paths
    assert groups.skipped == {}


def test_get_image_id_of_multi_file_ome_tiff_is_the_same_from_every_file(tmp_path):
    files = write_multi_file_ome_tiff(tmp_path, image_name="tile scan")
    assert {get_image_id(f).value for f in files} == {"tile scan_ome_tif"}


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
    # Segment-Flow stages each entry point alone as a symlink in a work dir
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    staged = []
    for entry_point in [members[0], companion]:
        (link := work_dir / entry_point.name).symlink_to(entry_point)
        staged.append(link)
    for entry_point in [*members, companion, *staged]:
        img = load_image(entry_point)
        assert len(members) == img.dims.C, entry_point.name
        assert tuple(img.physical_pixel_sizes) == (2.0, 0.5, 0.5), entry_point.name
        channel_values = [
            int(img.get_image_data("ZYX", C=c).max()) for c in range(img.dims.C)
        ]
        assert channel_values == [1, 2], entry_point.name


@pytest.mark.skipif(
    not os.environ.get("AIOD_TEST_BIOFORMATS_FETCH"),
    reason="Needs Java and the Bio-Formats jars; set AIOD_TEST_BIOFORMATS_FETCH=1",
)
def test_group_images_claims_bioformats_multi_file_datasets(tmp_path):
    # ICS v1 keeps its header (.ics) and pixels (.ids) in separate files, and
    # only Bio-Formats knows they belong together
    pytest.importorskip("bioio_bioformats")
    rows = [
        ["ics_version", "1.0"],
        ["filename", "stack"],
        ["layout", "parameters", "3"],
        ["layout", "order", "bits", "x", "y"],
        ["layout", "sizes", "16", "8", "6"],
        ["layout", "coordinates", "video"],
        ["layout", "significant_bits", "16"],
        ["representation", "format", "integer"],
        ["representation", "sign", "unsigned"],
        ["representation", "compression", "uncompressed"],
        ["representation", "byte_order", "1", "2"],
        ["end"],
    ]
    header = tmp_path / "stack.ics"
    header.write_text("\t\n" + "\n".join("\t".join(r) for r in rows) + "\n")
    (tmp_path / "stack.ids").write_bytes(np.arange(48, dtype="<u2").tobytes())
    plain = write_tiff(tmp_path / "plain.tif")
    groups = group_images(sorted(tmp_path.iterdir()))
    assert groups.images == [plain, header]
    assert load_image(header).dims.X == 8


# ── chunk_dims ────────────────────────────────────────────────────────────────


def test_load_image_chunk_dims_one_chunk_per_plane(tmp_path):
    import numpy as np
    import tifffile

    from aiod_utils.io import load_image

    path = tmp_path / "stack.tiff"
    tifffile.imwrite(path, np.zeros((5, 8, 9), np.uint8), photometric="minisblack")
    default = load_image(path).get_image_dask_data("ZYX")
    per_plane = load_image(path, chunk_dims=["Y", "X"]).get_image_dask_data("ZYX")
    assert default.chunksize == (5, 8, 9)
    assert per_plane.chunksize == (1, 8, 9)


def test_load_image_chunk_dims_ignored_by_readers_without_it(tmp_path):
    import numpy as np

    from aiod_utils.io import load_image, save_image

    path = tmp_path / "stack.ome.zarr"
    save_image(np.zeros((1, 5, 8, 9), np.uint8), path, dim_order="CZYX")
    # bioio-ome-zarr's Reader has no chunk_dims; passing it must not break loading
    assert load_image(path, chunk_dims=["Y", "X"]).get_image_dask_data("ZYX").shape == (5, 8, 9)
