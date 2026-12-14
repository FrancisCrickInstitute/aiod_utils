import functools
import importlib
import inspect
import json
import logging
import os
import sys
import warnings
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Container, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import dask.array as da
import numpy as np
import pandas as pd
from bioio import BioImage, writers
from bioio.plugins import PluginEntry, get_plugins
from bioio_base.exceptions import (
    InvalidDimensionOrderingError,
    UnsupportedFileFormatError,
)
from bioio_base.reader import Reader

PathLike = str | Path
ImageLike = BioImage | np.ndarray | da.Array

# Separates the (image, preprocessing) prefix from the run hash in mask names
MASK_SEPARATOR = "_masks_"
# Marks the mask combined across every substack, as opposed to one substack
COMBINED_MASK_SUFFIX = "_all"

# Unpinned, bffile resolves Bio-Formats to Maven's floating RELEASE (which can
# be a release candidate), so napari and every pipeline env could read the same
# file with different versions, and resolving it needs network.
# Set version at import rather than lazily because bioio plugin discovery can import
# bffile, which reads this env var at its own import time.
BIOFORMATS_VERSION = "8.5.0"
os.environ.setdefault("BIOFORMATS_VERSION", BIOFORMATS_VERSION)


def _configure_bioformats_jvm() -> None:
    """Must run before the JVM starts; scyjava ignores later config changes."""
    import scyjava.config

    # scyjava hands jgo its own cache dir (default ~/.jgo), so jgo's
    # JGO_CACHE_DIR is otherwise ignored. Resolved envs there hold hardlinks or
    # full copies of every jar, so shared deployments need it off small home dirs
    if cache_dir := os.environ.get("JGO_CACHE_DIR"):
        scyjava.config.set_cache_dir(cache_dir)
    # scyjava's default ("always") ignores JAVA_HOME and downloads its own JRE
    # into ~/.cache/cjdk, even when the env ships one (e.g. conda openjdk).
    # BFF_JAVA_FETCH is bffile's own control for this, but bffile only applies it
    # alongside a vendor/version constraint, so honour it here unconditionally
    scyjava.config.set_java_constraints(
        fetch=os.environ.get("BFF_JAVA_FETCH") or "auto"
    )


def prefetch_bioformats() -> str:
    """
    Deployment-time entry point only: nothing in aiod_utils calls this, and
    reading images never needs it.

    Invoked only by external setup tooling (e.g. Segment-Flow's prebuild,
    via ``python -c "from aiod_utils.io import prefetch_bioformats;
    prefetch_bioformats()"``) to warm a shared jgo/Maven cache ahead of time,
    so that later reads on compute nodes need neither network nor a writable
    cache. Without it, reads still work but fetch the jars on first use, and
    several processes doing that first fetch at once can fail (jgo does no
    locking), e.g. parallel pipeline tasks on a cold cache.

    Starts the JVM with the same configuration reading uses, so it resolves
    the same Bio-Formats version reads will ask for, and returns that
    version.
    """
    # Importing registers bffile's Bio-Formats Maven endpoint with scyjava
    import bioio_bioformats  # noqa: F401
    import scyjava

    _configure_bioformats_jvm()
    if not scyjava.jvm_started():
        scyjava.start_jvm()
    return str(scyjava.jimport("loci.formats.FormatTools").VERSION)


# Bio-Formats claims these for tabular text or plain documents, so a file with
# one is rarely an image to segment, and probing it would start the JVM for e.g.
# every CSV dropped in napari. .xml is not here: it is the entry point of
# several multi-file formats (e.g. Operetta), so Bio-Formats probes its content
EXCLUDED_EXTENSIONS = frozenset({".txt", ".csv", ".html"})
BIOFORMATS_PLUGIN = "bioio-bioformats"
# Extensions bioio's plugins don't register as one, which must still match whole
_EXTRA_EXTENSIONS = {
    # bioio-ome-zarr only lists .zarr
    ".ome.zarr": ("bioio-ome-zarr",),
    # Bio-Formats only lists .ome, which would leave ".companion" in the stem,
    # and listing it here gives companions an ID even without the extra
    ".companion.ome": (BIOFORMATS_PLUGIN,),
    # bioio-imageio only lists .jpg, but it reads .jpeg too
    ".jpeg": ("bioio-imageio",),
}
# Formats with their own plugin are preferred over Bio-Formats
# Formalise this to avoid premature spin up of Java and ensuing lag
_DEDICATED_READERS = {
    ".zarr": "bioio_ome_zarr",
    ".jpg": "bioio_imageio",
    ".jpeg": "bioio_imageio",
    ".png": "bioio_imageio",
    ".nd2": "bioio_nd2",
    ".czi": "bioio_czi",
    ".lif": "bioio_lif",
}

COMPANION_EXT = ".companion.ome"
# Entry points whose file name is fixed by their format, so it says nothing
# about the dataset; the folder holding it names the dataset instead
_FIXED_NAME_ENTRY_POINTS = frozenset(
    {
        "index.idx.xml",  # Operetta / Harmony
        "index.ref.xml",
        "index.xml",
        "measurementresult.xml",  # CellVoyager
        "measurementresult.ome.xml",
    }
)
# Not valid in file names on every OS a mask can be written on (napari runs
# on Windows too), and metadata-derived names are free text
_UNSAFE_NAME_CHARS = str.maketrans(dict.fromkeys('<>:"/\\|?*', "_"))

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ReaderTable:
    # Extension -> names of the plugins that may read it, in bioio's order
    by_ext: dict[str, tuple[str, ...]]
    entries: dict[str, PluginEntry]


@functools.cache
def _reader_table() -> _ReaderTable:
    """
    Installed bioio plugins by extension, minus Bio-Formats' excluded claims.

    Cached because get_plugins(use_cache=True) is fixed for the process anyway,
    and this is hit per path by napari and Segment-Flow.
    """
    by_ext, entries = {}, {}
    for ext, plugins in get_plugins(use_cache=True).items():
        # _match_extension only looks up suffixes that start at a dot
        if not ext.startswith("."):
            ext = "." + ext
        names = []
        for plugin in plugins:
            name = plugin.entrypoint.name
            entries.setdefault(name, plugin)
            if not (ext in EXCLUDED_EXTENSIONS and name == BIOFORMATS_PLUGIN):
                names.append(name)
        if names:
            # Merged, in case a plugin lists both "ext" and ".ext"
            by_ext[ext] = tuple(dict.fromkeys((*by_ext.get(ext, ()), *names)))
    for ext, names in _EXTRA_EXTENSIONS.items():
        by_ext.setdefault(ext, names)
    return _ReaderTable(by_ext=by_ext, entries=entries)


def _match_extension(fname: str) -> str | None:
    """Longest readable extension ``fname`` ends with (e.g. .ome.tiff over .tiff)."""
    by_ext = _reader_table().by_ext
    fname = fname.lower()
    # Leftmost dot first gives the longest candidate
    dot = fname.find(".")
    while dot != -1:
        if fname[dot:] in by_ext:
            return fname[dot:]
        dot = fname.find(".", dot + 1)
    return None


def _bioformats_reader() -> type[Reader]:
    from bioio_bioformats import Reader as BioformatsReader

    _configure_bioformats_jvm()
    return BioformatsReader


def _bioformats_path(fpath: Path) -> Path:
    """
    Bio-Formats finds the rest of a multi-file image (e.g. a companion's
    member TIFFs) relative to the path it is given, and both its probe and its
    read fail when that is a symlink staged alone, as Segment-Flow does.
    """
    return fpath.resolve()


def _is_bioformats(reader: type[Reader]) -> bool:
    # A Bio-Formats reader class implies its module is already imported, so
    # this never imports the optional (heavy) extra itself
    module = sys.modules.get("bioio_bioformats")
    return module is not None and issubclass(reader, module.Reader)


class _TiffInfo(NamedTuple):
    is_ome: bool
    binary_only: bool
    # Companion of a binary-only member, relative to the member's directory
    metadata_file: str | None = None
    # Files a multi-file OME-TIFF's metadata spreads its planes over, relative
    # to this file's directory (may include this file itself)
    files: tuple[str, ...] = ()
    # Name of the dataset per its metadata (see _ome_name), "" if unnamed
    name: str = ""


# NOTE: ome_types much slower and we only need a few attrs
# Also, some vendor exports (e.g. Leica) needed ome validation off
def _local_tag(elem: ET.Element) -> str:
    return elem.tag.rpartition("}")[2]


def _ome_name(root: ET.Element) -> str:
    """
    What an OME document calls its dataset: the first named Plate, else the
    first named Image (a plate's Images name single fields), else "".
    """
    for tag in ("Plate", "Image"):
        for elem in root:
            if _local_tag(elem) == tag and (name := elem.get("Name")):
                return name
    return ""


def _ome_files(root: ET.Element) -> tuple[str, ...]:
    """Files named by an OME document's TiffData, in document order."""
    names = (
        elem.get("FileName")
        for elem in root.iter()
        if _local_tag(elem) == "UUID" and elem.get("FileName")
    )
    return tuple(dict.fromkeys(names))


def _stat_key(fpath: Path) -> tuple[str, int, int] | None:
    """Cache key that changes whenever the file does, or None if it's missing."""
    try:
        stat = fpath.stat()
    except OSError:
        return None
    return str(fpath), stat.st_mtime_ns, stat.st_size


def _inspect_tiff(fpath: Path) -> _TiffInfo | None:
    """
    What a TIFF's embedded metadata says about how to read it, or None if it
    can't be opened.

    Binary-only OME-TIFF members embed just a pointer to a companion file,
    which holds the scale and the layout of the whole fileset (e.g. one file
    per channel).

    We cache this in _inspect_tiff_at as get_image_id calls this for every TIFF and napari calls that
    per path repeatedly.
    """
    if (key := _stat_key(fpath)) is None:
        return None
    return _inspect_tiff_at(key)


@functools.lru_cache(maxsize=4096)
def _inspect_tiff_at(key: tuple[str, int, int]) -> _TiffInfo | None:
    import tifffile

    fpath = Path(key[0])

    try:
        with tifffile.TiffFile(fpath) as tif:
            if not tif.is_ome:
                return _TiffInfo(is_ome=False, binary_only=False)
            omexml = tif.pages.first.description
    # Malformed files raise far more than TiffFileError
    # Guessing must not be where they fail: the caller
    # may be napari's reader hook, which only expects "no reader"
    except Exception:  # noqa: BLE001
        return None
    try:
        root = ET.fromstring(omexml)
    except ET.ParseError:
        return _TiffInfo(is_ome=True, binary_only=False)
    for elem in root:
        if _local_tag(elem) == "BinaryOnly":
            return _TiffInfo(
                is_ome=True,
                binary_only=True,
                metadata_file=elem.get("MetadataFile") or None,
            )
    return _TiffInfo(
        is_ome=True, binary_only=False, files=_ome_files(root), name=_ome_name(root)
    )


class _CompanionInfo(NamedTuple):
    # See _ome_name
    name: str
    # Relative to the companion's directory
    files: tuple[str, ...]


def _read_companion(fpath: Path) -> _CompanionInfo | None:
    """What an OME companion file describes, or None if it can't be parsed."""
    if (key := _stat_key(fpath)) is None:
        return None
    return _read_companion_at(key)


@functools.lru_cache(maxsize=1024)
def _read_companion_at(key: tuple[str, int, int]) -> _CompanionInfo | None:
    try:
        root = ET.fromstring(Path(key[0]).read_bytes())
    except (OSError, ET.ParseError):
        return None
    return _CompanionInfo(name=_ome_name(root), files=_ome_files(root))


def _sibling_path(fpath: Path, name: str) -> Path:
    """
    A file an OME-TIFF names (its companion, or another file of its set),
    which the spec makes relative to the naming file. Prefer the path as
    given, so it compares equal to the same file listed directly, but fall
    back to the symlink's target dir as Segment-Flow stages each image alone
    as a symlink in a work dir.
    """
    sibling = fpath.parent / name
    if sibling.is_file() or not fpath.is_symlink():
        return sibling
    return fpath.resolve().parent / name


def _binary_only_companion(fpath: Path) -> Path | None:
    """The existing companion of a binary-only OME-TIFF member, if it is one."""
    if not fpath.name.lower().endswith((".tif", ".tiff")):
        return None
    info = _inspect_tiff(fpath)
    if info is None or not info.binary_only or info.metadata_file is None:
        return None
    companion = _sibling_path(fpath, info.metadata_file)
    return companion if companion.is_file() else None


def _resolve_binary_only_reader(fpath: Path, metadata_file: str | None) -> type[Reader]:
    from bioio_tifffile import Reader as TiffReader

    fallback = (
        "Reading it as a plain TIFF, so its scale is unreliable and other "
        "channels are missing."
    )
    if metadata_file is None:
        warnings.warn(
            f"{fpath.name} is a binary-only OME-TIFF, but does not name the "
            f"companion file holding its metadata. {fallback}",
            stacklevel=4,
        )
        return TiffReader
    companion = _sibling_path(fpath, metadata_file)
    message = (
        f"{fpath.name} is a binary-only OME-TIFF: its scale and the rest of "
        f"its fileset (e.g. other channels) are described in {companion.name}"
    )
    if not companion.is_file():
        warnings.warn(f"{message}, which was not found. {fallback}", stacklevel=4)
        return TiffReader
    try:
        # Bio-Formats follows the pointer, so this reads the whole fileset,
        # the same as opening the companion itself
        return _bioformats_reader()
    except ModuleNotFoundError:
        warnings.warn(
            f"{message}, which needs aiod_utils[bioformats] to read. {fallback}",
            stacklevel=4,
        )
        return TiffReader


def _resolve_tiff_reader(fpath: Path) -> type[Reader]:
    from bioio_ome_tiff import Reader as OMETiffReader
    from bioio_tifffile import Reader as TiffReader

    info = _inspect_tiff(fpath)
    if info is None:
        # Missing or unreadable files keep the extension's reader, so the
        # error surfaces where they are loaded
        is_ome_name = fpath.name.lower().endswith((".ome.tiff", ".ome.tif"))
        return OMETiffReader if is_ome_name else TiffReader
    if not info.is_ome:
        return TiffReader
    if info.binary_only:
        return _resolve_binary_only_reader(fpath, info.metadata_file)
    # Images can be OME-TIFF without the .ome in their name, and tifffile
    # would drop their metadata, so defer to OME-TIFF
    try:
        if OMETiffReader.is_supported_image(str(fpath)):
            return OMETiffReader
    # Invalid OME-XML surfaces as XML, pydantic or OSError, whichever
    # ome-types hits first; all of them mean the same here
    except Exception as e:  # noqa: BLE001
        log.debug("bioio-ome-tiff rejected %s: %s", fpath, e)
    warnings.warn(
        f"{fpath.name} has OME metadata that bioio-ome-tiff could not validate. "
        "Reading it as a plain TIFF, so its physical pixel sizes and channel "
        "names are probably lost.",
        stacklevel=3,
    )
    return TiffReader


def _probe_plugins(fpath: Path) -> type[Reader] | None:
    """
    First installed plugin, in bioio's order, whose reader accepts the file.

    Mirrors BioImage.determine_plugin, but over the filtered extension table,
    and configures the JVM before Bio-Formats' probe can start it.
    """
    table = _reader_table()
    ext = _match_extension(fpath.name)
    if ext is None:
        return None
    for name in table.by_ext[ext]:
        # _EXTRA_EXTENSIONS can name plugins that aren't installed
        if (entry := table.entries.get(name)) is None:
            continue
        reader = entry.metadata.get_reader()
        probe_path = fpath
        if name == BIOFORMATS_PLUGIN:
            _configure_bioformats_jvm()
            probe_path = _bioformats_path(fpath)
        try:
            if reader.is_supported_image(str(probe_path)):
                return reader
        except FileNotFoundError:
            raise
        except UnsupportedFileFormatError:
            pass  # Declined, so try the next plugin
        # As bioio does: one plugin's broken probe must not hide another's
        except Exception as e:  # noqa: BLE001
            log.warning("Reader %s could not check %s: %s", name, fpath, e)
    return None


def resolve_reader(fpath: PathLike) -> type[Reader] | None:
    """
    Reader class for an image, or None if no installed plugin should read it.

    This is the only reader detection to use: bioio's own (BioImage without a
    reader, or BioImage.determine_plugin) ignores EXCLUDED_EXTENSIONS and can
    start the JVM unconfigured.
    """
    fpath = Path(fpath)
    name = fpath.name.lower()
    try:
        if name.endswith((".tif", ".tiff")):
            return _resolve_tiff_reader(fpath)
        if (module := _DEDICATED_READERS.get(fpath.suffix.lower())) is not None:
            return importlib.import_module(module).Reader
    except ModuleNotFoundError as e:
        warnings.warn(
            f"Recommended reader plugin {e.name} for {fpath.name} not installed",
            stacklevel=2,
        )
    # Long tail of formats, or any other installed plugin (e.g. Bio-Formats)
    # when the dedicated one is missing
    return _probe_plugins(fpath)


def fileset_entry_point(img_path: PathLike) -> Path:
    """
    The file that stands for the whole image ``img_path`` belongs to.

    Any file of a multi-file OME-TIFF reads as the whole set, so one file
    stands for it: the companion or master file a binary-only member points
    at, or else the first file the set's metadata lists, which every file of
    the set lists the same.
    Anything else is its own entry point. For a batch of paths (e.g. a
    folder), use group_images, which also groups other multi-file formats.
    """
    img_path = Path(img_path)
    if (companion := _binary_only_companion(img_path)) is not None:
        return companion
    if not img_path.name.lower().endswith((".tif", ".tiff")):
        return img_path
    info = _inspect_tiff(img_path)
    if info is not None and not info.binary_only and len(info.files) > 1:
        first = _sibling_path(img_path, info.files[0])
        if first.is_file():
            # In a master-file set, a binary-only first file points at the master
            return _binary_only_companion(first) or first
    return img_path


def _is_zarr_store(path: Path) -> bool:
    return any((path / name).is_file() for name in (".zattrs", ".zgroup", "zarr.json"))


def _zarr_attrs(path: Path) -> dict:
    """
    Root attributes of a Zarr store (v2 .zattrs, or v3 zarr.json, whose OME
    attributes sit under "ome"), or {} if there are none.
    """
    for name in (".zattrs", "zarr.json"):
        try:
            doc = json.loads((path / name).read_text())
        except (OSError, ValueError):
            continue
        attrs = doc.get("attributes", {}) if name == "zarr.json" else doc
        return attrs.get("ome", attrs) if isinstance(attrs, dict) else {}
    return {}


def _bioformats2raw_series(path: Path) -> list[Path]:
    """
    Series of a bioformats2raw output (one OME-Zarr image per numbered
    subgroup), or [] if ``path`` isn't one. bioio-ome-zarr refuses the root
    of this layout but reads each series.
    """
    if "bioformats2raw.layout" not in _zarr_attrs(path):
        return []
    series = [p for p in path.iterdir() if p.name.isdigit() and _is_zarr_store(p)]
    return sorted(series, key=lambda p: int(p.name))


def _skip_reason(path: Path) -> str | None:
    """Why ``path`` is not an image (or part of one) to load, if it isn't."""
    name = path.name
    if name.startswith("."):
        return "hidden file"
    if not path.exists():
        return "not found"
    if path.is_dir():
        if name.lower().endswith(".zarr"):
            return None
        if _is_zarr_store(path):
            return "Zarr store without a .zarr suffix, which an image ID needs"
        return "folder"
    if _match_extension(name) is None:
        return "no reader for this file type"
    return None


def _wants_used_files(path: Path) -> bool:
    """
    Whether only Bio-Formats can tell which other files ``path`` uses
    """
    name = path.name.lower()
    if (
        path.is_dir()
        or name.endswith((".tif", ".tiff", COMPANION_EXT))
        or path.suffix.lower() in _DEDICATED_READERS
    ):
        return False
    ext = _match_extension(name)
    return ext is not None and _reader_table().by_ext[ext][0] == BIOFORMATS_PLUGIN


def _bioformats_datasets(
    paths: list[Path], claimed: Container[Path]
) -> Iterator[tuple[Path, tuple[Path, list[Path]] | None]]:
    """
    For each of ``paths``, the entry point and files of its dataset according
    to Bio-Formats, or None if it can't open it.

    Paths already in ``claimed`` (by resolved path) when reached are passed
    over, so a dataset is opened once however many of its files are given.
    """
    try:
        from bffile import BioFile
    except ModuleNotFoundError:
        return
    _configure_bioformats_jvm()
    for path in paths:
        if path.resolve() in claimed:
            continue
        try:
            with BioFile(_bioformats_path(path), meta=False) as bf:
                used = [Path(f) for f in bf.used_files()]
                headers = [Path(f) for f in bf.used_files(metadata_only=True)]
        # Bio-Formats raises many kinds of Java exception for files it can't read
        except Exception as e:  # noqa: BLE001
            log.info("Bio-Formats could not open %s: %s", path, e)
            yield path, None
            continue
        # A header file (e.g. .ics over .ids) is the same whichever file was
        # opened, but may be a side file (e.g. a .log) that isn't an image
        entry = next((f for f in (*headers, *used) if _wants_used_files(f)), path)
        yield path, (entry, used)


@dataclass(frozen=True)
class ImageGroups:
    """
    The images a set of paths holds: ``images`` are their entry points, one
    per image, and ``skipped`` maps each path that is not an image (or part
    of one) to why.
    """

    images: list[Path]
    skipped: dict[Path, str]


def group_images(img_paths: Iterable[PathLike]) -> ImageGroups:
    """
    Group paths (e.g. a folder's contents) into the images they make up.

    A multi-file dataset becomes one image, given by its entry point: an OME
    companion claims the TIFFs it names, the files of a multi-file OME-TIFF
    share one (see fileset_entry_point), and any other Bio-Formats entry
    point claims the files Bio-Formats says it uses. Every other readable
    path is an image of its own, and the rest are skipped. Only the
    Bio-Formats case starts the JVM, and only when such a file is present.
    """
    skipped: dict[Path, str] = {}
    candidates = []
    for p in map(Path, img_paths):
        if (reason := _skip_reason(p)) is not None:
            skipped[p] = reason
        else:
            candidates.append(p)
    # Members (by resolved path) -> the entry point that reads them
    claimed: dict[Path, Path] = {}

    def claim(entry: Path, files: Iterable[Path]) -> None:
        for f in files:
            claimed.setdefault(f.resolve(), entry)

    for p in candidates:
        if p.name.lower().endswith(COMPANION_EXT) and (info := _read_companion(p)):
            claim(p, (p.resolve().parent / f for f in info.files))
    unclaimed = [
        p for p in candidates if p.resolve() not in claimed and _wants_used_files(p)
    ]
    if unclaimed:
        given = {p.resolve(): p for p in candidates}
        for p, dataset in _bioformats_datasets(unclaimed, claimed):
            if dataset is None:
                skipped[p] = "Bio-Formats could not open it"
            else:
                entry, used = dataset
                claim(given.get(entry.resolve(), entry), used)
    entry_points: dict[Path, Path] = {}
    for p in candidates:
        if p in skipped:
            continue
        entry = claimed.get(p.resolve()) or fileset_entry_point(p)
        entry_points.setdefault(entry.resolve(), entry)
    return ImageGroups(images=list(entry_points.values()), skipped=skipped)


def images_in_folder(folder: PathLike) -> ImageGroups:
    """
    The images in a folder a user picked: the folder itself if it is one (an
    OME-Zarr), otherwise its contents grouped by group_images.
    """
    folder = Path(folder)
    if folder.name.lower().endswith(".zarr") and folder.is_dir():
        return ImageGroups(images=[folder], skipped={})
    return group_images(sorted(folder.iterdir()))


@dataclass(frozen=True)
class ImageId:
    """
    Identity of a source image, split into the parts consumers need.

    ``stem`` is for anything a user reads (e.g. napari layer names), ``value``
    is for anything that has to be unique on disk or across processes (mask
    filenames, the ``image_id`` CSV column Segment-Flow carries through).

    ``value`` always folds the extension in, even when nothing would collide.
    This ensures that image_ids always resolve to a unique result, regardless
    of context (i.e. other files that have the same name with diff ext).
    """

    stem: str
    ext: str

    @property
    def value(self) -> str:
        return f"{self.stem}_{self.ext.lstrip('.').replace('.', '_')}"

    def __str__(self) -> str:
        return self.value


def get_image_id(img_path: str | Path) -> ImageId:
    """
    Get a consistent identity for an image path to use as basis for derived paths
    (e.g. mask filenames)

    Strip accepted extensions (potentially multi-dot) by polling bioio for those extensions

    Centralised function here gives a better source of truth across e.g. Napari & Nextflow
    for expected filenames

    A multi-file dataset gets the same ID from whichever of its files is given
    (see fileset_entry_point), named by its metadata or its folder rather than
    by an entry point whose name is fixed by the format. Every other file is
    named by its own file name.
    """
    entry = fileset_entry_point(img_path)
    name = entry.name
    if not entry.suffix:
        raise ValueError(
            f"Image path {img_path} has no extension, which is not supported!"
        )
    # Same extension table resolve_reader probes, so an ID never exists for a
    # file it would not even try to read
    if (ext := _match_extension(name)) is not None:
        stem = _dataset_name(entry, ext) or name[: -len(ext)]
        return ImageId(stem=stem, ext=name[-len(ext) :])
    # If still no match, then raise an error so we can avoid more obscure errors later in the pipeline
    raise ValueError(
        f"Image path {img_path} has an unrecognized extension "
        f"'{Path(img_path).suffix}' - no installed bioio reader supports it. "
        f"Accepted extensions: {sorted(_reader_table().by_ext)}"
    )


def _dataset_name(entry: Path, ext: str) -> str | None:
    """
    Name of the dataset a multi-file entry point opens: its metadata's name
    (see _ome_name), else its folder.
    """
    if ext == COMPANION_EXT:
        info = _read_companion(entry)
    elif entry.name.lower().endswith((".tif", ".tiff")):
        info = _inspect_tiff(entry)
        if info is None or len(info.files) < 2:
            # A single file, named by its own file name
            return None
    elif entry.name.lower() in _FIXED_NAME_ENTRY_POINTS:
        info = None
    else:
        return None
    if info is not None and info.name:
        return info.name.translate(_UNSAFE_NAME_CHARS)
    # Resolved, as a staged symlink's own folder is a Nextflow work dir
    return entry.resolve().parent.name or None


def validate_image_ids(img_paths: Sequence[PathLike]) -> list[ImageId]:
    """
    Get the ImageId for a batch of paths, erroring if any of them collide.
    A collision is where a filename and extension is shared, i.e. same name
    in diff directories. This would later collide in Nextflow work dirs.
    """
    paths = [Path(p) for p in img_paths]
    image_ids = [get_image_id(p) for p in paths]
    conflicts = defaultdict(list)
    for path, image_id in zip(paths, image_ids, strict=True):
        conflicts[image_id.value].append(path)
    colliding = {k: v for k, v in conflicts.items() if len(v) > 1}
    if colliding:
        detail = "\n".join(
            f"  {image_id}: {[str(p) for p in ps]}"
            for image_id, ps in colliding.items()
        )
        raise ValueError(
            "Cannot derive unique image_id for the following image(s) - they "
            "share both a filename and extension:\n"
            f"{detail}\n"
            "Deduplicate the input, or rename/move one of each conflicting set "
            "of files, before rerunning."
        )
    return image_ids


def get_mask_prefix(
    image_id: ImageId | str,
    prep_hash: str | None = None,
) -> str:
    """
    Utility to get mask prefix from identity and preprocessing hash
    Avoids having to parse filenames when prefix is needed!

    ``image_id`` is normally an ImageId (or its ``value``, e.g. read back from
    Segment-Flow's image_id column). A display form of the identity is also
    accepted, so callers building a human-readable name (like aiod_napari's
    mask layer names) share this, the result then follows the identity given,
    not necessarily a real filename.
    """
    prep_suffix = f"_{prep_hash}" if prep_hash else ""
    return f"{image_id}{prep_suffix}"


def get_mask_name(
    run_hash: str,
    image_id: ImageId | str | None = None,
    image_path: str | Path | None = None,
    prep_hash: str | None = None,
) -> str:
    """
    Canonical mask filename stem, so that any consumer needing to predict a
    Segment-Flow mask filename before it exists (e.g. aiod_napari's file
    watcher) can call this.

    Uses ImageId (or an already-stringified ImageId.value), not a
    bare stem, as the extension is part of what makes the filename unique.

    NOTE: Segment-Flow's equivalent (getMaskName in main.nf) has to compute
    this independently. Nextflow's process `output:` declarations need the
    filename pattern known before the script runs, which a Python func can't
    provide. If this format ever changes, update both places!
    """
    if image_id is None:
        if image_path is None:
            raise ValueError("Either image_id or image_path must be provided")
        image_id = get_image_id(image_path)
    return f"{get_mask_prefix(image_id, prep_hash)}{MASK_SEPARATOR}{run_hash}"


def get_mask_prefix_from_name(fpath: PathLike) -> str:
    """
    Recover the (image, [preprocessing]) prefix from a mask filename.

    Mainly used by file watchers that need to handle filenames directly.
    """
    # NOTE: rsplit used in case the original filename had MASK_SEPARATOR in it
    return Path(fpath).stem.rsplit(MASK_SEPARATOR, 1)[0]


def get_combined_mask_name(mask_name: str, extension: str | None = None) -> str:
    """
    Name of the mask combined across every substack, optionally with extension

    NOTE: The `mask_name` is expected to be the formatted output from `get_mask_name()`
    """
    name = f"{mask_name}{COMBINED_MASK_SUFFIX}"
    return f"{name}.{extension}" if extension else name


def is_combined_mask(fpath: PathLike) -> bool:
    """Whether a mask file is the combined one rather than a single substack"""
    return Path(fpath).stem.endswith(COMBINED_MASK_SUFFIX)


def guess_rgba(img: BioImage):
    # https://github.com/bioio-devs/bioio/issues/174#issuecomment-3843003521
    return "S" in img.dims.order


def load_image_data(
    image: PathLike | BioImage,
    dim_order: str = "CZYX",
    as_dask: bool = False,
    rgb_as_channels=True,
    expand_dims=True,
    **kwargs,
) -> np.ndarray | da.Array:
    """
    Returns data array without any associated metadata.
    Replaces legacy flagged mode of load_image:
        load_image(...,) => load_image(...,)
        load_image(..., return_array=True) => load_image_data(...)
        load_image(..., return_dask=True) => load_image_data(..., as_dask=True)

    Inputs
    ======

    image: file path or BioImage object

    Note
    ====

    In Bioio, RGB images by default store the RGB dimension as in samples 'S', separate from channels 'C' (see bioio-devs/bioio#174). If `rgb_as_channels` is True, and if 'C' is requested in the output `dim_order`, the 'S' dimension will be remapped to 'C'.
    """
    if isinstance(image, (str, Path)):
        image = load_image(image, **kwargs)
    elif len(kwargs):
        warnings.warn(
            f"load_image_data() received unexpected kwargs {kwargs}, which will be ignored",
            stacklevel=2,
        )
    # Check the dim_order, and remap obvious aliases
    dim_order = dim_order.upper().translate(str.maketrans("DHW", "ZYX"))
    if (
        rgb_as_channels
        and "C" in dim_order
        and "S" not in dim_order
        and guess_rgba(image)
    ):
        if getattr(image.dims, "C", 1) > 1:
            raise NotImplementedError("Multi-channel RGB(A) images not supported")
        dim_order = dim_order.replace("C", "S")
    # Keep only actual dims if singleton expansion disabled
    if not expand_dims:
        dim_order = "".join(
            d for d in dim_order if d in image.standard_metadata.dimensions_present
        )
    return (
        image.get_image_dask_data(dimension_order_out=dim_order)
        if as_dask
        else image.get_image_data(dimension_order_out=dim_order)
    )


def load_image(
    fpath: PathLike,
    reader: type[Reader] | None = None,
    chunk_dims: Sequence[str] | None = None,
) -> BioImage:
    fpath = Path(fpath)
    if not fpath.exists():
        raise FileNotFoundError(f"File {fpath} does not exist.")
    resolved = reader is None
    # Never hand BioImage reader=None: it would redo detection over bioio's
    # unfiltered plugins (see resolve_reader)
    if resolved and (reader := resolve_reader(fpath)) is None:
        raise UnsupportedFileFormatError(
            "aiod_utils", str(fpath), msg_extra=_missing_reader_hint()
        )
    # Multi-file formats find their other files next to the path they are
    # given, which a symlink staged alone (as in a Nextflow work dir) hides
    read_path = fpath.resolve()
    n_series = 1
    if fpath.is_dir() and (series := _bioformats2raw_series(read_path)):
        # The root stays the entry point (and so the ID); only the read moves
        read_path, n_series = series[0], len(series)
    try:
        img = BioImage(read_path, reader=reader, **_chunk_kwargs(reader, chunk_dims))
        # Some readers (e.g. bioio-nd2) open lazily, so a bad file only fails here
        n_scenes = len(img.scenes)
    except Exception as e:
        if (companion := _binary_only_companion(fpath)) is not None:
            e.add_note(
                f"{fpath.name} is a member of a binary-only OME-TIFF fileset, "
                f"read through its companion {companion}"
            )
        if not resolved or (fallback := _bioformats_fallback(fpath, reader)) is None:
            raise
        warnings.warn(
            f"{reader.__module__} could not read {fpath.name} ({e}); reading it "
            "with Bio-Formats, which may give a partial image if it is damaged",
            stacklevel=2,
        )
        try:
            img = BioImage(
                read_path, reader=fallback, **_chunk_kwargs(fallback, chunk_dims)
            )
            n_scenes = len(img.scenes)
        except Exception as bf_error:  # noqa: BLE001
            e.add_note(f"Bio-Formats could not read it either: {bf_error}")
            raise e from None
    if (n_scenes := max(n_series, n_scenes)) > 1:
        # TODO (notes/scenes-support.md): one image per scene
        warnings.warn(
            f"{fpath.name} holds {n_scenes} images (scenes/series); only the "
            "first is used.",
            stacklevel=2,
        )
    return img


def _bioformats_fallback(fpath: Path, failed: type[Reader]) -> type[Reader] | None:
    """
    Bio-Formats reader to retry ``fpath`` with after ``failed`` could not
    open it, or None if Bio-Formats is not installed or does not claim it.
    """
    if _is_bioformats(failed) or (ext := _match_extension(fpath.name)) is None:
        return None
    if BIOFORMATS_PLUGIN not in _reader_table().by_ext[ext]:
        return None
    try:
        return _bioformats_reader()
    except ModuleNotFoundError:
        return None


def _missing_reader_hint() -> str | None:
    try:
        import bioio_bioformats  # noqa: F401
    except ModuleNotFoundError:
        return (
            "No installed reader accepts it. Install the bioformats extra "
            "(aiod_utils[bioformats], or aiod_napari[bioformats] for napari), "
            "or convert the file first with bioformats2raw and point at the "
            "converted .zarr output."
        )
    return None


def _chunk_kwargs(reader, chunk_dims):
    # Only readers whose __init__ takes chunk_dims get it; the others would raise
    if chunk_dims is None:
        return {}
    if "chunk_dims" not in inspect.signature(reader.__init__).parameters:
        return {}
    return {"chunk_dims": list(chunk_dims)}


def save_image(
    data: ImageLike,
    fpath: PathLike,
    dim_order: str = "CZYX",
):
    ext = "".join(Path(fpath).suffixes).lower()
    if ext.endswith((".ome.tiff", ".ome.tif", ".tif", ".tiff")):
        try:
            _save_image_ome_tiff(data, fpath, dim_order)
        except AttributeError as exc:
            # Fall back on tifffile for missing writer
            from tifffile import imwrite

            data = (
                load_image_data(
                    data,
                    dim_order=dim_order,
                    as_dask=False,
                )
                if isinstance(data, (BioImage, Path, str))
                else data
            )
            # TODO AIOD-315: can't deal with this scenario until load_image_data returns dim string
            if len(dim_order) != len(data.shape):
                raise NotImplementedError(
                    "Cannot use tifffile to save image with unspecified dimensions"
                ) from exc
            imwrite(fpath, data, metadata={"axes": dim_order})
    elif ext.endswith((".zarr", ".ome.zarr")):
        try:
            _save_image_ome_zarr(data, fpath, dim_order)
        except AttributeError as exc:
            raise NotImplementedError(
                "Cannot save to zarr without bioio-zarr installed."
            ) from exc
    else:
        raise ValueError(f"Unsupported extension: {ext}")


def _save_image_ome_zarr(data: ImageLike, fpath: PathLike, dim_order="CZYX"):
    if not hasattr(writers, "OMEZarrWriter"):
        raise AttributeError("OMEZarrWriter")
    if isinstance(data, BioImage):
        data = load_image_data(data, dim_order=dim_order)
    # Ensure axes_names length matches data ndim; take trailing axes if dim_order is longer
    if len(dim_order) > data.ndim:
        # NOTE: revisit this for AIOD-315
        dim_order = dim_order[-data.ndim :]
    elif len(dim_order) < data.ndim:
        raise InvalidDimensionOrderingError(
            f"dim_order '{dim_order}' has fewer dims than data shape {data.shape}"
        )
    writers.OMEZarrWriter(
        store=str(fpath),
        level_shapes=data.shape,
        dtype=data.dtype,
        axes_names=[a.lower() for a in dim_order],
    ).write_full_volume(data)


def _save_image_ome_tiff(data: ImageLike, fpath: PathLike, dim_order="CZYX"):
    if not hasattr(writers, "OmeTiffWriter"):
        raise AttributeError("OmeTiffWriter")
    if isinstance(data, BioImage):
        data = load_image_data(data, dim_order=dim_order)
    writers.OmeTiffWriter.save(data, fpath, dim_order=dim_order)


def image_paths_to_csv(
    image_paths: Sequence[PathLike] | PathLike,
    output_csv_path: PathLike,
    dimensions: Sequence[dict[str, int]] | dict[str, int] | None = None,
    dtypes: Sequence[str | np.dtype] | str | np.dtype | None = None,
    overwrite: bool = False,
    **kwargs,
):
    """
    Write image shape details to a csv file, given an input image path or list of paths.
    Optionally provide shape details (per image path) to be written in the form of dimensions dict with keys from STCZYX:
        dimensions = {
            'X':...,
            'Z':...,
        }
    If shape info are not provided or are incomplete, will attempt to read from the image metadata if available.
    Will raise FileExistsError if overwrite=False and output_csv_path exists.
    Any additional kwargs will be forwarded to pandas.DataFram.to_csv()
    """

    if not overwrite and Path(output_csv_path).exists():
        raise FileExistsError(
            f"Output csv file {output_csv_path} already exists and overwrite is set to False."
        )

    output = defaultdict(list)

    if isinstance(image_paths, (str, Path)):
        image_paths = [image_paths]
    if dimensions:
        if isinstance(dimensions, dict):
            dimensions = [dimensions]
        if len(dimensions) != len(image_paths):
            raise ValueError(
                "If providing dimensions, must provide one dimensions dict per image path."
            )
    else:
        # Fetch dimensions for each image from metadata
        # TODO: When this is implemented, might as well enable fetching dtype while we're at it
        raise NotImplementedError(
            "Fetching dimensions from image metadata not yet implemented."
        )
    if dtypes is not None:
        if isinstance(dtypes, (str, np.dtype)):
            dtypes = [dtypes]
        if len(dtypes) != len(image_paths):
            raise ValueError(
                "If providing dtypes, must provide one dtype per image path."
            )
    dt_iter = dtypes if dtypes is not None else [None] * len(image_paths)
    for path, shape, dt in zip(image_paths, dimensions, dt_iter, strict=True):
        output["img_path"].append(str(path))
        try:
            output["num_slices"].append(shape.get("Z", 1))
            output["height"].append(shape.get("Y") or shape["H"])  # raises KeyError
            output["width"].append(shape.get("X") or shape["W"])  # raises KeyError
            output["channels"].append(shape.get("C", 1))
        except KeyError as e:
            # NOTE: this message will give keyerror for H or W, without hinting to use Y and X instead
            raise ValueError(
                f"Dimensions dict for image {path} is missing required key: {e}"
            ) from e
        if dt is not None:
            output["dtype"].append(np.dtype(dt).name)
        else:
            output["dtype"].append(None)
    df = pd.DataFrame(output)
    df.to_csv(output_csv_path, **kwargs)


def extract_idxs_from_fname(fname: str, downsample_factor: Sequence[int] | None = None):
    # Extract the indices from the filename
    idx_ranges = Path(fname).stem.split("_")[-3:]
    start_x, end_x = map(int, idx_ranges[0].split("x")[1].split("-"))
    start_y, end_y = map(int, idx_ranges[1].split("y")[1].split("-"))
    start_z, end_z = map(int, idx_ranges[2].split("z")[1].split("-"))
    # Apply downsampling to indices if provided
    if downsample_factor is not None:
        if len(downsample_factor) == 2:
            down_y, down_x = downsample_factor
            down_z = 1
        else:
            down_z, down_y, down_x = downsample_factor
        start_x, end_x = round_idxs(start_x, end_x, down_x)
        start_y, end_y = round_idxs(start_y, end_y, down_y)
        start_z, end_z = round_idxs(start_z, end_z, down_z)
    return start_x, end_x, start_y, end_y, start_z, end_z


def round_idxs(start: int, end: int, downsample_factor: int):
    """
    When splitting and downsampling, we end up with indivisible block sizes.
    We handle this by removing whatever is getting padded in block_reduce
    We need to convert idxs in fnames to downsampled idxs, which may not divide cleanly.
    If we round down the start we increase size, so need to round different according to whether start or end is indivisable.
    """
    if (end - start) % downsample_factor != 0:
        start = int(np.ceil(start / downsample_factor))
        end = int(np.floor(end / downsample_factor))
    else:
        start = int(np.floor(start / downsample_factor))
        end = int(np.floor(end / downsample_factor))
    return start, end


def check_dtype(arr: np.ndarray, max_val: int | None = None):
    # Get the max value in the array if not provided
    if max_val is None:
        max_val = arr.max()
    # Get the appropriate dtype from the max value
    if max_val <= np.iinfo(np.uint8).max:
        best_dtype = np.uint8
    elif max_val <= np.iinfo(np.uint16).max:
        best_dtype = np.uint16
    # Surely it doesn't need more than 32 bits...
    else:
        best_dtype = np.uint32
    return best_dtype


def reduce_dtype(arr: np.ndarray, max_val: int | None = None):
    # Get the lowest bit dtype for the array
    best_dtype = check_dtype(arr, max_val)
    # If the current dtype is already the best, return the array
    if arr.dtype == best_dtype:
        return arr
    # Otherwise convert it
    else:
        return arr.astype(best_dtype, copy=False)
