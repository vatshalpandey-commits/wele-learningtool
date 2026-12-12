from __future__ import annotations

import os
import uuid
from pathlib import Path

import pytest

from wele.storage.paths import (
    LAYOUT_DIRS,
    ArchiveUnavailableError,
    NonAsciiPathError,
    OneDriveRootError,
    PathError,
    PathResolver,
    UnsafePathError,
)

VIDEO_ID = str(uuid.uuid4())


@pytest.fixture
def resolver(tmp_path: Path) -> PathResolver:
    return PathResolver(tmp_path / "local-storage", archive_root=tmp_path / "archive")


def test_logical_path_maps_to_the_data_root(resolver: PathResolver) -> None:
    physical = resolver.physical(f"local-storage/videos/{VIDEO_ID}/source.mp4")
    assert physical == resolver.data_root / "videos" / VIDEO_ID / "source.mp4"
    assert resolver.logical(physical) == f"local-storage/videos/{VIDEO_ID}/source.mp4"


def test_root_and_database_paths(resolver: PathResolver) -> None:
    assert resolver.physical("local-storage") == resolver.data_root
    assert resolver.logical(resolver.data_root) == "local-storage"
    assert resolver.db_path == resolver.data_root / "db" / "wele.sqlite3"
    assert resolver.logical(resolver.db_path) == "local-storage/db/wele.sqlite3"


@pytest.mark.parametrize(
    "bad",
    [
        "local-storage/../secrets.txt",
        "local-storage/videos/../../outside",
        "local-storage/./videos",
        "local-storage//videos",
        "../local-storage/videos",
        "videos/x/source.mp4",  # no prefix
        "/etc/passwd",
        r"C:\Windows\system32\cmd.exe",
        r"local-storage\videos\x",  # backslashes
        "local-storage/videos/%2e%2e/x",
        "local-storage/videos/a b/x",
        "local-storage/videos/x:stream",
        "local-storage/videos/nul",
        "local-storage/videos/COM1.txt",
        "local-storage/videos/name.",
        "local-storage/videos/x\x00y",
        "",
    ],
)
def test_traversal_and_malformed_paths_are_rejected(resolver: PathResolver, bad: str) -> None:
    with pytest.raises(UnsafePathError):
        resolver.physical(bad)


@pytest.mark.parametrize(
    "name",
    ["விளக்கம்.mp4", "व्याख्यान.mkv", "പ്രഭാഷണം.mp4", "café.mp4", "lecture–4.mp4"],
)
def test_non_ascii_names_are_rejected(resolver: PathResolver, name: str) -> None:
    with pytest.raises(NonAsciiPathError):
        resolver.physical(f"local-storage/videos/{name}")
    with pytest.raises(NonAsciiPathError):
        resolver.write_atomic(f"local-storage/videos/{name}", b"x")
    assert not any(resolver.data_root.rglob("*")), "nothing may be created for a refused name"


def test_a_physical_path_outside_the_roots_is_rejected(resolver: PathResolver, tmp_path: Path) -> None:
    with pytest.raises(UnsafePathError):
        resolver.logical(tmp_path / "elsewhere" / "file.txt")
    with pytest.raises(UnsafePathError):
        resolver.logical(resolver.data_root.parent / "local-storage-evil" / "x")  # same prefix, other folder
    assert not resolver.contains(tmp_path / "elsewhere")


def test_a_physical_path_with_a_non_ascii_name_has_no_logical_path(resolver: PathResolver) -> None:
    folder = resolver.data_root / "videos"
    folder.mkdir(parents=True)
    with pytest.raises(PathError):
        resolver.logical(folder / "பாடம்.mp4")


@pytest.mark.skipif(os.name != "nt", reason="directory junctions are Windows-only")
def test_a_junction_pointing_outside_the_root_is_rejected(resolver: PathResolver, tmp_path: Path) -> None:
    import subprocess

    outside = tmp_path / "outside"
    outside.mkdir()
    resolver.data_root.mkdir(parents=True)
    link = resolver.data_root / "videos"
    done = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(outside)], capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        pytest.skip(f"cannot create a junction here: {done.stderr or done.stdout}")
    with pytest.raises(UnsafePathError, match="outside its root"):
        resolver.physical(f"local-storage/videos/{VIDEO_ID}/source.mp4")


def test_data_root_inside_onedrive_is_refused(tmp_path: Path) -> None:
    with pytest.raises(OneDriveRootError, match="OneDrive"):
        PathResolver(Path(r"C:\Users\vatsh\OneDrive\WeLe\local-storage"))
    with pytest.raises(OneDriveRootError):
        PathResolver(tmp_path / "OneDrive - Contoso" / "local-storage")


def test_archived_original_resolves_under_the_archive_root(resolver: PathResolver) -> None:
    resolver.archive_root.mkdir(parents=True)  # type: ignore[union-attr]
    logical = f"local-storage/videos/{VIDEO_ID}/source.mkv"
    archived = resolver.physical(logical, archived=True)
    assert archived == resolver.archive_root / "videos" / VIDEO_ID / "source.mkv"  # type: ignore[operator]
    assert resolver.physical(logical) == resolver.data_root / "videos" / VIDEO_ID / "source.mkv"
    assert resolver.logical(archived) == logical  # archiving never changes a logical path


def test_only_originals_can_be_archived(resolver: PathResolver) -> None:
    resolver.archive_root.mkdir(parents=True)  # type: ignore[union-attr]
    with pytest.raises(UnsafePathError, match="original"):
        resolver.physical(f"local-storage/videos/{VIDEO_ID}/playback.mp4", archived=True)
    with pytest.raises(UnsafePathError):
        resolver.physical("local-storage/db/wele.sqlite3", archived=True)


def test_archive_that_is_not_connected_is_unavailable(resolver: PathResolver, tmp_path: Path) -> None:
    logical = f"local-storage/videos/{VIDEO_ID}/source.mp4"
    with pytest.raises(ArchiveUnavailableError, match="isn't reachable"):
        resolver.physical(logical, archived=True)  # the folder does not exist: the drive is unplugged
    with pytest.raises(ArchiveUnavailableError, match="No archive folder"):
        PathResolver(tmp_path / "ls").physical(logical, archived=True)


def test_archive_root_must_not_overlap_the_data_root(tmp_path: Path) -> None:
    root = tmp_path / "ls"
    with pytest.raises(PathError, match="archive root"):
        PathResolver(root, archive_root=root / "archive")
    with pytest.raises(PathError, match="archive root"):
        PathResolver(root, archive_root=tmp_path)


def test_ensure_layout_creates_the_directory_map(resolver: PathResolver) -> None:
    created = resolver.ensure_layout()
    assert len(created) == len(LAYOUT_DIRS)
    for name in LAYOUT_DIRS:
        assert (resolver.data_root / name).is_dir()
    assert resolver.ensure_layout() == []  # nothing to do the second time


def test_write_atomic_goes_through_tmp_and_leaves_nothing_behind(resolver: PathResolver) -> None:
    resolver.ensure_layout()
    path = resolver.write_atomic(f"local-storage/artifacts/{VIDEO_ID}/manifest.json", b'{"a": 1}')
    assert path.read_bytes() == b'{"a": 1}'
    assert list(resolver.tmp_dir.iterdir()) == []
    resolver.write_atomic(f"local-storage/artifacts/{VIDEO_ID}/manifest.json", b"{}")  # manifest may change
    assert path.read_bytes() == b"{}"


def test_empty_tmp_removes_files_and_folders(resolver: PathResolver) -> None:
    resolver.ensure_layout()
    (resolver.tmp_dir / "a.part").write_bytes(b"x")
    (resolver.tmp_dir / "folder").mkdir()
    (resolver.tmp_dir / "folder" / "b.part").write_bytes(b"y")
    assert resolver.empty_tmp() == 2
    assert list(resolver.tmp_dir.iterdir()) == []
    assert resolver.empty_tmp() == 0


def test_temporary_names_are_ascii_and_unique(resolver: PathResolver) -> None:
    a, b = resolver.new_tmp_path(), resolver.new_tmp_path(".webp")
    assert a != b and a.name.isascii() and b.suffix == ".webp"
    with pytest.raises(UnsafePathError):
        resolver.new_tmp_path(".தமிழ்")
