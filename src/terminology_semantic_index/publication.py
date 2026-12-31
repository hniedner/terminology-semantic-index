"""Publish a standalone SQLite snapshot for a read-only service."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import errno
import hashlib
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from .addresses import is_no_file
from .engine import SemanticIndex
from .errors import IndexStorageError
from .exporting import publish_folder
from .fusion import Ranking
from .sqlite_store import SqliteStore
from .sqlite_store import require_one_name

__all__ = ['PublishedSqlite', 'publish']

_DEFAULT_RANKING = Ranking()
_FILE = 'index.sqlite3'


@dataclass(frozen=True, slots=True, kw_only=True)
class PublishedSqlite:
    """The active build of the copy and the SHA-256 of the file that contains it."""

    build_id: str
    sha256: str


def publish(source: Path, folder: Path, *, ranking: Ranking = _DEFAULT_RANKING) -> PublishedSqlite:
    """Copy and verify a SQLite collection in a new folder. Do not change the source or rerun evaluation."""
    folder = _new_folder(source, folder)
    source = SqliteStore(source).path
    with TemporaryDirectory(dir=folder.parent, prefix=f'.{folder.name}-') as temporary:
        begun = Path(temporary) / 'begun'
        try:
            begun.mkdir()
            receipt = _prepared(source, begun, ranking)
            publish_folder(begun, folder)
        except FileExistsError:
            raise
        except OSError as error:
            raise IndexStorageError('Cannot write the publication', location=str(folder)) from error
        _flush_parent(folder)
    return receipt


def _new_folder(source: Path, folder: Path) -> Path:
    """The folder to publish into, if both paths are local and nothing is there yet."""
    if any(is_no_file(os.fspath(path), Path()) for path in (source, folder)):
        raise ValueError('Publication expects local paths, not a server address')
    folder = Path(folder)
    if os.path.lexists(folder):
        raise FileExistsError(errno.EEXIST, 'File exists', str(folder))
    return folder


def _prepared(source: Path, begun: Path, ranking: Ranking) -> PublishedSqlite:
    copy = begun / _FILE
    _copy(source, copy)
    ready = SemanticIndex(SqliteStore(copy), ranking=ranking).verify_active()
    with copy.open('r+b') as file:
        digest = hashlib.file_digest(file, 'sha256').hexdigest()
        os.fsync(file.fileno())
    _flush_directory(begun)
    return PublishedSqlite(build_id=ready.manifest.build_id, sha256=digest)


def _copy(source: Path, copy: Path) -> None:
    require_one_name(source, 'read')
    try:
        with closing(sqlite3.connect(f'{source.as_uri()}?mode=ro', uri=True, isolation_level=None)) as connection:
            _ = connection.execute('VACUUM INTO ?', (str(copy),))
    except sqlite3.Error as error:
        raise IndexStorageError('SQLite cannot copy the source', location=str(source)) from error


def _flush_directory(folder: Path) -> None:
    if os.name == 'nt':
        return
    try:
        descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError as error:
        if error.errno not in (errno.EINVAL, errno.ENOTSUP):
            raise


def _flush_parent(folder: Path) -> None:
    try:
        _flush_directory(folder.parent)
    except OSError as error:
        raise IndexStorageError(
            'The copy is complete, but it is not known whether it survives a power failure. '
            'Delete the folder and publish again.',
            location=str(folder),
        ) from error
