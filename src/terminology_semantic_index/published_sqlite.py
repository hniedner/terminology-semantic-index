"""Identity checks for a standalone SQLite publication. Not protection against hostile writers."""

from __future__ import annotations

from contextlib import suppress
import hashlib
import os
import re
import stat
from threading import RLock
from typing import TYPE_CHECKING
from typing import cast
from typing import final

from .errors import IndexStorageError
from .words import plain

if TYPE_CHECKING:
    from pathlib import Path

type _Identity = tuple[int, int, int, int]
_SHA256 = re.compile(r'[0-9a-f]{64}')
_SIDECARS = ('-wal', '-shm', '-journal')
_HEADER = b'SQLite format 3\x00'
# The read and write versions are both 1 for rollback journals, and 2 for WAL.
_JOURNAL_VERSION = b'\x01\x01'


@final
class PublishedFile:
    def __init__(self, path: Path, digest: str) -> None:
        if not isinstance(cast('object', digest), str) or not _SHA256.fullmatch(digest):
            raise ValueError('published must be a SHA-256 digest of 64 lowercase hexadecimal characters')
        self._path = path
        self._digest = plain(digest)
        self._verified: _Identity | None = None
        self._pid = os.getpid()
        self._lock = RLock()

    def check(self) -> None:
        """Hash the file once; compare its identity and check for sidecars on every read."""
        verified = self._verified
        if verified is not None:
            if self._observe() != verified:
                raise self._changed('The published file has changed since verification')
            return
        self._verify_once()

    def _verify_once(self) -> None:
        if os.getpid() != self._pid:
            # A fork can leave the verification lock held by a thread that the child does not have.
            self._lock = RLock()
            self._pid = os.getpid()
        with self._lock:
            before = self._observe()
            if self._verified is None:
                self._verify(before)
                self._verified = before
            elif before != self._verified:
                raise self._changed('The published file has changed since verification')

    def _observe(self) -> _Identity:
        try:
            info = self._path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise self._changed('The published path no longer names a regular file')
            for suffix in _SIDECARS:
                with suppress(FileNotFoundError):
                    _ = self._path.with_name(self._path.name + suffix).lstat()
                    raise self._changed(f'The published file has a {suffix} sidecar')
        except FileNotFoundError:
            raise self._changed('The published file is missing') from None
        except OSError as error:
            raise IndexStorageError('Cannot inspect the published file', location=str(self._path)) from error
        return _identity(info)

    def _verify(self, before: _Identity) -> None:
        header, actual = self._read_digest(before)
        if self._observe() != before or actual != self._digest:
            raise self._changed('The published file does not match its receipt')
        if not header.startswith(_HEADER) or header[18:20] != _JOURNAL_VERSION:
            # A read-only connection to a WAL file can still create sidecars in a writable directory.
            raise self._changed('The published file is not a standalone SQLite snapshot')

    def _read_digest(self, before: _Identity) -> tuple[bytes, str]:
        try:
            with self._path.open('rb') as file:
                if _identity(os.fstat(file.fileno())) != before:
                    raise self._changed('The published file changed during verification')
                header = file.read(20)
                _ = file.seek(0)
                actual = hashlib.file_digest(file, 'sha256').hexdigest()
        except FileNotFoundError:
            raise self._changed('The published file is missing') from None
        except OSError as error:
            raise IndexStorageError(
                'Cannot read the published file for verification', location=str(self._path)
            ) from error
        return header, actual

    def _changed(self, reason: str) -> IndexStorageError:
        return IndexStorageError(reason, location=str(self._path), code='published_changed')


def _identity(info: os.stat_result) -> _Identity:
    return info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns
