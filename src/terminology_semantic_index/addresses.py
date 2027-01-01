"""Tells the address of a server from a path and from a name. It can hold a password, so no error shows it."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
import os
from pathlib import Path
import re
from typing import cast

__all__ = ['is_no_file', 'require_no_address', 'shown_path', 'without_address']

# An address of a server, also without its slashes, or the settings of a connection. `C:/` is the disk of a path.
_ADDRESS = re.compile(
    r'://|^[a-z][\w+.-]+:/|^(?![a-z]:[/\\]).*:.*@|(?:password|passwd|pwd)\s*=', re.IGNORECASE | re.DOTALL
)


def is_no_file(name: str, folder: Path) -> bool:
    """Whether this is an address. What is there is none, whatever its name is: only what is new in the path counts."""
    path = folder / name
    if not _ADDRESS.search(name) or os.path.lexists(path):
        return False
    there = next(filter(os.path.lexists, path.parents), path.parent)
    return '://' in name or _ADDRESS.search(str(path.relative_to(there))) is not None


def shown_path(path: str | os.PathLike[str]) -> str:
    """The path for an error, or what it is if it is an address."""
    name = os.fspath(path)
    return 'a path that is the address of a server' if is_no_file(name, Path()) else name


@contextmanager
def without_address(path: str | os.PathLike[str]) -> Generator[None]:
    """An ``OSError`` about a path that is an address names it no more. Its class and its number stay."""
    try:
        yield
    except OSError as error:
        name = shown_path(path)
        if cast('object', error.filename) is None or name == os.fspath(path):
            raise
        raise type(error)(error.errno, error.strerror, name) from None


def require_no_address(name: str, what: str) -> None:
    if _ADDRESS.search(name):
        raise ValueError(f'{what} is a name, and this is the address of a server')
