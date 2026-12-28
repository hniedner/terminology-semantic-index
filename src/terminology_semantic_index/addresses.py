"""Tells the address of a server from a path and from a name. It can hold a password, so no error shows it."""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ['is_no_file', 'require_no_address']

# An address of a server, also without its slashes, or the settings of a connection. `C:/` is the disk of a path.
_ADDRESS = re.compile(r'://|^[a-z][\w+.-]+:/|^(?![a-z]:[/\\]).*:.*@|(?:password|pwd)\s*=', re.IGNORECASE)


def is_no_file(name: str, folder: Path) -> bool:
    """Whether this is an address. What is there is none, whatever its name is: only what is new in the path counts."""
    path = folder / name
    if not _ADDRESS.search(name) or os.path.lexists(path):
        return False
    there = next(filter(os.path.lexists, path.parents), path.parent)
    return '://' in name or _ADDRESS.search(str(path.relative_to(there))) is not None


def require_no_address(name: str, what: str) -> None:
    if _ADDRESS.search(name):
        raise ValueError(f'{what} is a name, and this is the address of a server')
