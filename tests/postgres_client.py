"""A connection to the PostgreSQL server of the tests, without what else the tests import."""

from __future__ import annotations

from typing import Any
from urllib.parse import unquote
from urllib.parse import urlsplit

import pg8000.dbapi  # pyright: ignore[reportMissingTypeStubs] - it has none


def connect(address: str, database: str = '', **settings: str) -> Any:
    """A connection of the driver. ``settings`` are parameters of the server for the session."""
    parts = urlsplit(address)
    return pg8000.dbapi.connect(
        unquote(parts.username or ''),
        host=parts.hostname or '',
        port=parts.port or 5432,
        password=unquote(parts.password or ''),
        database=database or unquote(parts.path[1:]),
        startup_params=settings,
    )
