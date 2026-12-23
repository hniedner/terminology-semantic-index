"""Strict reading of the TOML files that an operator writes. An error names the key, and never repeats a value."""

from __future__ import annotations

import tomllib
from typing import TYPE_CHECKING
from typing import cast

from .errors import ConfigurationError
from .words import is_storable

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping

FORMAT = 1


def read_format_1(content: bytes, *, needed: Iterable[str], optional: Iterable[str]) -> dict[str, object]:
    """The whole file, which begins with its format."""
    table = read_table(_toml(content), '', needed=('format', *needed), optional=optional)
    if type(table['format']) is not int or table['format'] != FORMAT:
        raise ConfigurationError(f'format must be {FORMAT}, which is all that this version of the package reads')
    return table


def _toml(content: bytes) -> object:
    try:
        return cast('object', tomllib.loads(content.decode()))
    except (ValueError, RecursionError) as error:
        raise ConfigurationError(f'The file is not TOML in UTF-8: {error}') from error


def read_table(value: object, name: str, *, needed: Iterable[str], optional: Iterable[str] = ()) -> dict[str, object]:
    """The table with this name, which ends in a dot unless it is the whole file."""
    table = entries_of(value, name)
    missing = next((key for key in needed if key not in table), None)
    if missing is not None:
        raise ConfigurationError(f'{name}{missing} is missing')
    unknown = table.keys() - {*needed, *optional}
    if unknown:
        raise ConfigurationError(f'{name}{min(unknown)} is not a key of this format')
    return table


def entries_of(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ConfigurationError(f'{name[:-1]} must be a table')
    return cast('dict[str, object]', value)


def text_of(table: Mapping[str, object], key: str, name: str = '') -> str:
    value = table[key]
    if not isinstance(value, str) or not value.strip() or not is_storable(value):
        raise ConfigurationError(f'{name}{key} must be a text that is not blank and has no NUL character')
    return value
