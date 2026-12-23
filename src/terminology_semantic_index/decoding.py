"""Strict reading of values that came from JSON. A wrong type raises ``TypeError``, a wrong value ``ValueError``."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast


def read_values(value: object, *keys: str) -> list[object]:
    """The values of an object that has exactly these keys."""
    stored = read_object(value)
    if stored.keys() != set(keys):
        raise ValueError
    return [stored[key] for key in keys]


def read_object(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError
    return cast('dict[str, object]', value)


def read_list(value: object) -> list[object]:
    if not isinstance(value, list):
        raise TypeError
    return cast('list[object]', value)


def read_text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError
    return value


def read_number(value: object) -> int:
    if type(value) is not int or value < 0:
        raise TypeError
    return value


def read_positive(value: object) -> int:
    if (number := read_number(value)) == 0:
        raise ValueError
    return number


def read_flag(value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError
    return value


def read_choice[Name: str](value: object, names: tuple[Name, ...]) -> Name:
    for name in names:
        if name == value:
            return name
    raise ValueError


def read_optional[Value](read: Callable[[object], Value], value: object) -> Value | None:
    return None if value is None else read(value)
