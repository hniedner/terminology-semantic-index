"""Strict reading of values that came from JSON. A wrong type raises ``TypeError``, a wrong value ``ValueError``."""

from __future__ import annotations

from collections.abc import Callable
import json
import math
from typing import cast


def read_json(document: str) -> object:
    """The value of a JSON text. ``ValueError`` if it is not JSON, and ``RecursionError`` if it is nested too deeply."""
    return cast('object', json.loads(document, parse_constant=_finite, parse_float=_finite))


def read_written_json(document: str) -> object:
    """As ``read_json``, for a text that a person wrote: a key that an object has twice is refused."""
    return cast(
        'object',
        json.loads(document, parse_constant=_finite, parse_float=_finite, object_pairs_hook=_once),
    )


def _once(pairs: list[tuple[str, object]]) -> dict[str, object]:
    found: dict[str, object] = {}
    for key, value in pairs:
        if key in found:
            raise ValueError(f'the key {key!r} is there twice')
        found[key] = value
    return found


def _finite(text: str) -> float:
    """Python also reads NaN and Infinity, and a number that is too large as infinity."""
    number = float(text)
    if not math.isfinite(number):
        raise ValueError(f'{text} is not a finite number')
    return number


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
