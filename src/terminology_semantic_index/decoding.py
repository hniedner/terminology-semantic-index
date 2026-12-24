"""Strict reading of values that came from JSON. A wrong type raises ``TypeError``, a wrong value ``ValueError``."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Collection
from collections.abc import Mapping
from dataclasses import Field
from dataclasses import asdict
import json
import math
import re
from typing import ClassVar
from typing import cast

from .errors import IndexCompatibilityError

EACH = '*'

# How many parts an answer can have, and how many times as many as it has objects and lists of its own.
_MOST_PARTS, _MOST_TIMES = 1_000_000, 1_000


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


def _without_news(value: object, known: Mapping[str, object] | None) -> object:
    """The value without the keys that this version does not know, because a later one may add some.

    ``known`` has the keys of an object, or of each object in a list. The value of a key is what is known of what it
    holds; None if nothing is taken away there. ``EACH`` stands for every key of an object that a caller filled.
    """
    if known is None:
        return value
    if isinstance(value, list):
        return [_without_news(one, known) for one in cast('list[object]', value)]
    return _known_part(cast('dict[str, object]', value), known) if isinstance(value, dict) else value


def _known_part(value: dict[str, object], known: Mapping[str, object]) -> dict[str, object]:
    inner = cast('Mapping[str, Mapping[str, object] | None]', known)
    if EACH in inner:
        return {key: _without_news(part, inner[EACH]) for key, part in value.items()}
    return {key: _without_news(part, inner[key]) for key, part in value.items() if key in inner}


def _require_no_more_than_it_holds(value: object) -> None:
    """Refuse containers that hold each other several times, because written out they can be many times as long."""
    sizes = dict[int, int]()

    def size(one: object) -> int:
        parts = _parts(one)
        if parts is not None and id(one) not in sizes:
            sizes[id(one)] = 0  # one that holds itself is refused by JSON
            sizes[id(one)] = 1 + sum(map(size, parts))
        return sizes.get(id(one), 1)

    if size(value) > _MOST_PARTS + _MOST_TIMES * len(sizes):
        raise ValueError


def _parts(value: object) -> Collection[object] | None:
    if isinstance(value, dict):
        return cast('dict[object, object]', value).values()
    return cast('Collection[object]', value) if isinstance(value, list | tuple) else None


def read_answer[Kind](name: str, read: Callable[[object], Kind], known: Mapping[str, object], value: object) -> Kind:
    """What another process sent, without its news, or an error that does not repeat its text."""
    try:
        _require_no_more_than_it_holds(value)
        # Through JSON, because a value can hold what JSON has not, such as NaN, which Python also reads.
        document = cast('object', json.loads(json.dumps(value, allow_nan=False)))
        return read(_without_news(document, known))
    except (TypeError, ValueError, RecursionError):
        refused = IndexCompatibilityError(f'The document is not a {name} of this version', code='unreadable_answer')
    raise refused  # outside the handler, whose error quotes the text


class Answer:
    """What the index gives to its caller, always a dataclass."""

    __slots__: tuple[str, ...] = ()
    __dataclass_fields__: ClassVar[dict[str, Field[object]]]

    def to_dict(self) -> dict[str, object]:
        """As plain data for JSON, which shares nothing with the answer."""
        return cast('dict[str, object]', json.loads(json.dumps(asdict(self))))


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


def read_build_id(value: str) -> str:
    """The 32 lowercase hexadecimal characters that the engine gives a build."""
    if not re.fullmatch('[0-9a-f]{32}', value):
        raise ValueError('A build id has 32 lowercase hexadecimal characters')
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
