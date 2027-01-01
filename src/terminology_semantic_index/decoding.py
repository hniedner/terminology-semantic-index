"""Strict reading of values that came from JSON. A wrong type raises ``TypeError``, a wrong value ``ValueError``."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterable
from collections.abc import Mapping
from dataclasses import Field
from dataclasses import asdict
from itertools import chain
import json
import math
import re
from typing import ClassVar
from typing import NamedTuple
from typing import cast

from .errors import IndexCompatibilityError
from .errors import shown

EACH = '*'

# How long an answer can be as JSON, beside a multiple of what its objects hold if each is counted once.
_MOST_CHARACTERS, _MOST_TIMES = 100_000_000, 100
# What a number or an empty list counts, and from which length on a text is remembered.
_SMALL, _LONG = 32, 1_000


class RepeatedKeyError(ValueError):
    """An object of a JSON document has a key twice. Python alone would keep the last value and lose the other one."""

    def __init__(self, key: str) -> None:
        super().__init__(f'the key {shown(key)} is there twice')
        self.key: str = key


def read_json(document: str) -> object:
    """The value of a JSON text. ``ValueError`` if it is not JSON, and ``RecursionError`` if it is nested too deeply."""
    return cast('object', json.loads(document, parse_constant=_finite, parse_float=_finite))


def read_written_json(document: str) -> object:
    """As ``read_json``, for a text from outside: a key that an object has twice is refused."""
    return cast(
        'object',
        json.loads(document, parse_constant=_finite, parse_float=_finite, object_pairs_hook=_once),
    )


class _Whole(NamedTuple):
    """An object of a JSON document with everything that it holds, also what a later key of the same name replaces."""

    names: list[str]
    held: list[object]


def _whole(pairs: list[tuple[str, object]]) -> _Whole:
    return _Whole([name for name, _ in pairs], [value for _, value in pairs])


def _names(document: str) -> Generator[list[str]]:
    """The keys of each object of a JSON document, in the order in which the objects begin."""
    left = [cast('object', json.loads(document, object_pairs_hook=_whole))]
    while left:
        value = left.pop()
        if isinstance(value, _Whole):
            yield value.names
            value = value.held
        if isinstance(value, list):
            left.extend(reversed(cast('list[object]', value)))


def place_of_repeated_key(document: str, key: str) -> int:
    """The number of the first object that has the key twice, among those with this key in the order of the document."""
    with_key = (names for names in _names(document) if key in names)
    return next(number for number, names in enumerate(with_key, 1) if names.count(key) > 1)


def _once(pairs: list[tuple[str, object]]) -> dict[str, object]:
    found: dict[str, object] = {}
    for key, value in pairs:
        if key in found:
            raise RepeatedKeyError(key)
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


class _Sizes:
    """About how many characters a value has as JSON: ``of`` counts what is there several times as often as it is."""

    def __init__(self) -> None:
        self._known: dict[int, int] = {}
        self.once: int = 0  # the same, but with each object only once

    def of(self, value: object) -> int:
        own, parts = _own_size(value), _parts(value)
        if parts is None and own <= _LONG:
            self.once += own
            return own
        if id(value) not in self._known:
            self.once += own
            self._known[id(value)] = own  # for one that holds itself, which JSON refuses
            self._known[id(value)] += sum(map(self.of, parts or ()))
        return self._known[id(value)]


def _own_size(value: object) -> int:
    return len(value) if isinstance(value, str) else _SMALL


def _require_no_more_than_it_holds(value: object) -> None:
    """Refuse what holds the same objects so often that it would be many times as long when it is written out."""
    sizes = _Sizes()
    expanded = sizes.of(value)
    if expanded > _MOST_CHARACTERS + _MOST_TIMES * sizes.once:
        raise ValueError


def _parts(value: object) -> Iterable[object] | None:
    if isinstance(value, dict):
        return chain.from_iterable(cast('dict[object, object]', value).items())
    return cast('Iterable[object]', value) if isinstance(value, list | tuple) else None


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
