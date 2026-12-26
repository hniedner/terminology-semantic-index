"""Objects with ``keys`` and ``[]``, which hold more than the texts that going through them gives."""

from __future__ import annotations

from email.message import Message
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator


class Keyed:
    """A collection, but no ``Mapping`` by its class."""

    def keys(self) -> list[str]:
        return ['live']

    def __getitem__(self, name: str) -> bool:
        return False

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def __len__(self) -> int:
        return 1

    def __contains__(self, name: object) -> bool:
        return name == 'live'


def _message() -> Message:
    message = Message()
    message['live'] = 'no'
    return message


WITH_KEYS: tuple[object, ...] = (_message(), Keyed())
