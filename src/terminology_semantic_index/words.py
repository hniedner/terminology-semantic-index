"""How a text and a query are split into words: once, for every store."""

from __future__ import annotations

import itertools
import re
import unicodedata

__all__ = ['LONGEST_WORD', 'split_words']

# In characters, so at most 1,020 bytes. PostgreSQL refuses a word of more than 2,046 bytes.
LONGEST_WORD = 255

_WORD = re.compile(r'[^\W_]+')


def _fold(letter: str) -> str:
    """The letter that a word holds for this one in lower case."""
    folded = letter.casefold()
    parts = unicodedata.normalize('NFD', folded)
    if len(parts) == 2 and parts[0].isascii() and unicodedata.combining(parts[1]):  # noqa: PLR2004 - letter and accent
        return parts[0]
    return folded if len(folded) == 1 else letter


# The blocks of combining accents. After composing, only accents that have no composed letter are left.
_ACCENTS = itertools.chain(
    range(0x300, 0x370), range(0x1AB0, 0x1B00), range(0x1DC0, 0x1E00), range(0x20D0, 0x2100), range(0xFE20, 0xFE30)
)
# `lower` is enough for the letters from U+2000 on.
_FOLDED = {code: _fold(chr(code)) for code in range(0x80, 0x2000)} | dict.fromkeys(_ACCENTS)


def split_words(text: str) -> tuple[str, ...]:
    """The words of a text or of a query, in their order and with repetitions.

    A word is a run of letters and digits, compared without case. Two forms of one letter, such as the two small sigmas,
    are the same. A single accent on a Latin letter is ignored, and so is an accent that no composed letter has. Other
    accents, and letters such as ``ø``, count. A run longer than ``LONGEST_WORD`` is left out.
    """
    words: list[str] = _WORD.findall(unicodedata.normalize('NFC', text).lower().translate(_FOLDED))
    return tuple(word for word in words if len(word) <= LONGEST_WORD)
