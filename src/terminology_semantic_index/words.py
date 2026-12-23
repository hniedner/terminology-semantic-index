"""How a text and a query are split into words: once, for every store."""

from __future__ import annotations

import re
import unicodedata

__all__ = ['LONGEST_WORD', 'split_words']

# In characters, so at most 1,020 bytes. PostgreSQL refuses a word of more than 2,046 bytes.
LONGEST_WORD = 255

_WORD = re.compile(r'[^\W_]+')


def _single_latin_accents() -> dict[int, str]:
    parts = [(code, *unicodedata.normalize('NFD', chr(code))) for code in range(0xC0, 0x1F00)]
    return {code: letter for code, letter, *accents in parts if len(accents) == 1 and letter.isascii()}


# After composing, a separate accent is one that has no composed letter.
_FOLDED = _single_latin_accents() | dict.fromkeys(range(0x300, 0x370))


def split_words(text: str) -> tuple[str, ...]:
    """The words of a text or of a query, in their order and with repetitions.

    A word is a run of letters and digits in lower case. A single accent on a Latin letter is ignored; other accents,
    and letters such as ``ø``, count. A letter and its accent may be typed as one character or as two. A run longer than
    ``LONGEST_WORD`` is left out.
    """
    words: list[str] = _WORD.findall(unicodedata.normalize('NFC', text).lower().translate(_FOLDED))
    return tuple(word for word in words if len(word) <= LONGEST_WORD)
