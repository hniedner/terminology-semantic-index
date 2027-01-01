"""How a text and a query are split into words: once, for every store."""

from __future__ import annotations

from collections.abc import Collection
from collections.abc import Mapping
from collections.abc import Set
import itertools
import re
from typing import cast
import unicodedata

__all__ = [
    'ANALYSER',
    'LONGEST_WORD',
    'find_words',
    'holds_phrase',
    'is_blank',
    'is_pair',
    'is_storable',
    'name_key',
    'own_texts',
    'plain',
    'split_words',
]

# The rule for words, which a build keeps and which is a part of the identity of a ranking. A build of another rule is
# refused. Raise the number with every change of the words that a text gives, also of ``LONGEST_WORD``, and of
# ``name_key``.
ANALYSER = 'words-2'

# In characters, so at most 1,020 bytes. PostgreSQL refuses a word of more than 2,046 bytes.
LONGEST_WORD = 255
_PAIR = 2

# Signs that do not show and that end no word in the rules of Unicode for the borders of words: the soft hyphen, the
# zero-width non-joiner and joiner, the word joiner and the byte order mark. A zero-width space does end a word.
_IGNORED = dict.fromkeys(map(ord, '\u00ad\u200c\u200d\u2060\ufeff'))

_WORD = re.compile(r'[^\W_]+')
# Every accent and other mark is among these signs, which are no letters, digits or blanks.
_MANY_SIGNS = re.compile(r'[^\w\s\x00-\u02ff]{32,}')


# Letters, marks and one symbol that show nothing: a joiner, fillers of Hangul, two vowels of Khmer, the empty pattern
# of Braille, a note without a head, the signs that choose a variation of the sign before them, and the numbers that
# Unicode keeps free for more of this kind.
_UNSEEN = frozenset(
    map(
        chr,
        itertools.chain(
            (0x34F, 0x115F, 0x1160, 0x17B4, 0x17B5, 0x2065, 0x2800, 0x3164, 0xFFA0, 0x16FE4, 0x1D159),
            range(0x180B, 0x1810),
            range(0xFE00, 0xFE10),
            range(0xFFF0, 0xFFF9),
            range(0xE0000, 0xE1000),
        ),
    )
)


# Signs of format that do show, such as the one that stands around the number of a verse in Arabic.
_SHOWN = frozenset('\u0600\u0601\u0602\u0603\u0604\u0605\u06dd\u070f\u0890\u0891\u08e2\U000110bd\U000110cd')


def _form(letter: str) -> str:
    """The usual form of a letter in lower case, such as the first of the two small sigmas."""
    folded = letter.casefold()
    return folded if len(folded) == 1 and not unicodedata.combining(letter) else letter


def _plain(letter: str) -> str:
    """The letter without its accent, if it is a Latin one with a single accent."""
    parts = unicodedata.normalize('NFD', letter)
    return parts[0] if len(parts) == 2 and parts[0].isascii() else letter  # noqa: PLR2004 - the letter and its accent


# `lower` is enough for the letters from U+2000 on.
_LETTERS = [chr(code) for code in range(0x80, 0x2000)]
_FORMS = str.maketrans({letter: _form(letter) for letter in _LETTERS})
# The blocks of combining accents. After composing, only accents that have no composed letter are left.
_ACCENTS = itertools.chain(
    range(0x300, 0x370), range(0x1AB0, 0x1B00), range(0x1DC0, 0x1E00), range(0x20D0, 0x2100), range(0xFE20, 0xFE30)
)
_PLAIN = str.maketrans({letter: _plain(letter) for letter in _LETTERS}) | dict.fromkeys(_ACCENTS)


def _composed(text: str) -> str:
    """The text in composed form. Many marks come in order first, for which some versions of Python need very long."""
    return unicodedata.normalize('NFC', _MANY_SIGNS.sub(_in_order, text))


def _in_order(signs: re.Match[str]) -> str:
    """The same signs, with the marks behind each in the order that Unicode defines."""
    parts = (part for sign in signs[0] for part in unicodedata.normalize('NFD', sign))
    runs = itertools.groupby(parts, key=lambda part: unicodedata.combining(part) > 0)
    ordered = (sorted(run, key=unicodedata.combining) if marks else run for marks, run in runs)
    return ''.join(itertools.chain.from_iterable(ordered))


def split_words(text: str) -> tuple[str, ...]:
    """The words of a text or of a query, in their order and with repetitions.

    A word is a run of letters and digits, compared without case. Two forms of one letter, such as the two small sigmas,
    are the same. A single accent on a Latin letter is ignored, and so is an accent that no composed letter has. Other
    accents, and letters such as ``ø``, count. Signs of ``_IGNORED`` count as not there. A run longer than
    ``LONGEST_WORD`` is left out.
    """
    return find_words(text)[0]


def holds_phrase(text: str, words: tuple[str, ...]) -> bool:
    """Whether the text holds these words next to each other in this order."""
    held = split_words(text)
    return any(held[start : start + len(words)] == words for start in range(len(held) - len(words) + 1))


def find_words(text: str) -> tuple[tuple[str, ...], int]:
    """The words as ``split_words`` gives them, and the number of those that were left out."""
    composed = _composed(text.translate(_IGNORED).lower().translate(_FORMS))
    # A dropped accent can have kept two parts of a letter apart.
    words: list[str] = _WORD.findall(_composed(composed.translate(_PLAIN)))
    kept = tuple(word for word in words if len(word) <= LONGEST_WORD)
    return kept, len(words) - len(kept)


def name_key(text: str) -> str:
    """The form in which two names are compared: composed, without case and ``_IGNORED``, and with single spaces."""
    return ' '.join(_composed(text.translate(_IGNORED)).casefold().split())


def is_storable(text: str) -> bool:
    """Whether every database can hold the text: PostgreSQL has no NUL, and none a surrogate without its other half."""
    try:
        return b'\0' not in text.encode()
    except UnicodeEncodeError:
        return False


def is_blank(text: str) -> bool:
    """Whether nothing in the text shows: only white space, control characters, signs of format and ``_UNSEEN``."""
    return all(map(_is_unseen, text))


def _is_unseen(sign: str) -> bool:
    if sign.isspace() or sign in _UNSEEN:
        return True
    return unicodedata.category(sign) in {'Cc', 'Cf'} and sign not in _SHOWN


def is_pair(value: object) -> bool:
    """A tuple, a list or a row of a table. A text of two letters and a set of two texts could be taken apart too."""
    if not isinstance(value, Collection) or isinstance(value, str | bytes | Set | Mapping):
        return False
    return getattr(value, 'ndim', 1) == 1 and len(value) == _PAIR


def plain(text: str) -> str:
    """The characters of a text, whatever its class says about itself.

    A member of ``class Status(str, Enum)`` is equal to its value, but ``str()`` and an f-string give its name.
    """
    return str.__str__(text)


def own_texts(values: object) -> tuple[str, ...] | None:
    """A copy of several texts, or None if it is something else, such as one text.

    What a caller gave can change while it is used, so only the copy is checked and used. What can be read only once is
    none: the caller could use it again, and then it would be empty. So is what has keys, whose values would be ignored.
    """
    if isinstance(values, str) or not isinstance(values, Collection) or getattr(values, 'ndim', 1) == 0:
        return None
    if callable(getattr(values, 'keys', None)):
        return None
    return _all_texts(list(values))


def _all_texts(values: list[object]) -> tuple[str, ...] | None:
    return tuple(map(plain, cast('list[str]', values))) if all(isinstance(one, str) for one in values) else None
