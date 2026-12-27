"""The words of a text and of a query, the same for every store."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING
from typing import Any
import unicodedata
from unicodedata import combining

import pytest

from terminology_semantic_index.words import LONGEST_WORD
from terminology_semantic_index.words import name_key
from terminology_semantic_index.words import split_words

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.parametrize(
    ('text', 'words'),
    [
        ('Alpha BETA 2', ['alpha', 'beta', '2']),
        ('(alpha), x-beta_c "d".', ['alpha', 'x', 'beta', 'c', 'd']),
        ('alpha\u2019s a\u2e42b a\ue000b', ['alpha', 's', 'a', 'b', 'a', 'b']),
        ('Café naïve Åkesson Ạỹ', ['cafe', 'naive', 'akesson', 'ay']),
        ('bjørn łódź straße', ['bjørn', 'łodz', 'straße']),
        ('ΆΛΦΑ йод việt', ['άλφα', 'йод', 'việt']),
        ('İstanbul', ['istanbul']),
        ('x\u0331y H\u0331', ['xy', 'h']),
        ('神経 病', ['神経', '病']),
        ('', []),
        (' -_ \u0301', []),
    ],
)
def test_words_are_runs_of_letters_and_digits_without_case_and_single_latin_accents(
    text: str, words: list[str]
) -> None:
    assert split_words(text) == tuple(words)
    assert split_words(' '.join(words)) == tuple(words), 'a word does not split again'


@pytest.mark.parametrize('text', ['Café', 'ΆΛΦΑ', 'йод', 'việt', 'Å', 'ᾳ'])
def test_a_text_has_the_same_words_however_its_accents_were_typed(text: str) -> None:
    forms = {split_words(unicodedata.normalize(form, text)) for form in ('NFC', 'NFD', 'NFKC')}
    assert len(forms) == 1


@pytest.mark.parametrize(
    ('one', 'other'), [('5 \u00b5g', '5 \u03bcg'), ('ΟΔΟΣ', 'οδοσ'), ('ΟΔΟΣ.Ω', 'ΟΔΟΣ Ω'), ('\u017f ϑ ϕ ẛ', 's θ φ s')]
)
def test_two_forms_of_a_letter_are_the_same_word(one: str, other: str) -> None:
    assert split_words(one) == split_words(other)


@pytest.mark.parametrize('accent', '\u0301\u1ab0\u1dc4\u20d7\ufe20')
def test_an_accent_without_a_composed_letter_is_ignored(accent: str) -> None:
    assert split_words(f'x{accent}y') == ('xy',)


# The soft hyphen, the zero-width non-joiner and joiner, the word joiner and the byte order mark.
INSIDE_A_WORD = '\u00ad\u200c\u200d\u2060\ufeff'


@pytest.mark.parametrize('sign', INSIDE_A_WORD)
@pytest.mark.parametrize('text', ['col{}our', '{}colour', 'colour{}', 'c{0}{0}olour', 'cólo{}ur', 'colo{}\u0301ur'])
def test_a_sign_that_does_not_show_and_ends_no_word_is_ignored(text: str, sign: str) -> None:
    hidden, plain = text.format(sign), text.format('')

    assert split_words(hidden) == split_words(plain) == ('colour',)
    assert name_key(hidden) == name_key(plain)


def test_a_zero_width_space_separates_words() -> None:
    assert split_words('tam\u200btam') == ('tam', 'tam')
    assert name_key('tam\u200btam') != name_key('tamtam')


def test_a_run_is_measured_without_the_signs_that_are_ignored() -> None:
    longest = 'a' * LONGEST_WORD
    assert split_words(f'{longest}\u00ad') == (longest,)


def test_repeated_words_stay_in_their_order() -> None:
    assert split_words('b a b') == ('b', 'a', 'b')


def test_a_run_longer_than_the_longest_word_is_left_out() -> None:
    longest = 'a' * LONGEST_WORD
    assert split_words(f'x {longest} {longest}a y') == ('x', longest, 'y')


# Marks in another order than Unicode wants. The last two hold characters that are two marks each.
DISORDER = {
    'in-turns': '\u0301\u0327' * 200,
    'one-kind-after-the-other': '\u0301' * 200 + '\u0327' * 200,
    'after-a-letter-with-an-accent': '\u00e9' + '\u0327\u0301' * 200,
    'of-two-parts': '\u0344' * 200 + '\u0f81' * 200,
    'around-a-sign-that-is-left-out': '\u0483' * 200 + '\u034f' + '\u0f81' * 200,
    'among-other-signs': '\u2260\u0301\u0327' * 200,
    'of-the-lowest-class': '\u0301\u0338' * 200,
}


def inversions(normalize: Callable[[Any, str], str], text: str) -> int:
    """How many pairs of marks behind one letter stand in the wrong order: what Python up to 3.12 walks through."""
    found, seen = 0, Counter[int]()
    for part in (part for letter in text for part in normalize('NFD', letter)):
        if place := combining(part):
            found += sum(times for other, times in seen.items() if other > place)
            seen[place] += 1
        else:
            seen.clear()
    return found


@pytest.mark.parametrize('marks', DISORDER.values(), ids=DISORDER)
def test_many_marks_in_disorder_are_put_in_order_before_python_does_it(
    marks: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Python up to 3.12 at least takes a time for it that grows with the square of their number."""
    normalize = unicodedata.normalize
    text = f'Lute a{marks} b'
    name, found = normalize('NFC', text).casefold(), split_words(normalize('NFC', text))

    def watched(form: Any, given: str) -> str:
        assert len(given) == 1 or inversions(normalize, given) <= 2 * len(given), 'Python has to sort'
        return normalize(form, given)

    monkeypatch.setattr(unicodedata, 'normalize', watched)

    assert (name_key(text), split_words(text)) == (name, found)
