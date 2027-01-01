"""Rules of the words that hold for every text."""

from __future__ import annotations

import sys
import unicodedata

from hypothesis import assume
from hypothesis import given
from hypothesis import strategies as st

from terminology_semantic_index.words import LONGEST_WORD
from terminology_semantic_index.words import name_key
from terminology_semantic_index.words import split_words

_LETTERS = st.characters(categories=['L'], max_codepoint=0x2000)
# Pieces of a text. Hypothesis joins several alphabets into one, and accents would then be rare. So each has its piece.
_PIECES = st.one_of(
    st.text(st.characters(), max_size=4),
    st.text(_LETTERS, max_size=4),
    st.text(st.characters(min_codepoint=0x1EA0, max_codepoint=0x1EF9), max_size=2),  # Vietnamese, often two accents
    st.text(st.characters(categories=['Mn'], max_codepoint=0x2100), max_size=2),
    st.text(st.sampled_from('\u0300\u0301\u0308\u0313'), max_size=2),  # accents of many composed letters
    st.sampled_from([' ', '-', '_', '\n', '0']),
)
_LONG = st.builds(str.__mul__, _LETTERS, st.integers(LONGEST_WORD - 2, LONGEST_WORD + 2))
TEXTS = st.builds(
    lambda pieces, long, end: ''.join([*pieces, long, *end]),
    st.lists(_PIECES, max_size=12),
    st.just('') | st.just('') | _LONG,
    st.lists(_PIECES, max_size=2),
)


def _paired(letter: str) -> bool:
    """Whether Unicode maps this letter to one capital and that one back to the same small letter.

    Not so for the German sharp s (its capital has two letters), for the Turkish i without a dot (its capital is that
    of i) and for the Greek sigma at the end of a word (its capital is that of the other sigma).
    """
    capital = letter.upper()
    return len(capital) == 1 and capital.lower() == letter.lower()


@given(TEXTS)
def test_a_word_has_1_to_255_letters_and_digits(text: str) -> None:
    assert all(word.isalnum() and len(word) <= LONGEST_WORD for word in split_words(text))


@given(TEXTS)
def test_splitting_the_words_again_changes_nothing(text: str) -> None:
    words = split_words(text)

    assert split_words(' '.join(words)) == words


def test_a_syllable_with_an_ignored_accent_between_its_parts_does_not_split_again() -> None:
    words = split_words('\u1100\u0301\u1161')

    assert split_words(' '.join(words)) == words


@given(TEXTS)
def test_a_text_has_the_same_words_with_composed_and_with_separate_accents(text: str) -> None:
    composed, separate = (split_words(unicodedata.normalize(form, text)) for form in ('NFC', 'NFD'))

    assert composed == separate == split_words(text)


@given(TEXTS)
def test_capitals_make_no_difference_where_each_letter_has_one(text: str) -> None:
    # The rule is about the composed letters: the capital of ΐ is three characters, although each of its parts has one.
    composed = ''.join(filter(_paired, unicodedata.normalize('NFC', text)))
    assume(all(map(_paired, unicodedata.normalize('NFC', composed))))

    assert split_words(composed.upper()) == split_words(composed)


def test_two_forms_of_a_letter_are_the_same_word_with_a_separate_accent_too() -> None:
    assert split_words('\u03f5\u0300') == split_words('\u03b5\u0300')


_DISORDER = st.lists(
    st.text(
        st.sampled_from(
            'a\u00e9 1!\u2260\u0301\u0327\u0344\u0345\u0334\u05b0\u0f71\u0f73\u0f81\u1100\u1161\u3099\uff9e'
        ),
        max_size=60,
    )
).map(''.join)


@given(_DISORDER)
def test_marks_in_any_order_and_number_give_the_name_that_unicode_defines(text: str) -> None:
    assert name_key(text) == ' '.join(unicodedata.normalize('NFC', text).casefold().split())


def test_every_mark_that_can_be_sorted_is_a_sign_and_no_letter() -> None:
    """So that a run of such marks is found without a list of them."""
    for code in range(sys.maxunicode + 1):
        parts = unicodedata.normalize('NFD', chr(code))
        if all(map(unicodedata.combining, parts)):
            assert code > 0x2FF and not chr(code).isalnum() and not chr(code).isspace(), hex(code)
