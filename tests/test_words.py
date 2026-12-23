"""The words of a text and of a query, the same for every store."""

from __future__ import annotations

import unicodedata

import pytest

from terminology_semantic_index.words import LONGEST_WORD
from terminology_semantic_index.words import split_words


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


@pytest.mark.parametrize('text', ['Café', 'ΆΛΦΑ', 'йод', 'việt', 'Å'])
def test_a_text_has_the_same_words_however_its_accents_were_typed(text: str) -> None:
    forms = {split_words(unicodedata.normalize(form, text)) for form in ('NFC', 'NFD', 'NFKC')}
    assert len(forms) == 1


def test_repeated_words_stay_in_their_order() -> None:
    assert split_words('b a b') == ('b', 'a', 'b')


def test_a_run_longer_than_the_longest_word_is_left_out() -> None:
    longest = 'a' * LONGEST_WORD
    assert split_words(f'x {longest} {longest}a y') == ('x', longest, 'y')
