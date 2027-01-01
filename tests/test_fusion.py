"""How the scores of a store become a page, and the identity of a ranking."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterator
from decimal import Decimal
from fractions import Fraction
import json
import random
import subprocess
import sys
from typing import Any
from typing import Literal
from typing import cast

import numpy as np
import pytest

from terminology_semantic_index.fusion import Ranked
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.fusion import Span
from terminology_semantic_index.fusion import rank_by_places
from terminology_semantic_index.fusion import rank_candidates
from terminology_semantic_index.fusion import rank_matches
from terminology_semantic_index.store import Candidates
from terminology_semantic_index.store import RecordId

# A field: its kind, its lexical score and its similarity; None is what a field does not have.
type Field = tuple[int, float | None, float | None]
type Vectored = Literal['vector', 'hybrid']

A, B, C, D, E = (RecordId(key, 's') for key in 'abcde')
ALL = Span(0, 100)
# The weights under which the scores below were recorded.
ORIGINAL = Ranking(lexical_weight=0.55, vector_weight=0.45)
EVEN = Ranking(lexical_weight=0.5, vector_weight=0.5)


def candidates(records: dict[RecordId, list[Field]]) -> Candidates:
    ordered = sorted(records)
    fields = [(position, *field) for position, record in enumerate(ordered) for field in records[record]]
    return Candidates(
        records=ordered,
        record=np.array([field[0] for field in fields], dtype=np.int32),
        kind=np.array([field[1] for field in fields], dtype=np.int8),
        lexical=np.array([np.nan if field[2] is None else field[2] for field in fields], dtype=np.float64),
        similarity=np.array([np.nan if field[3] is None else field[3] for field in fields], dtype=np.float32),
    )


# --- the ranking -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('lexical', 'vector'),
    [(1.0, 0.0), (0.0, 1.0), (0.55, 0.45), (0.55, 1 - 0.55), (0.5, 0.5 + 1e-12)],
    ids=['words-only', 'vectors-only', 'mixed', 'not-exact-in-binary', 'within-the-tolerance'],
)
def test_a_ranking_keeps_weights_whose_sum_is_one_as_they_are_given(lexical: float, vector: float) -> None:
    ranking = Ranking(lexical_weight=lexical, vector_weight=vector)

    assert (ranking.lexical_weight, ranking.vector_weight) == (lexical, vector)


@pytest.mark.parametrize(
    ('lexical', 'vector'),
    [
        (1.1, -0.1),
        (-0.1, 1.1),
        (1 + 1e-10, 0.0),
        (0.5, 0.4),
        (0.6, 0.6),
        (0.5, 0.501),
        (float('nan'), 1.0),
        (0.0, 0.0),
    ],
)
def test_a_ranking_refuses_weights_outside_0_to_1_or_with_another_sum(lexical: float, vector: float) -> None:
    with pytest.raises(ValueError, match='weights of a ranking'):
        _ = Ranking(lexical_weight=lexical, vector_weight=vector)


@pytest.mark.parametrize('kind', [np.float32, np.float64, Decimal, Fraction], ids=lambda kind: kind.__name__)
def test_the_weights_of_a_ranking_can_be_numbers_of_any_type(kind: Callable[[Any], Any]) -> None:
    ranking = Ranking(lexical_weight=kind(0.25), vector_weight=kind(0.75))

    assert [type(weight) for weight in (ranking.lexical_weight, ranking.vector_weight)] == [float, float]
    assert ranking.identity('store/1') == Ranking(lexical_weight=0.25, vector_weight=0.75).identity('store/1')


@pytest.mark.parametrize(
    ('lexical', 'vector'),
    [
        (np.float16(0.3), np.float16(0.7)),  # whose sum is 1.0002 with 64 bits
        ('0.3', '0.7'),
        (None, 1.0),
        ([0.3], [0.7]),
        (10**400, 0.0),
        (np.array([0.3, 0.7]), 0.0),
        (np.datetime64('2026-01-01'), 0.0),
    ],
)
def test_weights_that_are_no_numbers_or_only_nearly_right_are_refused(lexical: Any, vector: Any) -> None:
    with pytest.raises(ValueError, match='weights of a ranking'):
        _ = Ranking(lexical_weight=lexical, vector_weight=vector)


def test_the_two_weights_can_be_of_two_types() -> None:
    ranking = Ranking(lexical_weight=cast('Any', Decimal('0.25')), vector_weight=0.75)

    assert ranking == Ranking(lexical_weight=0.25, vector_weight=0.75)


def leaves(value: object) -> Iterator[object]:
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            yield from leaves(item)
    else:
        yield value


def test_the_identity_is_canonical_json_of_the_store_the_weights_and_the_two_versions() -> None:
    identity = Ranking(lexical_weight=0.25, vector_weight=0.75).identity('a-store/7')

    document = json.loads(identity)
    canonical = {json.dumps(document, sort_keys=True, separators=ends) for ends in [(',', ':'), (', ', ': ')]}
    assert identity in canonical
    found = list(leaves(document))
    assert {'a-store/7', 0.25, 0.75} <= set(found)
    # The versions of the fusion and of the analyser are in it too; their form is free.
    assert len(found) >= 5


def test_equal_settings_give_the_same_identity_and_every_difference_another() -> None:
    base = Ranking().identity('store/1')

    assert Ranking(lexical_weight=0.3, vector_weight=0.7).identity('store/1') == base
    assert Ranking(lexical_weight=1, vector_weight=0).identity('s') == Ranking(
        lexical_weight=1.0, vector_weight=0.0
    ).identity('s')
    others = [
        Ranking().identity('store/2'),
        Ranking(lexical_weight=0.3 + 1e-12, vector_weight=0.7).identity('store/1'),
        Ranking(lexical_weight=0.3, vector_weight=0.7 + 1e-12).identity('store/1'),
        Ranking(lexical_weight=0.7, vector_weight=0.3).identity('store/1'),
    ]
    assert len({base, *others}) == 5


# --- vector and hybrid mode ------------------------------------------------------------------------------------------


def test_each_score_is_scaled_over_all_fields_and_weighed_with_the_ranking() -> None:
    fields = candidates({A: [(0, 2.0, 0.25)], B: [(0, 6.0, 0.5)], C: [(1, None, 0.75)]})

    page = rank_candidates(fields, {}, Ranking(lexical_weight=0.25, vector_weight=0.75), 'hybrid', ALL)

    assert page == [Ranked(C, 0.75, 0.0, 1.0, 1), Ranked(B, 0.625, 1.0, 0.5, 0), Ranked(A, 0.0, 0.0, 0.0, 0)]


def test_vector_mode_ranks_by_the_similarity_alone() -> None:
    fields = candidates({A: [(0, 9.0, 0.25)], B: [(0, None, 0.75)]})

    page = rank_candidates(fields, {}, Ranking(lexical_weight=0.9, vector_weight=0.1), 'vector', ALL)

    assert [(hit.record, hit.score, hit.vector) for hit in page] == [(B, 1.0, 1.0), (A, 0.0, 0.0)]


def test_similarities_that_scale_to_one_score_keep_their_order() -> None:
    """Products of very long and very short vectors in one search: the scale from 0 to 1 cannot tell the small ones apart."""
    fields = candidates({A: [(0, None, 1e-11)], B: [(0, None, 3e-11)], C: [(0, None, 1e6)], D: [(0, None, -1e6)]})

    page = rank_candidates(fields, {}, EVEN, 'vector', ALL)

    assert [(hit.record, hit.score) for hit in page] == [(C, 1.0), (B, 0.5), (A, 0.5), (D, 0.0)]


@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
def test_equal_scores_scale_to_1_and_the_records_are_ordered_by_key_and_source(mode: Vectored) -> None:
    records = [RecordId('a', 'z'), RecordId('b', 'a'), RecordId('b', 'b')]
    fields = candidates({record: [(0, 3.0, -0.5)] for record in records})

    page = rank_candidates(fields, {}, EVEN, mode, ALL)

    assert [hit.record for hit in page] == records
    assert {(hit.lexical, hit.vector) for hit in page} == {(1.0, 1.0)}
    assert {hit.score for hit in page} == {1.0}


def test_a_record_has_its_best_field_and_on_equal_scores_the_kind_that_comes_first() -> None:
    fields = candidates(
        {
            A: [(0, 1.0, 0.0), (2, 3.0, 1.0)],
            # Both score 0.5: the field of kind 0 has its similarity, the one of kind 1 its words.
            B: [(1, 3.0, 0.0), (0, 1.0, 1.0)],
        }
    )

    page = rank_candidates(fields, {}, EVEN, 'hybrid', ALL)

    assert page == [Ranked(A, 1.0, 1.0, 1.0, 2), Ranked(B, 0.5, 0.0, 1.0, 0)]


def test_a_field_without_a_vector_competes_by_its_words_in_hybrid_mode_only() -> None:
    fields = candidates({A: [(0, 5.0, None), (1, 1.0, 0.25)], B: [(0, 1.0, 0.75)]})

    hybrid = rank_candidates(fields, {}, Ranking(lexical_weight=0.75, vector_weight=0.25), 'hybrid', ALL)
    vector = rank_candidates(fields, {}, EVEN, 'vector', ALL)

    assert hybrid == [Ranked(A, 0.75, 1.0, 0.0, 0), Ranked(B, 0.25, 0.0, 1.0, 0)]
    assert [(hit.record, hit.score, hit.kind) for hit in vector] == [(B, 1.0, 0), (A, 0.0, 1)]


@pytest.mark.parametrize(('mode', 'lexical'), [('vector', 0.0), ('hybrid', 1.0)])
def test_exact_matches_come_first_with_score_1_also_if_they_are_no_candidates(mode: Vectored, lexical: float) -> None:
    fields = candidates({A: [(0, 9.0, 0.9)], C: [(0, 1.0, 0.1), (1, 9.0, 0.9)]})

    page = rank_candidates(fields, {D: 2, C: 3}, EVEN, mode, ALL)

    assert page[:2] == [Ranked(C, 1.0, lexical, 1.0, 3), Ranked(D, 1.0, lexical, 1.0, 2)]
    assert [(hit.record, hit.score) for hit in page[2:]] == [(A, 1.0)]


def paged(fields: Candidates, exact: dict[RecordId, int], size: int) -> list[RecordId]:
    pages = [rank_candidates(fields, exact, EVEN, 'hybrid', Span(offset, size)) for offset in range(0, 12, size)]
    assert all(len(page) <= size for page in pages)
    return [hit.record for page in pages for hit in page]


@pytest.mark.parametrize('size', [1, 2, 3, 5])
def test_pages_of_equal_scores_and_exact_matches_have_no_gap_and_no_repetition(size: int) -> None:
    records = [RecordId(f'k{number}', 's') for number in range(9)]
    fields = candidates({record: [(0, 3.0, 0.5)] for record in records})
    exact = {records[8]: 0, records[5]: 0, records[2]: 0, RecordId('k9', 's'): 0, RecordId('a', 's'): 0}
    expected = [*sorted(exact), *(record for record in records if record not in exact)]

    assert paged(fields, exact, size) == expected


@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
def test_a_page_beyond_the_end_and_a_search_without_any_record_are_empty(mode: Vectored) -> None:
    one = candidates({A: [(0, 1.0, 0.5)]})

    assert rank_candidates(one, {}, EVEN, mode, Span(1, 10)) == []
    assert rank_candidates(one, {B: 0}, EVEN, mode, Span(2, 10)) == []
    assert rank_candidates(candidates({}), {}, EVEN, mode, ALL) == []
    assert [hit.record for hit in rank_candidates(candidates({}), {B: 0}, EVEN, mode, ALL)] == [B]


# --- lexical mode ----------------------------------------------------------------------------------------------------


def test_word_scores_are_scaled_and_each_record_has_its_best_field() -> None:
    fields = [(B, 2, 6.0), (A, 1, 2.0), (B, 0, 2.0), (A, 0, 2.0), (C, 1, 4.0), (C, 0, 4.0)]

    page = rank_matches(iter(fields), {}, ALL)

    assert page == ([Ranked(B, 1.0, 1.0, 0.0, 2), Ranked(C, 0.5, 0.5, 0.0, 0), Ranked(A, 0.0, 0.0, 0.0, 0)], 3)


def test_equal_word_scores_scale_to_1_and_the_records_are_ordered_by_key_and_source() -> None:
    fields = [(RecordId('b', 'a'), 0, 2.0), (RecordId('a', 'z'), 0, 2.0), (RecordId('b', 'b'), 0, 2.0)]

    page, total = rank_matches(fields, {}, Span(1, 5))

    assert [(hit.record, hit.score) for hit in page] == [(RecordId('b', 'a'), 1.0), (RecordId('b', 'b'), 1.0)]
    assert total == 3


def test_exact_matches_of_a_word_search_come_first_and_count_once() -> None:
    fields = [(A, 0, 5.0), (C, 0, 1.0), (C, 1, 5.0), (E, 0, 1.0)]
    exact = {D: 2, C: 3, B: 0}

    pages = [rank_matches(fields, exact, Span(offset, 2)) for offset in (0, 2, 4, 6)]

    assert [total for _, total in pages] == [5, 5, 5, 5]
    assert [hit for page, _ in pages for hit in page] == [
        Ranked(B, 1.0, 1.0, 0.0, 0),
        Ranked(C, 1.0, 1.0, 0.0, 3),
        Ranked(D, 1.0, 1.0, 0.0, 2),
        Ranked(A, 1.0, 1.0, 0.0, 0),
        Ranked(E, 0.0, 0.0, 0.0, 0),
    ]


def test_a_word_score_tie_after_scaling_is_decided_by_record_not_raw_score() -> None:
    low, high = 0.125, 2.625
    weaker, stronger = 1.7500000000000002, 1.7500000000000004
    score = (weaker - low) / (high - low)
    assert weaker < stronger and score == (stronger - low) / (high - low)
    fields = [(C, 0, stronger), (D, 0, low), (A, 0, high), (B, 1, weaker)]

    page, total = rank_matches(fields, {A: 0, E: 0}, Span(2, 1))

    assert (page, total) == ([Ranked(B, score, score, 0.0, 1)], 5)


def test_a_word_search_without_a_match_is_empty() -> None:
    assert rank_matches([], {}, ALL) == ([], 0)


WITHOUT_NUMPY = """
import sys
sys.modules['numpy'] = None  # every import of it fails from here on
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.fusion import Ranking, Span, rank_candidates, rank_matches
from terminology_semantic_index.store import Candidates, RecordId
record = RecordId('a', 's')
print(rank_matches([(record, 0, 2.0)], {}, Span(0, 1))[1])
try:
    rank_candidates(Candidates(records=[record], record=[0], kind=[0], lexical=[1.0], similarity=[1.0]),
                    {}, Ranking(), 'vector', Span(0, 1))
except IndexCapabilityError:
    print('refused')
"""


def test_only_vector_and_hybrid_search_need_numpy() -> None:
    run = subprocess.run(  # noqa: S603 - the script above
        [sys.executable, '-c', WITHOUT_NUMPY], capture_output=True, text=True, check=False, timeout=60
    )

    assert run.returncode == 0, run.stderr
    assert run.stdout.split() == ['1', 'refused']


# --- the scores of today ---------------------------------------------------------------------------------------------


def generated() -> dict[RecordId, list[Field]]:
    """Uneven scores, so that another order of operations changes the last bit."""
    draw = random.Random(7).random  # noqa: S311 - fixed input, not a secret
    return {
        RecordId(f'k{number}', 's'): [
            (int(draw() * 3), None if draw() < 0.3 else 0.1 + 11 * draw(), 1.3 * draw() - 0.3)
            for _ in range(1 + int(draw() * 3))
        ]
        for number in range(6)
    }


def bits(page: list[Ranked]) -> list[tuple[str, str, str, str, int]]:
    return [(h.record.key, h.score.hex(), h.lexical.hex(), h.vector.hex(), h.kind) for h in page]


# Recorded from ranking.rank_fields and ranking.rank_words ('bm25' there) on `generated()`, without a filter.
TODAY: dict[str, list[tuple[str, str, str, str, int]]] = {
    'vector': [
        ('k2', '0x1.0000000000000p+0', '0x1.d76da98c3c4dep-1', '0x1.0000000000000p+0', 2),
        ('k5', '0x1.9a69abbcf4d82p-1', '0x0.0p+0', '0x1.9a69abbcf4d82p-1', 1),
        ('k3', '0x1.23906fb70650ep-1', '0x1.77fab27888053p-2', '0x1.23906fb70650ep-1', 0),
        ('k0', '0x1.0a073795f37f8p-1', '0x1.6ee011c4860f9p-4', '0x1.0a073795f37f8p-1', 0),
        ('k1', '0x1.a1d8f6962915ep-2', '0x0.0p+0', '0x1.a1d8f6962915ep-2', 0),
        ('k4', '0x1.1c5adf1d15e91p-2', '0x1.0000000000000p+0', '0x1.1c5adf1d15e91p-2', 0),
    ],
    'hybrid': [
        ('k2', '0x1.e9af83a6bac48p-1', '0x1.d76da98c3c4dep-1', '0x1.0000000000000p+0', 2),
        ('k4', '0x1.5994723358214p-1', '0x1.0000000000000p+0', '0x1.1c5adf1d15e91p-2', 0),
        ('k3', '0x1.d53246b3d07eep-2', '0x1.77fab27888053p-2', '0x1.23906fb70650ep-1', 0),
        ('k5', '0x1.715f1a9075f5cp-2', '0x0.0p+0', '0x1.9a69abbcf4d82p-1', 1),
        ('k0', '0x1.21dee7ab93fb5p-2', '0x1.6ee011c4860f9p-4', '0x1.0a073795f37f8p-1', 0),
        ('k1', '0x1.78101120be93bp-3', '0x0.0p+0', '0x1.a1d8f6962915ep-2', 0),
    ],
    'lexical': [
        ('k4', '0x1.0000000000000p+0', '0x1.0000000000000p+0', '0x0.0p+0', 0),
        ('k2', '0x1.d76da98c3c4dep-1', '0x1.d76da98c3c4dep-1', '0x0.0p+0', 2),
        ('k3', '0x1.77fab27888053p-2', '0x1.77fab27888053p-2', '0x0.0p+0', 0),
        ('k0', '0x1.6ee011c4860f9p-4', '0x1.6ee011c4860f9p-4', '0x0.0p+0', 0),
        ('k1', '0x0.0p+0', '0x0.0p+0', '0x0.0p+0', 0),
    ],
}


@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
def test_vector_and_hybrid_scores_are_those_of_today_to_the_last_bit(mode: Vectored) -> None:
    assert bits(rank_candidates(candidates(generated()), {}, ORIGINAL, mode, ALL)) == TODAY[mode]


def test_word_scores_are_those_of_today_to_the_last_bit() -> None:
    fields = [(record, k, lex) for record, rows in generated().items() for k, lex, _ in rows if lex is not None]

    assert bits(rank_matches(fields, {}, ALL)[0]) == TODAY['lexical']


def test_a_record_without_any_similarity_is_not_on_a_page_in_vector_mode() -> None:
    fields = candidates({A: [(0, None, 0.5)], B: [(0, 1.0, None)], C: [(0, None, 0.25)]})

    assert [hit.record for hit in rank_candidates(fields, {}, EVEN, 'vector', ALL)] == [A, C]
    assert [hit.record for hit in rank_candidates(fields, {A: 0}, EVEN, 'vector', ALL)] == [A, C]


def test_the_identity_of_the_default_ranking_does_not_change_unnoticed() -> None:
    """Every stored admission hangs on this text. Another one needs a new evaluation of every production build."""
    assert Ranking().identity('store') == (
        '{"fusion":1,"lexical_weight":0.3,"store":"store","vector_weight":0.7,"words":"words-2"}'
    )


def test_a_field_without_a_word_scores_0_also_if_all_others_score_the_same() -> None:
    fields = candidates({A: [(0, None, 0.5)], B: [(0, 2.0, 0.5)]})

    page = rank_candidates(fields, {}, EVEN, 'hybrid', ALL)

    assert [(hit.record, hit.score, hit.lexical) for hit in page] == [(B, 1.0, 1.0), (A, 0.5, 0.0)]


def test_a_page_that_ends_among_equal_scores_is_not_longer_than_its_limit() -> None:
    fields = candidates({A: [(0, None, 0.0)], B: [(0, None, 1.0)], C: [(0, None, 0.0)], D: [(0, None, 0.0)]})

    assert [hit.record for hit in rank_candidates(fields, {}, EVEN, 'vector', Span(0, 2))] == [B, A]


def test_two_equal_texts_of_one_kind_give_one_hit() -> None:
    fields = candidates({A: [(0, None, 0.0), (1, None, 1.0), (1, None, 1.0)], B: [(0, None, 0.5)]})

    page = rank_candidates(fields, {}, EVEN, 'vector', ALL)

    assert [(hit.record, hit.kind, hit.vector) for hit in page] == [(A, 1, 1.0), (B, 0, 0.5)]


def test_a_weight_of_minus_zero_is_the_same_setting_as_zero() -> None:
    assert Ranking(lexical_weight=-0.0, vector_weight=1).identity('s') == (
        Ranking(lexical_weight=0.0, vector_weight=1.0).identity('s')
    )
    assert Ranking(lexical_weight=1, vector_weight=-0.0).identity('s') == (
        Ranking(lexical_weight=1.0, vector_weight=0.0).identity('s')
    )


@pytest.mark.parametrize('limit', [1, 2, 3, 10])
def test_by_places_a_record_that_is_in_neither_list_is_left_out(limit: int) -> None:
    both, similar, worded, neither = (RecordId(key, 's') for key in 'abcd')
    fields = candidates(
        {
            both: [(0, 2.0, 0.5)],
            similar: [(0, None, 0.9)],
            worded: [(0, 1.0, None)],
            neither: [(0, None, None)],
        }
    )

    assert rank_by_places(fields, 60, limit) == [both, similar, worded][:limit]


@pytest.mark.parametrize('swapped', [False, True])
def test_places_with_exactly_the_same_sum_are_a_tie_that_the_key_decides(swapped: bool) -> None:
    """1/66 + 1/99 and 1/72 + 1/88 are both 5/198, but not as sums of binary numbers."""
    count, one, other = 40, (6, 39), (12, 28)
    first, second = (other, one) if swapped else (one, other)
    by_words = {first[0]: 'a', second[0]: 'b'}
    by_vector = {first[1]: 'a', second[1]: 'b'}
    keys = [f'k{number}' for number in range(count - 2)]
    words = iter(keys)
    vectors = iter(reversed(keys))
    lexical = {by_words.get(place) or next(words): -float(place) for place in range(1, count + 1)}
    similar = {by_vector.get(place) or next(vectors): -place / 64 for place in range(1, count + 1)}
    fields = candidates({RecordId(key, 's'): [(0, lexical[key], similar[key])] for key in lexical})

    order = [record.key for record in rank_by_places(fields, 60, count)]

    assert order.index('b') == order.index('a') + 1
