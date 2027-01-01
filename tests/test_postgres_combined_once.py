"""A combined search on PostgreSQL computes the word scores once for each scan of the vectors, and answers as before.

Needs a server, see ``postgres_subject``.

Damage that other tests hold already: a lost or added row of parts (``test_a_search_for_a_word_with_another_number_of_
parts_raises``), and for a single word a vector row at another position than its field (``test_damage_is_an_error_also_
among_the_fields_that_are_not_sent``), both in ``test_postgres_store``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing
import itertools
import re
from typing import TYPE_CHECKING
from typing import Any

import pytest

from index_subject import opened
from postgres_subject import Server
from postgres_subject import server
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.store import BuildGoneError
from terminology_semantic_index.store import Filter
from test_match_types import ACTIVE
from test_postgres_store import drop_parts
from test_postgres_store import require_parts
from test_postgres_word_page import CONDITIONS
from test_postgres_word_page import SOLO
from test_postgres_word_page import answer
from test_postgres_word_page import build_of
from test_postgres_word_page import damageable
from test_postgres_word_page import differing
from test_postgres_word_page import nasty
from test_postgres_word_page import on_schema
from test_postgres_word_page import pooled

if TYPE_CHECKING:
    from terminology_semantic_index.postgres_store import PostgresStore


@pytest.fixture
def made() -> Iterator[Server]:
    with closing(Server(server())) as fresh:
        yield fresh


# The statements of one search. The scan is the statement that reads the parts together with the vectors.

COUNT_OF_EACH_WORD = re.compile(r'GROUP BY word\s*$')


def statements_of_parts(made: Server, query: str, condition: Filter) -> tuple[list[str], list[str]]:
    """The scans, and the other statements that read the parts, without the count of the rows of each asked word."""
    build = damageable(made)
    require_parts(made, build)
    index = opened(on_schema(made))
    _ = index.search_page(query, condition=condition)  # what a handle reads once is not recorded
    sent: list[str] = []
    made.before = lambda _, statement: sent.append(statement)
    page = index.search_page(query, condition=condition)
    made.before = None
    assert page.total >= 2, 'the search found nothing to score'
    # The engine asks before and after a search whether the build is still there, which names every table of it.
    reading = [one for one in sent if '.parts_' in one and not one.startswith('SELECT EXISTS')]
    scans = [statement for statement in reading if '.vectors_' in statement]
    assert scans, 'no scan of the vectors takes the word scores from the parts'
    others = [one for one in reading if one not in scans and not COUNT_OF_EACH_WORD.search(one)]
    return scans, others


@pytest.mark.parametrize('query', ['zebra kidney', 'kidney', 'zebra zebra kidney'])
def test_a_combined_search_computes_the_word_scores_only_in_its_scan(made: Server, query: str) -> None:
    scans, others = statements_of_parts(made, query, Filter())

    assert len(scans) == 1
    assert others == [], 'the parts were read once more beside the scan'


def test_a_filtered_combined_search_only_counts_the_parts_beside_its_scan(made: Server) -> None:
    scans, others = statements_of_parts(made, 'zebra kidney', ACTIVE)

    assert len(scans) == 1
    assert len(others) <= 1, others
    grouping = [one for one in others if re.search(r'\b(GROUP|ORDER) BY\b', one)]
    assert grouping == [], 'the parts were grouped or sorted by field beside the scan'


# The answers are those of the build without its parts, which is searched as 1.0 did.

ASKED = ('renal tumor', 'tumors', 'renal renal tumor', 'common tumor', 'tied cyst', 'nobody', 'nobody tumor', '+++')
# Offset and limit: the exact names of "renal tumor" fill a part or all of the page, and pages at and beyond the end.
WINDOWS = ((0, 2), (2, 3), (5, 3), (30, 10), (1000, 5))


def combined_answers(store: PostgresStore) -> dict[str, str]:
    index = opened(store)
    answers: dict[str, str] = {}
    for query, (name, condition), matched in itertools.product(ASKED, CONDITIONS.items(), (False, True)):
        page = index.search_page(query, condition=condition, limit=100, include_matched_text=matched)
        answers[f'{query!r} {name} matched text={matched}'] = answer(page)
    for query, (name, condition), (offset, limit) in itertools.product(
        ('renal tumor', 'common tumor'), CONDITIONS.items(), WINDOWS
    ):
        page = index.search_page(query, condition=condition, offset=offset, limit=limit, include_matched_text=True)
        answers[f'{query!r} {name} from {offset} to {limit}'] = answer(page)
    return answers


def test_a_combined_search_answers_the_same_without_the_table_of_parts(made: Server) -> None:
    _, build = build_of(made, nasty())
    require_parts(made, build)
    with pooled(made) as reusing:
        with_parts = combined_answers(reusing)
        first = opened(reusing).search_page('renal tumor', limit=4)
    assert [hit.score for hit in first.hits] == [1.0] * 4, 'no exact names'

    drop_parts(made, build)  # as 1.0 made it
    with pooled(made) as reusing:
        without = combined_answers(reusing)

    assert differing(with_parts, without) == []


# Damage to the vector row of a field with a word. ``solo`` has one field, "zebra kidney".

DAMAGE = {
    'the-vector-row-lost': f'DELETE FROM {{schema}}.vectors_{{build}} WHERE record = {SOLO}',  # noqa: S608
    # The record has as many rows of vectors as before, so only its words show that the field lost its row.
    'another-row-in-its-place': f'UPDATE {{schema}}.vectors_{{build}} SET position = 9 WHERE record = {SOLO}',  # noqa: S608
}


@pytest.mark.parametrize('condition', [Filter(), ACTIVE], ids=['all', 'filtered'])
@pytest.mark.parametrize('damage', DAMAGE)
def test_a_combined_search_of_several_words_raises_for_a_field_without_its_vector_row(
    made: Server, damage: str, condition: Filter
) -> None:
    build = damageable(made)
    require_parts(made, build)
    index = opened(on_schema(made))
    asked: dict[str, Any] = {'query': 'zebra kidney', 'condition': condition}
    assert index.search_page(**asked).total >= 2
    _ = made.execute(DAMAGE[damage].format(schema=made.schemas[0], build=build))

    with pytest.raises(IndexStorageError, match='do not match') as refused:
        _ = index.search_page(**asked)

    assert not isinstance(refused.value, BuildGoneError)
