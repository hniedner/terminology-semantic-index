"""PostgreSQL matched text uses the same raw field scores as the search that ranked the page."""

from __future__ import annotations

from contextlib import closing
from operator import attrgetter
from typing import TYPE_CHECKING

import pytest

from index_subject import SOURCE
from index_subject import record
from index_subject import served
from postgres_subject import Server
from postgres_subject import server as live_server
from store_contract import BUILD
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import PageFields
from terminology_semantic_index.store import RecordId
from terminology_semantic_index.vectors import vector_bytes
from test_matched_text import Directed
from test_matched_text import aliases
from test_matched_text import bits
from test_matched_text import without_matched_text
from test_postgres_statements import DatabaseError
from test_postgres_statements import failed
from test_postgres_statements import server
from test_postgres_statements import store_on
from test_postgres_store import drop_parts
from test_postgres_store import has_parts
from test_postgres_store import of_the_collection
from test_postgres_store import require_parts

if TYPE_CHECKING:
    from collections.abc import Iterator

    from terminology_semantic_index.fusion import Mode
    from terminology_semantic_index.results import WordMatch
    from terminology_semantic_index.store import Candidates
    from terminology_semantic_index.store import Nearest
    from terminology_semantic_index.store import Store

WORDS = ('zinc', 'apple', 'fig', 'tourmaline')
QUERY = ' '.join(WORDS)
TARGET = RecordId('target', SOURCE)
TITLE = 'Mineral samples'
HYBRID_ALIAS = 'Fig \tAPPLE  Tourmaline zinc apple field notes'
LEXICAL_ALIAS = 'ZiNC \tAPPLE  FIG tourmaline zinc apple fig Tourmaline'
VECTOR = vector_bytes([1.0, 0.0])

type Scores = tuple[str | None, str | None]


def page_reader(store: Store) -> PageFields:
    assert isinstance(store, PageFields)
    return store


def score_bits(fields: Candidates | Nearest, number: int) -> list[Scores]:
    # Both scans give the fields of one record in stored position order.
    selected = fields.record == number
    return [
        (bits(word), bits(vector))
        for word, vector in zip(fields.lexical[selected].tolist(), fields.similarity[selected].tolist(), strict=True)
    ]


def mark_parts(made: Server, build: str) -> int:
    """Make the two scoring routes observably different even when their sums round alike."""
    schema = made.schemas[0]
    # Only the two target aliases change. Keep the term and field keys and the part counts intact.
    changed = made.execute(
        f'UPDATE {schema}.parts_{build} p SET part = p.part * 0.75 '  # noqa: S608 - fixture schema and build id
        f'FROM {schema}.records_{build} r WHERE r.number = p.record AND r.key = %s AND r.source = %s '
        'AND p.word = %s RETURNING p.record, p.position',
        (*TARGET, 'apple'),
    )
    assert sorted(position for _, position in changed) == [1, 2]
    (number,) = {number for number, _ in changed}
    return number


@pytest.fixture
def made() -> Iterator[Server]:
    with closing(Server(live_server())) as database:
        _ = database.schema()
        yield database


@pytest.mark.parametrize('with_parts', [True, False], ids=['with-parts', 'without-parts'])
def test_postgres_matched_text_replays_each_pages_own_scores(made: Server, with_parts: bool) -> None:
    provider = Directed({QUERY: 16.0, 'Distant': -16.0, HYBRID_ALIAS: 12.0, LEXICAL_ALIAS: 4.0})
    ranking = Ranking(lexical_weight=0.15, vector_weight=0.85)
    rows = [
        record('exact', QUERY),
        aliases(TARGET.key, TITLE, HYBRID_ALIAS, LEXICAL_ALIAS),
        record('low', 'Distant'),
        record('other', 'zinc weather'),
        *(record(f'filler-{at:02}', 'Background') for at in range(32)),
    ]
    build = served(SemanticIndex(of_the_collection(made), provider, ranking=ranking), rows).build_id
    require_parts(made, build)
    if with_parts:
        number = mark_parts(made, build)
    else:
        drop_parts(made, build)
        assert not has_parts(made, build)
        number = None

    store = of_the_collection(made)  # discover the parts route after the fixture's SQL, with an empty handle cache
    index = SemanticIndex(store, provider, ranking=ranking)
    condition = Filter()
    flat = store.candidates(build, WORDS, VECTOR, condition)
    flat_scores = score_bits(flat, flat.records.index(TARGET))
    with closing(store.words(build, WORDS, condition)) as matches:
        assert sorted(score.hex() for one, _, score in matches if one == TARGET) == sorted(
            word for word, _ in flat_scores if word is not None
        )

    hybrid_scores = flat_scores
    if number is not None:
        with store.narrow(build, WORDS, VECTOR, condition) as narrowed:
            nearest = narrowed.nearest(32)
            assert narrowed.identify([number]) == [TARGET]
        assert (nearest.lowest, nearest.highest) == (-16.0, 16.0)
        assert nearest.lowest not in nearest.similarity  # the narrowed scan omitted the distant record
        hybrid_scores = score_bits(nearest, number)
        different = [
            flat_word != part_word for (flat_word, _), (part_word, _) in zip(flat_scores, hybrid_scores, strict=True)
        ]
        print(f'PostgreSQL target fields with different flat and parts scores: {sum(different)}')  # noqa: T201 - score diagnostic
        assert different == [False, True, True]

    lexical_scores: list[Scores] = [(word, None) for word, _ in flat_scores]
    vector_scores: list[Scores] = [(None, vector) for _, vector in flat_scores]
    cases: tuple[tuple[Mode, WordMatch, str, bytes | None, list[Scores], float], ...] = (
        ('lexical', 'any', LEXICAL_ALIAS, None, lexical_scores, 0.0),
        ('lexical', 'all', LEXICAL_ALIAS, None, lexical_scores, 0.0),
        ('vector', 'any', HYBRID_ALIAS, VECTOR, vector_scores, 0.875),
        ('hybrid', 'any', HYBRID_ALIAS, VECTOR, hybrid_scores, 0.875),
    )
    for mode, match, winner, vector, expected, similarity in cases:
        if mode == 'lexical' and with_parts:
            # The server ranks by the parts, and compares the score of each hit with its text.
            with pytest.raises(IndexStorageError, match='do not match'):
                _ = index.search_page(QUERY, mode=mode, word_match=match, offset=1, limit=1)
        else:
            before = index.search_page(QUERY, mode=mode, word_match=match, offset=1, limit=1)
            [base] = before.hits
            assert (base.record.key, base.matched_on, base.vector) == (TARGET.key, 'synonym', similarity)

            page = index.search_page(QUERY, mode=mode, word_match=match, offset=1, limit=1, include_matched_text=True)

            assert page.hits[0].matched_text == winner
            assert without_matched_text(page) == without_matched_text(before)
        words = () if mode == 'vector' else WORDS
        fields = sorted(page_reader(store).page_fields(build, (TARGET,), words, vector), key=attrgetter('position'))
        assert [(field.record, field.position, field.kind, field.text) for field in fields] == [
            (TARGET, 0, 0, TITLE),
            (TARGET, 1, 1, HYBRID_ALIAS),
            (TARGET, 2, 1, LEXICAL_ALIAS),
        ]
        assert [(bits(field.lexical), bits(field.similarity)) for field in fields] == expected


@pytest.mark.parametrize('match', ['any', 'all'])
def test_postgres_shows_the_best_of_two_matching_names_on_a_page_that_the_server_ranked(
    made: Server, match: WordMatch
) -> None:
    index = SemanticIndex(of_the_collection(made), Directed({}))
    rows = [aliases(TARGET.key, TITLE, HYBRID_ALIAS, LEXICAL_ALIAS), record('low', 'zinc apple and other weather')]
    require_parts(made, served(index, rows).build_id)

    page = index.search_page(QUERY, mode='lexical', word_match=match, include_matched_text=True)

    assert {hit.record.key: hit.matched_text for hit in page.hits}[TARGET.key] == LEXICAL_ALIAS


@pytest.mark.parametrize(
    ('vector', 'with_parts', 'expected'),
    [(None, True, 'flat'), (VECTOR, True, 'parts'), (VECTOR, False, 'flat')],
    ids=['lexical-with-parts', 'hybrid-with-parts', 'hybrid-without-parts'],
)
def test_postgres_page_fields_reads_the_same_word_score_source_at_the_driver(
    vector: bytes | None, with_parts: bool, expected: str
) -> None:
    database = server(
        has_table_privilege=[[(with_parts,)]],
        **{
            'SELECT similarity': [[('dot', 2)]],
            'SELECT word, holders': [[('zinc', 1)]],
            'SELECT word, count(*)': [[('zinc', 1)]],
            'cardinality(positions)': [[DatabaseError('flat field score read')]],
            'p.part': [[DatabaseError('parts field score read')]],
        },
    )
    reader = page_reader(store_on(database))

    with pytest.raises(IndexStorageError, match=f'{expected} field score read'):
        _ = reader.page_fields(BUILD, (TARGET,), ('zinc',), vector)


def test_postgres_reads_the_page_fields_once_more_without_workers() -> None:
    database = server(
        **{
            'SELECT word, holders': [[('zinc', 1)]],
            'cardinality(positions)': [[failed('53100', 'pg8000')], [DatabaseError('the second try')]],
        },
    )

    with pytest.raises(IndexStorageError, match='the second try'):
        _ = page_reader(store_on(database)).page_fields(BUILD, (TARGET,), ('zinc',), None)

    sent = [query for query, _ in database.sent]
    first, second = (place for place, query in enumerate(sent) if 'cardinality(positions)' in query)
    workers_off = [place for place, query in enumerate(sent) if 'max_parallel_workers_per_gather = 0' in query]
    assert len(workers_off) == 1 and first < workers_off[0] < second
