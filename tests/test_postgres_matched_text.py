"""PostgreSQL matched text uses the same raw field scores as the search that ranked the page."""

from __future__ import annotations

from contextlib import closing
from functools import partial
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
from terminology_semantic_index.words import split_words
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
    from collections.abc import Callable
    from collections.abc import Iterator

    from terminology_semantic_index.fusion import Mode
    from terminology_semantic_index.results import Page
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


def mark_parts(made: Server, build: str) -> None:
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
    assert len({number for number, _ in changed}) == 1


@pytest.fixture
def made() -> Iterator[Server]:
    with closing(Server(live_server())) as database:
        _ = database.schema()
        yield database


def matched_build(made: Server) -> tuple[str, Directed, Ranking]:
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
    return build, provider, ranking


def target_page(index: SemanticIndex, mode: Mode, match: WordMatch = 'any', *, show_text: bool = False) -> Page:
    return index.search_page(QUERY, mode=mode, word_match=match, offset=1, limit=1, include_matched_text=show_text)


def test_postgres_matched_text_replays_each_pages_own_scores_without_parts(made: Server) -> None:
    build, provider, ranking = matched_build(made)
    drop_parts(made, build)
    assert not has_parts(made, build)
    index = SemanticIndex(of_the_collection(made), provider, ranking=ranking)
    cases: tuple[tuple[Mode, WordMatch, str, float], ...] = (
        ('lexical', 'any', LEXICAL_ALIAS, 0.0),
        ('lexical', 'all', LEXICAL_ALIAS, 0.0),
        ('vector', 'any', HYBRID_ALIAS, 0.875),
        ('hybrid', 'any', HYBRID_ALIAS, 0.875),
    )
    for mode, match, winner, similarity in cases:
        assert_target_text(partial(target_page, index, mode, match), winner, similarity)


def assert_target_text(read: Callable[..., Page], winner: str, similarity: float) -> None:
    before = read(show_text=False)
    [base] = before.hits
    assert (base.record.key, base.matched_on, base.vector) == (TARGET.key, 'synonym', similarity)
    page = read(show_text=True)
    assert page.hits[0].matched_text == winner
    assert without_matched_text(page) == without_matched_text(before)


def test_postgres_hybrid_matched_text_refuses_changed_word_scores_but_the_page_still_answers(made: Server) -> None:
    build, provider, ranking = matched_build(made)
    mark_parts(made, build)
    store = of_the_collection(made)
    index = SemanticIndex(store, provider, ranking=ranking)

    [base] = target_page(index, 'hybrid').hits
    assert (base.record.key, base.matched_on, base.vector) == (TARGET.key, 'synonym', 0.875)
    with pytest.raises(IndexStorageError, match='has lost the field that matched a hit'):
        _ = target_page(index, 'hybrid', show_text=True)
    assert page_score_bits(store, build, WORDS) == flat_score_bits(store, build, WORDS)


def test_postgres_lexical_page_already_refuses_changed_word_scores(made: Server) -> None:
    build, provider, ranking = matched_build(made)
    mark_parts(made, build)
    index = SemanticIndex(of_the_collection(made), provider, ranking=ranking)
    for match in ('any', 'all'):
        with pytest.raises(IndexStorageError, match='do not match'):
            _ = target_page(index, 'lexical', match)
    assert target_page(index, 'vector', show_text=True).hits[0].matched_text == HYBRID_ALIAS


def page_score_bits(store: Store, build: str, words: tuple[str, ...]) -> list[Scores]:
    fields = page_reader(store).page_fields(build, (TARGET,), words, VECTOR)
    return [(bits(field.lexical), bits(field.similarity)) for field in sorted(fields, key=attrgetter('position'))]


def flat_score_bits(store: Store, build: str, words: tuple[str, ...]) -> list[Scores]:
    flat = store.candidates(build, words, VECTOR, Filter())
    return score_bits(flat, flat.records.index(TARGET))


def test_postgres_page_field_scores_match_the_hybrid_ranking_to_the_last_bit(made: Server) -> None:
    words = split_words('zinc éclair apple fig βeta fig tourmaline')
    first = 'Éclair zinc FIG apple βeta fig fig tourmaline'
    second = 'zinc apple apple βeta tourmaline éclair fig'
    store = of_the_collection(made)
    index = SemanticIndex(store, Directed({first: 12.0, second: 4.0}))
    rows = [
        aliases(TARGET.key, TITLE, first, second),
        record('near', 'Zinc apple'),
        record('far', 'Zinc fig éclair'),
        # The resulting mean length and term weights make reverse accumulation change the last bit.
        *(record(f'filler-{at:02}', 'Background') for at in range(30)),
    ]
    build = served(index, rows).build_id
    require_parts(made, build)
    with store.narrow(build, words, VECTOR, Filter()) as narrowed:
        nearest = narrowed.nearest(100)
        numbers = sorted(set(nearest.record.tolist()))
        number = numbers[narrowed.identify(numbers).index(TARGET)]
    expected = score_bits(nearest, number)
    assert [word is not None for word, _ in expected] == [False, True, True]
    assert [similarity for _, similarity in expected] == [bits(0.0), bits(12.0), bits(4.0)]

    assert page_score_bits(store, build, words) == expected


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
    ('vector', 'with_parts'),
    [(None, True), (VECTOR, True), (VECTOR, False)],
    ids=['lexical-with-parts', 'hybrid-with-parts', 'hybrid-without-parts'],
)
def test_postgres_page_fields_reads_word_scores_from_texts_even_for_hybrid_with_parts(
    vector: bytes | None, with_parts: bool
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

    with pytest.raises(IndexStorageError, match='flat field score read'):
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
    score_reads = statement_positions(sent, 'cardinality(positions)')
    workers_off = statement_positions(sent, 'max_parallel_workers_per_gather = 0')
    first, second = score_reads
    [retry] = workers_off
    assert first < retry < second


def statement_positions(sent: list[str], text: str) -> list[int]:
    return [place for place, query in enumerate(sent) if text in query]
